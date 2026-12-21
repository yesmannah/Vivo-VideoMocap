"""The original video, with the extracted body drawn over it (mesh and/or bones, each on its own switch)."""
from __future__ import annotations

import ctypes
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPointF, Qt
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import gl
from .scene import DRAWN_JOINTS, HAND_JOINTS, HAND_KP_CHAINS, OVERLAY_TINTS, Take

OVERLAY_BONE_COLOUR = (1.0, 0.58, 0.12)
OVERLAY_HAND_COLOUR = (1.0, 0.85, 0.2)
KP_COLOURS = {"left": (0.3, 1.0, 0.45), "right": (1.0, 0.35, 0.75)}


class VideoReader:
    """Frames of a video file by number, with a small cache so scrubbing back and forth stays smooth."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._next = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def frame(self, index: int, backward: bool = False) -> np.ndarray | None:
        index = int(np.clip(index, 0, max(self.count - 1, 0)))
        hit = self._cache.get(index)
        if hit is not None:
            self._cache.move_to_end(index)
            return hit
        if backward and index > 0:
            # playing backwards: one seek, then decode the 30 frames before this one forwards into the cache
            start = max(0, index - 29)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            image = None
            for i in range(start, index + 1):
                ok, img = self.cap.read()
                if not ok:
                    break
                self._cache[i] = img
                self._cache.move_to_end(i)
                image = img
            self._next = index + 1
            while len(self._cache) > 90:
                self._cache.popitem(last=False)
            return image
        if index != self._next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.cap.read()
        if not ok:
            return None
        self._next = index + 1
        self._cache[index] = image
        if len(self._cache) > 90:
            self._cache.popitem(last=False)
        return image

    def close(self) -> None:
        self.cap.release()


class VideoView(QOpenGLWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.reader: VideoReader | None = None
        self.take: Take | None = None
        self.frame = 0
        self.show_mesh = True
        self.show_bones = True
        self.show_hand_points = False
        self.show_video = True
        self.backward = False  # playing backwards: the reader reads ahead backwards
        self.mesh_opacity = 0.55
        self.zoom = 1.0
        self.offset = QPointF(0.0, 0.0)  # pan, in widget pixels
        self._last_mouse = QPointF()
        self._ready = False
        self._texture = 0
        self._texture_size = (0, 0)
        self._uploaded = None
        self._meshes: dict[int, gl.MeshBuffer] = {}
        self._mesh_take = None
        self.setMinimumSize(280, 220)

    # ------------------------------------------------------------- content
    def set_video(self, path: str | Path | None) -> None:
        if self.reader is not None:
            self.reader.close()
        self.reader = VideoReader(path) if path else None
        self._uploaded = None
        self.frame = 0
        self.reset_view()

    def set_reader(self, reader: VideoReader | None) -> None:
        """Show a video that was already opened (in the background, see app.VideoOpener)."""
        if self.reader is not None and self.reader is not reader:
            self.reader.close()
        self.reader = reader
        self._uploaded = None
        self.frame = 0
        self.reset_view()

    def set_take(self, take: Take | None) -> None:
        self.take = take
        if take is not None and take.video_path.exists():
            self.set_video(take.video_path)
        self.update()

    def set_frame(self, frame: int) -> None:
        self.frame = frame
        self.update()

    def reset_view(self) -> None:
        self.zoom = 1.0
        self.offset = QPointF(0.0, 0.0)
        self.update()

    # ------------------------------------------------------------ OpenGL
    def initializeGL(self) -> None:
        self._image_program = gl.compile_program(gl.IMAGE_VERTEX, gl.IMAGE_FRAGMENT)
        self._mesh_program = gl.compile_program(gl.MESH_VERTEX, gl.MESH_FRAGMENT)
        self._line_program = gl.compile_program(gl.LINE_VERTEX, gl.LINE_FRAGMENT)
        self._lines = gl.LineBuffer()
        quad = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
        self._quad_vao = GL.glGenVertexArrays(1)
        self._quad_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self._quad_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._quad_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, False, 0, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)
        self._texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
        for name, value in ((GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                            (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, name, value)
        self._ready = True

    def _image_rect(self, width: int, height: int, ratio: float) -> tuple[int, int, int, int]:
        """The video's rectangle in the widget (framebuffer pixels, GL origin bottom left)."""
        vw, vh = (self.reader.width, self.reader.height) if self.reader else (16, 9)
        scale = min(width / vw, height / vh) * self.zoom
        w, h = vw * scale, vh * scale
        x = (width - w) / 2 + self.offset.x() * ratio
        y = (height - h) / 2 - self.offset.y() * ratio
        return int(round(x)), int(round(y)), max(int(round(w)), 1), max(int(round(h)), 1)

    def paintGL(self) -> None:
        if not self._ready:
            return
        ratio = self.devicePixelRatioF()
        width, height = max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1)
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(0.07, 0.07, 0.08, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if self.reader is None:
            return
        x, y, w, h = self._image_rect(width, height, ratio)
        GL.glViewport(x, y, w, h)

        # the video frame
        image = self.reader.frame(self.frame, backward=self.backward)
        if image is not None and self._uploaded != (self.reader.path, self.frame):
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            ih, iw = image.shape[:2]
            if self._texture_size != (iw, ih):
                GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, iw, ih, 0, GL.GL_BGR, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(image))
                self._texture_size = (iw, ih)
            else:
                GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, iw, ih, GL.GL_BGR, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(image))
            self._uploaded = (self.reader.path, self.frame)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self._image_program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._texture)
        GL.glUniform1i(GL.glGetUniformLocation(self._image_program, "image"), 0)
        gl.uniform1(self._image_program, "dim", 1.0 if self.show_video else 0.0)
        GL.glBindVertexArray(self._quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glBindVertexArray(0)

        take = self.take
        if take is None or self.reader.path != str(take.video_path):
            GL.glUseProgram(0)
            return
        frame = min(self.frame, take.num_frames - 1)
        vw, vh = take.video_size
        K = take.K[frame]
        proj = gl.opencv_projection(K, vw, vh)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)  # keep the frame opaque: Qt composites it as premultiplied
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        people = [a for a in take.people if a.visible(frame)]
        poses = [(a, a.pose(frame, "cam")) for a in people]
        if self._mesh_take is not take:
            for mesh in self._meshes.values():
                mesh.delete()
            self._meshes = {}
            self._mesh_take = take

        if self.show_mesh and poses:
            # depth of all bodies first, so each see-through mesh shows only its front surface and people hide each other
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
            GL.glUseProgram(self._mesh_program)
            gl.uniform_matrix(self._mesh_program, "view_projection", proj)
            gl.uniform3(self._mesh_program, "eye", (0.0, 0.0, 0.0))
            gl.uniform3(self._mesh_program, "key_dir", (0.3, -0.8, -0.6))
            GL.glColorMask(False, False, False, False)
            gl.uniform1(self._mesh_program, "alpha", 1.0)
            for actor, pose in poses:
                mesh = self._meshes.get(actor.index)
                if mesh is None:
                    mesh = self._meshes[actor.index] = gl.MeshBuffer(actor.faces, len(actor.v_rest))
                mesh.draw(pose.verts, pose.normals)
            GL.glColorMask(True, True, True, True)
            GL.glDepthFunc(GL.GL_LEQUAL)
            gl.uniform1(self._mesh_program, "alpha", self.mesh_opacity)
            for actor, pose in poses:
                gl.uniform3(self._mesh_program, "colour", OVERLAY_TINTS[actor.index % len(OVERLAY_TINTS)])
                self._meshes[actor.index].draw(pose.verts, pose.normals)
            GL.glDepthFunc(GL.GL_LESS)
            GL.glDisable(GL.GL_DEPTH_TEST)

        GL.glUseProgram(self._line_program)
        gl.uniform_matrix(self._line_program, "view_projection", proj)
        gl.uniform1(self._line_program, "alpha", 1.0)
        if self.show_bones:
            for actor, pose in poses:
                segs, cols = gl.bone_segments(pose.joints, actor.parents, DRAWN_JOINTS, OVERLAY_BONE_COLOUR, OVERLAY_HAND_COLOUR, HAND_JOINTS)
                GL.glLineWidth(2.0)
                gl.uniform1i(self._line_program, "round_points", 0)
                self._lines.draw(segs, cols, GL.GL_LINES)
                gl.uniform1i(self._line_program, "round_points", 1)
                gl.uniform1(self._line_program, "point_size", 6.0 * ratio * min(self.zoom, 3.0) ** 0.5)
                self._lines.draw(pose.joints[DRAWN_JOINTS[:22]].astype(np.float32), OVERLAY_BONE_COLOUR, GL.GL_POINTS)
                gl.uniform1(self._line_program, "point_size", 3.5 * ratio * min(self.zoom, 3.0) ** 0.5)
                self._lines.draw(pose.joints[DRAWN_JOINTS[22:]].astype(np.float32), OVERLAY_HAND_COLOUR, GL.GL_POINTS)

        if self.show_hand_points:
            # raw 2D hand detections (before smoothing), put on the image plane at depth 1
            Kinv = np.linalg.inv(K)
            for actor in people:
                for side, (kp, valid) in actor.hand_kp.items():
                    if frame >= len(valid) or not valid[frame]:
                        continue
                    pts2 = kp[frame]
                    rays = (Kinv @ np.concatenate([pts2, np.ones((len(pts2), 1))], axis=1).T).T
                    segs = []
                    for chain in HAND_KP_CHAINS:
                        for a, b in zip(chain[:-1], chain[1:]):
                            segs += [rays[a], rays[b]]
                    colour = KP_COLOURS[side]
                    gl.uniform1i(self._line_program, "round_points", 0)
                    GL.glLineWidth(1.5)
                    self._lines.draw(np.asarray(segs, np.float32), colour, GL.GL_LINES)
                    gl.uniform1i(self._line_program, "round_points", 1)
                    gl.uniform1(self._line_program, "point_size", 4.0 * ratio)
                    self._lines.draw(rays.astype(np.float32), colour, GL.GL_POINTS)
        gl.uniform1i(self._line_program, "round_points", 0)
        GL.glUseProgram(0)

    # ------------------------------------------------------------- mouse: wheel zooms at the cursor, drag pans
    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        new_zoom = float(np.clip(self.zoom * factor, 1.0, 12.0))
        factor = new_zoom / self.zoom
        centre = QPointF(self.width() / 2, self.height() / 2)
        cursor = event.position()
        # keep the point under the cursor where it is
        self.offset = (self.offset - (cursor - centre)) * factor + (cursor - centre)
        self.zoom = new_zoom
        if self.zoom <= 1.0001:
            self.offset = QPointF(0.0, 0.0)
        self.update()

    def mousePressEvent(self, event) -> None:
        self._last_mouse = event.position()

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton):
            self.offset += event.position() - self._last_mouse
            self._last_mouse = event.position()
            self.update()

    def mouseDoubleClickEvent(self, _event) -> None:
        self.reset_view()
