"""The 3D viewport: the extracted body on a ground grid, with an orbit camera, or four views (top, side...)."""
from __future__ import annotations

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QMenu, QToolButton
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import gl
from .scene import DRAWN_JOINTS, HAND_JOINTS, PERSON_TINTS, Take

MESH_COLOUR = (0.62, 0.70, 0.80)
BONE_COLOUR = (1.0, 0.58, 0.12)
HAND_BONE_COLOUR = (1.0, 0.82, 0.25)
JOINT_COLOUR = (1.0, 1.0, 1.0)
TRAIL_COLOUR = (0.2, 0.6, 1.0)
CAMERA_COLOUR = (0.85, 0.85, 0.85)

# view name -> (direction from the target to the eye, screen up); None = the orbit (perspective) camera
VIEWS = {
    "Perspective": None,
    "Top": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    "Bottom": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "Front": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "Back": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "Side (Right)": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "Side (Left)": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
}
# screen layouts: key -> (menu label, default views in screen order)
LAYOUTS = {
    "1": ("1 View", ["Perspective"]),
    "2h": ("2 Views: side by side", ["Perspective", "Side (Right)"]),
    "2v": ("2 Views: one above the other", ["Perspective", "Top"]),
    "3l": ("3 Views: big on the left", ["Perspective", "Top", "Side (Right)"]),
    "3t": ("3 Views: big on top", ["Perspective", "Side (Right)", "Front"]),
    "3c": ("3 Views: three columns", ["Front", "Perspective", "Side (Right)"]),
    "4": ("4 Views: 2 x 2", ["Top", "Perspective", "Side (Right)", "Bottom"]),
}


class Pane:
    """One view of the scene: its kind and, for the flat (orthographic) views, its own pan and zoom."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.pan = np.zeros(3)
        self.half_height = 1.2  # metres shown above / below the centre

    @property
    def ortho(self) -> bool:
        return VIEWS[self.kind] is not None


class Viewport(QOpenGLWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.take: Take | None = None
        self.frame = 0
        self.show_mesh = True
        self.show_bones = True
        self.show_grid = True
        self.show_trail = True
        self.show_camera = False
        self.follow = False
        self.layout = "1"  # a key of LAYOUTS
        self.maximized: int | None = None  # with several views: the one shown big (double click)
        self.layouts = {key: [Pane(kind) for kind in kinds] for key, (_, kinds) in LAYOUTS.items()}
        self.on_views_changed = None  # called when the user picks another view for a pane
        self._drag_pane: Pane | None = None
        self._labels = []
        for i in range(4):
            button = QToolButton(self)
            button.setStyleSheet("QToolButton { background: rgba(20, 21, 24, 170); color: #c8ccd4; border: none; border-radius: 3px;"
                                 " padding: 2px 7px; font-weight: bold; } QToolButton:hover { color: white; background: rgba(40, 44, 52, 220); }")
            button.setToolTip("Change this view")
            button.clicked.connect(lambda _=False, index=i: self._choose_view(index))
            button.hide()
            self._labels.append(button)
        self.yaw, self.pitch, self.distance = 25.0, 12.0, 4.2
        self.focus = np.array([0.0, 0.9, 0.0])
        self._pan = np.zeros(3)
        self._last_mouse = QPoint()
        self._ready = False
        self._meshes: dict[int, gl.MeshBuffer] = {}
        self._mesh_take = None
        self.on_camera_changed = None
        self.setMinimumSize(280, 220)

    # ------------------------------------------------------------- scene
    def set_take(self, take: Take | None) -> None:
        self.take = take
        self.frame = 0
        self.reset_camera()

    def set_frame(self, frame: int) -> None:
        self.frame = frame
        self.update()

    def reset_camera(self) -> None:
        self.yaw, self.pitch = 25.0, 12.0
        height = self.take.height if self.take else 1.7
        self.distance = 2.6 * height
        if self.take is not None and len(self.take.people) > 1:
            # frame everyone: back off by how far apart the people stand (median over the take)
            pelvis = np.stack([a.world_joints[:, 0, [0, 2]] for a in self.take.people], axis=1)  # (F, P, 2)
            spread = np.median(np.linalg.norm(pelvis - pelvis.mean(axis=1, keepdims=True), axis=2).max(axis=1))
            self.distance = max(self.distance, 2.6 * height + 2.2 * float(spread))
        self._pan = np.zeros(3)
        self.focus = self._follow_point() if self.take is not None else np.array([0.0, 0.55 * height, 0.0])
        if self.take is not None and not self.follow:
            # not following: look at where the subject is over the whole take
            centres = np.stack([self.take.centre(f) for f in range(0, self.take.num_frames, max(1, self.take.num_frames // 60))])
            mid = 0.5 * (centres.min(0) + centres.max(0))
            self.focus = np.array([mid[0], 0.55 * height, mid[2]])
        for pane in self._all_panes():
            pane.pan = np.zeros(3)
            pane.half_height = 0.75 * height + 0.5 * max(self.distance - 2.6 * height, 0.0)
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def _follow_point(self) -> np.ndarray:
        pelvis = self.take.centre(self.frame)
        return np.array([pelvis[0], 0.55 * self.take.height, pelvis[2]])

    def _centre(self) -> np.ndarray:
        """What the views look at, before each view's own pan: the subject (Follow) or a fixed point."""
        if self.take is not None and self.follow:
            return self._follow_point()
        return self.focus

    def _target(self) -> np.ndarray:
        return self._centre() + self._pan

    def set_follow(self, on: bool) -> None:
        """Turning Follow off keeps the camera where it is (it does not jump back to the start)."""
        if on == self.follow:
            return
        if not on and self.take is not None:
            self.focus = self._follow_point()
        elif on and self.take is not None:
            self._pan = self._pan + self.focus - self._follow_point()
            self._pan[1] = 0.0
            for pane in self._all_panes():
                pane.pan = np.zeros(3)
        self.follow = on
        self.update()

    @property
    def panes(self) -> list[Pane]:
        return self.layouts[self.layout]

    @property
    def quad(self) -> bool:  # several views on screen
        return len(self.panes) > 1

    def _all_panes(self) -> list[Pane]:
        return [pane for panes in self.layouts.values() for pane in panes]

    def view_kinds(self, layout: str) -> list[str]:
        return [pane.kind for pane in self.layouts[layout]]

    def set_view_kinds(self, layout: str, kinds) -> None:
        if isinstance(kinds, str):  # QSettings gives a one-item list back as a plain string
            kinds = [kinds]
        for pane, kind in zip(self.layouts.get(layout, []), kinds or []):
            if kind in VIEWS:
                pane.kind = kind

    def set_layout(self, layout: str) -> None:
        self.layout = layout if layout in LAYOUTS else "1"
        self.maximized = None
        self._place_labels()
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def shows_perspective_only(self) -> bool:
        return self._visible_panes()[0][0].kind == "Perspective" and len(self._visible_panes()) == 1

    # ------------------------------------------------------------- panes
    def _visible_panes(self) -> list[tuple[Pane, QRect]]:
        """The panes on screen and their rectangles in widget (logical) pixels."""
        w, h = self.width(), self.height()
        if self.maximized is not None and self.quad:
            return [(self.panes[self.maximized], QRect(0, 0, w, h))]
        hw, hh = w // 2, h // 2
        key = self.layout
        if key == "2h":
            rects = [QRect(0, 0, hw - 1, h), QRect(hw + 1, 0, w - hw - 1, h)]
        elif key == "2v":
            rects = [QRect(0, 0, w, hh - 1), QRect(0, hh + 1, w, h - hh - 1)]
        elif key == "3l":
            big = (w * 3) // 5
            rects = [QRect(0, 0, big - 1, h), QRect(big + 1, 0, w - big - 1, hh - 1), QRect(big + 1, hh + 1, w - big - 1, h - hh - 1)]
        elif key == "3t":
            big = (h * 3) // 5
            rects = [QRect(0, 0, w, big - 1), QRect(0, big + 1, hw - 1, h - big - 1), QRect(hw + 1, big + 1, w - hw - 1, h - big - 1)]
        elif key == "3c":
            a, b = w // 3, (2 * w) // 3
            rects = [QRect(0, 0, a - 1, h), QRect(a + 1, 0, b - a - 2, h), QRect(b + 1, 0, w - b - 1, h)]
        elif key == "4":
            rects = [QRect(0, 0, hw - 1, hh - 1), QRect(hw + 1, 0, w - hw - 1, hh - 1),
                     QRect(0, hh + 1, hw - 1, h - hh - 1), QRect(hw + 1, hh + 1, w - hw - 1, h - hh - 1)]
        else:
            rects = [QRect(0, 0, w, h)]
        return list(zip(self.panes, rects))

    def _pane_at(self, point) -> tuple[Pane | None, QRect | None]:
        for pane, rect in self._visible_panes():
            if rect.contains(point):
                return pane, rect
        return None, None

    def _place_labels(self) -> None:
        visible = {id(pane): rect for pane, rect in self._visible_panes()}
        for i, button in enumerate(self._labels):
            pane = self.panes[i] if i < len(self.panes) else None
            rect = visible.get(id(pane)) if pane is not None else None
            button.setVisible(rect is not None)
            if rect is not None:
                button.setText(pane.kind + "  ▾")
                button.adjustSize()
                button.move(rect.left() + 8, rect.bottom() - button.height() - 6)

    def _choose_view(self, index: int) -> None:
        pane = self.panes[index]
        menu = QMenu(self)
        for kind in VIEWS:
            action = menu.addAction(kind)
            action.setCheckable(True)
            action.setChecked(kind == pane.kind)
        button = self._labels[index]
        chosen = menu.exec(button.mapToGlobal(button.rect().bottomLeft()))
        if chosen is not None:
            pane.kind = chosen.text()
            pane.pan = np.zeros(3)
            if self.on_views_changed:
                self.on_views_changed()
        self._place_labels()
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_labels()

    def _camera(self, pane: Pane, aspect: float):
        """(view projection, eye, target) of a pane."""
        if not pane.ortho:
            target = self._target()
            yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
            eye = target + self.distance * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
            return gl.perspective(35.0, aspect, 0.02, 300.0) @ gl.look_at(eye, target), eye, target
        direction, up = (np.asarray(v, float) for v in VIEWS[pane.kind])
        target = self._centre() + pane.pan
        eye = target + direction * 50.0
        return gl.orthographic(pane.half_height, aspect, 0.1, 200.0) @ gl.look_at(eye, target, up), eye, target

    # ------------------------------------------------------------ OpenGL
    def initializeGL(self) -> None:
        self._mesh_program = gl.compile_program(gl.MESH_VERTEX, gl.MESH_FRAGMENT)
        self._line_program = gl.compile_program(gl.LINE_VERTEX, gl.LINE_FRAGMENT)
        self._lines = gl.LineBuffer()
        self._ready = True

    def _grid(self, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step, extent = 0.5, 6.0
        cx, cz = np.round(centre[0] / step) * step, np.round(centre[2] / step) * step
        pts, cols = [], []
        for value in np.arange(-extent, extent + 1e-6, step):
            major = abs(value % 2.0) < 1e-6
            c = (0.33, 0.34, 0.37) if major else (0.25, 0.26, 0.28)
            if abs(cx + value) < 1e-6:
                c = (0.22, 0.32, 0.55)  # the line x = 0 is the Z axis
            pts += [[cx + value, 0.0, cz - extent], [cx + value, 0.0, cz + extent]]
            cols += [c, c]
            c2 = (0.33, 0.34, 0.37) if major else (0.25, 0.26, 0.28)
            if abs(cz + value) < 1e-6:
                c2 = (0.55, 0.22, 0.2)  # the line z = 0 is the X axis
            pts += [[cx - extent, 0.0, cz + value], [cx + extent, 0.0, cz + value]]
            cols += [c2, c2]
        return np.asarray(pts, np.float32), np.asarray(cols, np.float32)

    def paintGL(self) -> None:
        if not self._ready:
            return
        ratio = self.devicePixelRatioF()
        width, height = max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1)
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(0.10, 0.10, 0.11, 1.0)  # the gaps between panes
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        panes = self._visible_panes()
        GL.glEnable(GL.GL_SCISSOR_TEST)
        for pane, rect in panes:
            x, w = int(rect.left() * ratio), max(int(rect.width() * ratio), 1)
            h = max(int(rect.height() * ratio), 1)
            y = height - int((rect.top() + rect.height()) * ratio)
            GL.glViewport(x, y, w, h)
            GL.glScissor(x, y, w, h)
            GL.glClearColor(0.16, 0.17, 0.19, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            vp, eye, target = self._camera(pane, w / h)
            self._draw_scene(vp, eye, target, pane)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glUseProgram(0)

    def _draw_scene(self, vp, eye, target, pane: Pane) -> None:
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)  # keep the frame opaque: Qt composites it as premultiplied
        GL.glUseProgram(self._line_program)
        gl.uniform_matrix(self._line_program, "view_projection", vp)
        gl.uniform1(self._line_program, "alpha", 1.0)
        gl.uniform1i(self._line_program, "round_points", 0)
        gl.uniform1(self._line_program, "point_size", 1.0)
        if self.show_grid:
            pts, cols = self._grid(target)
            self._lines.draw(pts, cols, GL.GL_LINES)

        take = self.take
        if take is None:
            return
        frame = min(self.frame, take.num_frames - 1)

        if self._mesh_take is not take:
            for mesh in self._meshes.values():
                mesh.delete()
            self._meshes = {}
            self._mesh_take = take

        if self.show_trail:
            for actor in take.people:
                tint = np.asarray(TRAIL_COLOUR if actor.index == 0 else PERSON_TINTS[actor.index % len(PERSON_TINTS)], np.float32)
                path = actor.world_joints[:, 0].copy()
                path[:, 1] = 0.003
                colours = np.tile(tint * 0.55, (len(path), 1))
                colours[: frame + 1] = tint
                colours[~actor.present] = (0.2, 0.21, 0.23)
                self._lines.draw(path.astype(np.float32), colours, GL.GL_LINE_STRIP)

        if self.show_camera:
            self._draw_camera()

        people = [a for a in take.people if a.visible(frame)]
        poses = [(a, a.pose(frame, "world")) for a in people]
        if self.show_mesh:
            GL.glUseProgram(self._mesh_program)
            gl.uniform_matrix(self._mesh_program, "view_projection", vp)
            gl.uniform3(self._mesh_program, "eye", eye)
            gl.uniform3(self._mesh_program, "key_dir", (0.4, 0.9, 0.5))
            for actor, pose in poses:
                mesh = self._meshes.get(actor.index)
                if mesh is None:
                    mesh = self._meshes[actor.index] = gl.MeshBuffer(actor.faces, len(actor.v_rest))
                gl.uniform3(self._mesh_program, "colour", PERSON_TINTS[actor.index % len(PERSON_TINTS)])
                gl.uniform1(self._mesh_program, "alpha", 1.0)
                mesh.draw(pose.verts, pose.normals)
            # soft contact shadows: the meshes flattened onto the ground, dark and see-through (not seen from below)
            if pane.kind == "Bottom":
                poses_shadow = []
            else:
                poses_shadow = poses
            GL.glDepthMask(False)
            gl.uniform3(self._mesh_program, "colour", (0.0, 0.0, 0.0))
            gl.uniform1(self._mesh_program, "alpha", 0.28)
            for actor, pose in poses_shadow:
                shadow = pose.verts.copy()
                shadow[:, 1] = 0.001
                self._meshes[actor.index].draw(shadow, np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (len(shadow), 1)))
            GL.glDepthMask(True)

        if self.show_bones or not self.show_mesh:
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glUseProgram(self._line_program)
            for actor, pose in poses:
                segs, cols = gl.bone_segments(pose.joints, actor.parents, DRAWN_JOINTS, BONE_COLOUR, HAND_BONE_COLOUR, HAND_JOINTS)
                GL.glLineWidth(2.0)
                gl.uniform1i(self._line_program, "round_points", 0)
                self._lines.draw(segs, cols, GL.GL_LINES)
                gl.uniform1i(self._line_program, "round_points", 1)
                body = pose.joints[DRAWN_JOINTS[:22]].astype(np.float32)
                gl.uniform1(self._line_program, "point_size", 7.0 * self.devicePixelRatioF())
                self._lines.draw(body, BONE_COLOUR, GL.GL_POINTS)
                hands = pose.joints[DRAWN_JOINTS[22:]].astype(np.float32)
                gl.uniform1(self._line_program, "point_size", 4.0 * self.devicePixelRatioF())
                self._lines.draw(hands, HAND_BONE_COLOUR, GL.GL_POINTS)
            gl.uniform1i(self._line_program, "round_points", 0)
            GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_camera(self) -> None:
        centre, R = self.take.camera_in_world()
        w, h = self.take.video_size
        K = self.take.K[0]
        depth = 0.35
        corners = []
        for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
            ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) * depth
            corners.append(centre + R @ ray)
        pts = []
        for c in corners:
            pts += [centre, c]
        for i in range(4):
            pts += [corners[i], corners[(i + 1) % 4]]
        up = centre + R @ (np.array([0.0, -0.75 * h / K[1, 1], 1.0]) * depth)
        pts += [corners[0], up, up, corners[1]]
        self._lines.draw(np.asarray(pts, np.float32), CAMERA_COLOUR, GL.GL_LINES)

    # ------------------------------------------------------------- mouse
    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        self._last_mouse = point
        pane, _ = self._pane_at(point)
        self._drag_pane = pane

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        delta = point - self._last_mouse
        self._last_mouse = point
        pane = self._drag_pane
        if pane is None:
            return
        if pane.ortho:
            # flat views: any drag pans (they do not turn), in the plane of the view
            if event.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
                direction, up = (np.asarray(v, float) for v in VIEWS[pane.kind])
                right = np.cross(-direction, up)
                _, rect = next(((p, r) for p, r in self._visible_panes() if p is pane), (None, self.rect()))
                metres = 2.0 * pane.half_height / max(rect.height(), 1)
                pane.pan = pane.pan - right * delta.x() * metres + up * delta.y() * metres
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw -= delta.x() * 0.4
            self.pitch = float(np.clip(self.pitch + delta.y() * 0.4, -85.0, 85.0))
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            yaw = np.radians(self.yaw)
            right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
            speed = self.distance * 0.0012
            self._pan = self._pan - right * delta.x() * speed + np.array([0.0, 1.0, 0.0]) * delta.y() * speed
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def wheelEvent(self, event) -> None:
        pane, _ = self._pane_at(event.position().toPoint())
        closer = event.angleDelta().y() > 0
        if pane is not None and pane.ortho:
            pane.half_height = float(np.clip(pane.half_height * (0.9 if closer else 1.1), 0.1, 60.0))
        else:
            self.distance = float(np.clip(self.distance * (0.9 if closer else 1.1), 0.3, 80.0))
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.quad:
            # four views: a double click shows that view big; another one goes back to four
            if self.maximized is None:
                pane, _ = self._pane_at(event.position().toPoint())
                if pane is not None:
                    self.maximized = self.panes.index(pane)
            else:
                self.maximized = None
            self._place_labels()
            self.update()
            if self.on_camera_changed:
                self.on_camera_changed()
            return
        self.reset_camera()
