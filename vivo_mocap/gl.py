"""Small OpenGL 3.3 helpers shared by the 3D viewport and the video overlay."""
from __future__ import annotations

import ctypes

import numpy as np
import OpenGL

OpenGL.ERROR_CHECKING = False
from OpenGL import GL  # noqa: E402
from PySide6.QtGui import QSurfaceFormat  # noqa: E402

MESH_VERTEX = """
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 view_projection;
out vec3 v_normal;
out vec3 v_position;
void main() {
    v_normal = normal;
    v_position = position;
    gl_Position = view_projection * vec4(position, 1.0);
}
"""
MESH_FRAGMENT = """
#version 330 core
in vec3 v_normal;
in vec3 v_position;
uniform vec3 colour;
uniform vec3 eye;
uniform vec3 key_dir;
uniform float alpha;
out vec4 result;
void main() {
    vec3 n = normalize(v_normal);
    vec3 to_eye = normalize(eye - v_position);
    if (dot(n, to_eye) < 0.0) n = -n;
    // clamp before pow: pow of a (rounding) negative base is undefined and shows as coloured blotches
    float key = clamp(dot(n, normalize(key_dir)), 0.0, 1.0);
    float fill = clamp(dot(n, to_eye), 0.0, 1.0);
    float rim = pow(clamp(1.0 - fill, 0.0, 1.0), 3.0);
    vec3 h = normalize(normalize(key_dir) + to_eye);
    float spec = pow(clamp(dot(n, h), 0.0, 1.0), 40.0) * 0.18;
    vec3 c = colour * (0.22 + 0.55 * key + 0.28 * fill) + vec3(spec) + rim * 0.18 * vec3(0.6, 0.8, 1.0);
    result = vec4(c, alpha);
}
"""
LINE_VERTEX = """
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 colour_in;
uniform mat4 view_projection;
uniform float point_size;
out vec3 v_colour;
void main() {
    v_colour = colour_in;
    gl_Position = view_projection * vec4(position, 1.0);
    gl_PointSize = point_size;
}
"""
LINE_FRAGMENT = """
#version 330 core
in vec3 v_colour;
uniform float alpha;
uniform int round_points;
out vec4 result;
void main() {
    if (round_points == 1) {
        vec2 d = gl_PointCoord - vec2(0.5);
        if (dot(d, d) > 0.25) discard;
    }
    result = vec4(v_colour, alpha);
}
"""
IMAGE_VERTEX = """
#version 330 core
layout(location = 0) in vec2 corner;
out vec2 uv;
void main() {
    uv = vec2(corner.x, 1.0 - corner.y);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""
IMAGE_FRAGMENT = """
#version 330 core
in vec2 uv;
uniform sampler2D image;
uniform float dim;
out vec4 result;
void main() { result = vec4(texture(image, uv).rgb * dim, 1.0); }
"""


def configure_surface_format() -> None:
    """Has to run before the QApplication is created."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)


def compile_program(vertex_source: str, fragment_source: str) -> int:
    program = GL.glCreateProgram()
    for kind, source in ((GL.GL_VERTEX_SHADER, vertex_source), (GL.GL_FRAGMENT_SHADER, fragment_source)):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(shader).decode("utf-8", "replace"))
        GL.glAttachShader(program, shader)
    GL.glLinkProgram(program)
    if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(program).decode("utf-8", "replace"))
    return program


def uniform_matrix(program: int, name: str, matrix: np.ndarray) -> None:
    GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, name), 1, False, np.ascontiguousarray(matrix.T, dtype=np.float32))


def uniform3(program: int, name: str, value) -> None:
    GL.glUniform3f(GL.glGetUniformLocation(program, name), *[float(v) for v in value])


def uniform1(program: int, name: str, value: float) -> None:
    GL.glUniform1f(GL.glGetUniformLocation(program, name), float(value))


def uniform1i(program: int, name: str, value: int) -> None:
    GL.glUniform1i(GL.glGetUniformLocation(program, name), int(value))


def perspective(fov_degrees: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_degrees) * 0.5)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, float))
    right = right / max(np.linalg.norm(right), 1e-9)
    up = np.cross(right, forward)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = right, up, -forward
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def orthographic(half_height: float, aspect: float, near: float, far: float) -> np.ndarray:
    half_width = half_height * aspect
    m = np.eye(4)
    m[0, 0] = 1.0 / half_width
    m[1, 1] = 1.0 / half_height
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def opencv_projection(K: np.ndarray, width: int, height: int, near: float = 0.05, far: float = 100.0) -> np.ndarray:
    """Clip matrix for points in OpenCV camera space (x right, y down, z forward) seen through intrinsics K."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    m = np.zeros((4, 4))
    m[0, 0] = 2.0 * fx / width
    m[0, 2] = 2.0 * cx / width - 1.0
    m[1, 1] = -2.0 * fy / height
    m[1, 2] = 1.0 - 2.0 * cy / height
    m[2, 2] = (far + near) / (far - near)
    m[2, 3] = -2.0 * far * near / (far - near)
    m[3, 2] = 1.0
    return m


class MeshBuffer:
    """A triangle mesh whose positions and normals change every frame."""

    def __init__(self, faces: np.ndarray, vertex_count: int) -> None:
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)
        self.vertex_count = vertex_count
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertex_count * 24, None, GL.GL_DYNAMIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(12))
        indices = np.ascontiguousarray(faces, dtype=np.uint32)
        self.index_count = int(indices.size)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW)
        GL.glBindVertexArray(0)

    def draw(self, verts: np.ndarray, normals: np.ndarray) -> None:
        data = np.ascontiguousarray(np.concatenate([verts, normals], axis=1), dtype=np.float32)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, data.nbytes, data)
        GL.glDrawElements(GL.GL_TRIANGLES, self.index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)

    def delete(self) -> None:
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteBuffers(2, [self.vbo, self.ebo])


class LineBuffer:
    """Coloured lines and points, refilled on every draw."""

    def __init__(self) -> None:
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(12))
        GL.glBindVertexArray(0)

    def draw(self, points: np.ndarray, colours: np.ndarray, mode: int) -> None:
        if len(points) == 0:
            return
        colours = np.broadcast_to(np.asarray(colours, dtype=np.float32), points.shape)
        data = np.ascontiguousarray(np.concatenate([points, colours], axis=1), dtype=np.float32)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STREAM_DRAW)
        GL.glDrawArrays(mode, 0, len(points))
        GL.glBindVertexArray(0)


def bone_segments(joints: np.ndarray, parents: np.ndarray, drawn: np.ndarray, body_colour, hand_colour, hands: set) -> tuple[np.ndarray, np.ndarray]:
    """Line list (pairs of points) and colours for the skeleton."""
    pts, cols = [], []
    drawn_set = set(int(j) for j in drawn)
    for j in drawn:
        p = int(parents[j])
        if p < 0 or p not in drawn_set:
            continue
        colour = hand_colour if int(j) in hands else body_colour
        pts += [joints[p], joints[j]]
        cols += [colour, colour]
    return np.asarray(pts, dtype=np.float32).reshape(-1, 3), np.asarray(cols, dtype=np.float32).reshape(-1, 3)
