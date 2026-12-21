"""A finished take, as the viewer sees it: the SMPL-X body skinned on the CPU with numpy.

The pipeline writes <take>/vivo_scene.npz (see pipeline/stage_scene.py). Everything here is plain numpy,
so the window program needs no torch and no SMPL-X package.

Posing: the body below the root is posed once per frame with the root left out ("root free" points u), then
    world = R_root_world @ u + J0 + transl_world      (3D viewport, Y up, subject starts at the origin)
    camera = R_root_cam  @ u + J0 + transl_cam        (overlay on the video, OpenCV camera axes)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCENE_FILE = "vivo_scene.npz"
PEOPLE_FILE = "people.json"
VIDEO_FILE = "0_input_video.mp4"

# one colour per person: mesh tint in both views (person 1 keeps the original blue-grey / blue)
PERSON_TINTS = [(0.62, 0.70, 0.80), (0.86, 0.62, 0.52), (0.55, 0.80, 0.58), (0.80, 0.62, 0.86), (0.86, 0.80, 0.50),
                (0.50, 0.80, 0.82), (0.88, 0.58, 0.70), (0.70, 0.82, 0.46), (0.62, 0.62, 0.90), (0.88, 0.72, 0.58)]
OVERLAY_TINTS = [(0.45, 0.72, 1.0), (1.0, 0.55, 0.40), (0.40, 0.95, 0.50), (0.80, 0.50, 1.0), (1.0, 0.85, 0.30),
                 (0.35, 0.95, 0.95), (1.0, 0.45, 0.70), (0.70, 1.0, 0.30), (0.55, 0.55, 1.0), (1.0, 0.70, 0.50)]

# joints drawn as bones: body (0..21) and both hands (25..54); jaw and eyes (22..24) are left out
DRAWN_JOINTS = np.array(list(range(22)) + list(range(25, 55)))
HAND_JOINTS = set(range(25, 55))
# WiLoR / OpenPose hand keypoint chains (21 points)
HAND_KP_CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]


def rodrigues(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (..., 3) to rotation matrices (..., 3, 3)."""
    aa = np.asarray(aa, dtype=np.float64)
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(angle[..., 0]), np.sin(angle[..., 0])
    C = 1.0 - c
    m = np.empty(aa.shape[:-1] + (3, 3))
    m[..., 0, 0] = c + x * x * C
    m[..., 0, 1] = x * y * C - z * s
    m[..., 0, 2] = x * z * C + y * s
    m[..., 1, 0] = y * x * C + z * s
    m[..., 1, 1] = c + y * y * C
    m[..., 1, 2] = y * z * C - x * s
    m[..., 2, 0] = z * x * C - y * s
    m[..., 2, 1] = z * y * C + x * s
    m[..., 2, 2] = c + z * z * C
    return m


@dataclass
class Pose:
    joints: np.ndarray  # (55, 3)
    verts: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32


class Actor:
    """One captured person of a take (its folder holds vivo_scene.npz)."""

    def __init__(self, folder: str | Path, index: int = 0) -> None:
        self.folder = Path(folder)
        self.index = index
        self.name = self.folder.name
        data = np.load(self.folder / SCENE_FILE)
        self.fps = float(data["fps"]) or 30.0
        self.num_frames = int(data["num_frames"])
        self.video_size = tuple(int(v) for v in data["video_size"])
        self.faces = np.ascontiguousarray(data["faces"], dtype=np.uint32)
        self.v_rest = data["v_rest"].astype(np.float64)
        self.skin_joints = data["skin_joints"].astype(np.int64)
        self.skin_weights = data["skin_weights"].astype(np.float64)
        self.rest_joints = data["rest_joints"].astype(np.float64)
        self.parents = data["parents"].astype(np.int64)
        self.K = data["K"].astype(np.float64)
        self.world_transl = data["world_transl"].astype(np.float64)
        self.cam_transl = data["cam_transl"].astype(np.float64)
        local = rodrigues(data["local_aa"])  # (F, 55, 3, 3)
        self.root_world = local[:, 0].copy()
        self.root_cam = rodrigues(data["cam_root_aa"])
        self.hand_kp = {}
        for side in ("left", "right"):
            if f"{side}_kp2d" in data.files:
                self.hand_kp[side] = (data[f"{side}_kp2d"], data[f"{side}_kp_valid"])
        self.present = data["present"].astype(bool) if "present" in data.files else np.ones(self.num_frames, bool)

        # root-free forward kinematics for every frame at once
        F, J = local.shape[:2]
        J0 = self.rest_joints[0]
        rel_R = np.empty((F, J, 3, 3))
        rel_t = np.empty((F, J, 3))
        rel_R[:, 0] = np.eye(3)
        rel_t[:, 0] = 0.0
        for j in range(1, J):
            p = self.parents[j]
            rel_R[:, j] = rel_R[:, p] @ local[:, j]
            rel_t[:, j] = rel_t[:, p] + np.einsum("fij,j->fi", rel_R[:, p], self.rest_joints[j] - self.rest_joints[p])
        self.rel_R, self.rel_t = rel_R, rel_t
        self.J0 = J0
        # world joint positions for every frame (trail, camera framing)
        self.world_joints = np.einsum("fij,fkj->fki", self.root_world, rel_t) + (J0 + self.world_transl)[:, None]
        self.cam_joints = np.einsum("fij,fkj->fki", self.root_cam, rel_t) + (J0 + self.cam_transl)[:, None]
        self.height = float(np.ptp(self.v_rest[:, 1]))
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # ------------------------------------------------------------------ posing
    def _root_free(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Skinned vertices and their normals with the root rotation left out (relative to the pelvis)."""
        hit = self._cache.get(frame)
        if hit is not None:
            return hit
        R = self.rel_R[frame]
        t = self.rel_t[frame] - np.einsum("jik,jk->ji", R, self.rest_joints)  # x -> R x + t  per joint
        A = np.concatenate([R, t[:, :, None]], axis=2)  # (J, 3, 4)
        blended = np.einsum("vk,vkij->vij", self.skin_weights, A[self.skin_joints])  # (V, 3, 4)
        u = np.einsum("vij,vj->vi", blended[:, :, :3], self.v_rest) + blended[:, :, 3]
        normals = self._normals(u)
        if len(self._cache) > 240:
            self._cache.clear()
        self._cache[frame] = (u, normals)
        return u, normals

    def _normals(self, verts: np.ndarray) -> np.ndarray:
        f = self.faces
        v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        n = np.zeros_like(verts)
        for k in range(3):
            for axis in range(3):
                n[:, axis] += np.bincount(f[:, k], weights=fn[:, axis], minlength=len(verts))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return n

    def pose(self, frame: int, space: str = "world") -> Pose:
        frame = int(np.clip(frame, 0, self.num_frames - 1))
        u, n = self._root_free(frame)
        if space == "world":
            R, t, joints = self.root_world[frame], self.J0 + self.world_transl[frame], self.world_joints[frame]
        else:
            R, t, joints = self.root_cam[frame], self.J0 + self.cam_transl[frame], self.cam_joints[frame]
        verts = (u @ R.T + t).astype(np.float32)
        normals = (n @ R.T).astype(np.float32)
        return Pose(joints, verts, normals)

    # ------------------------------------------------------------------ camera
    def camera_in_world(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the (fixed) video camera stood in the 3D view: position and rotation (camera axes in world),
        the median over the take."""
        seen = self.present if self.present.any() else np.ones(self.num_frames, bool)
        R_c2w = (self.root_world @ np.transpose(self.root_cam, (0, 2, 1)))[seen]  # (F, 3, 3)
        centre = np.einsum("fij,fj->fi", R_c2w, -(self.J0 + self.cam_transl[seen])) + self.J0 + self.world_transl[seen]
        mid = int(np.argsort(centre[:, 0])[len(centre) // 2])
        return np.median(centre, axis=0), R_c2w[mid]

    def visible(self, frame: int) -> bool:
        return bool(self.present[int(np.clip(frame, 0, self.num_frames - 1))])


class Take:
    """One processed video: outputs/<name>/ (person 1) and person2/, person3/ ... for more people."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.name = self.folder.name
        dirs = [self.folder]
        info = self.folder / PEOPLE_FILE
        if info.exists():
            try:
                dirs = [(self.folder / e["dir"]).resolve() for e in json.loads(info.read_text())["people"]]
            except (ValueError, KeyError):
                pass
        self.people = [Actor(d, i) for i, d in enumerate(dirs) if (d / SCENE_FILE).exists()]
        if not self.people:
            raise FileNotFoundError(f"no {SCENE_FILE} in {self.folder}")
        first = self.people[0]
        self.fps, self.num_frames, self.video_size, self.K = first.fps, first.num_frames, first.video_size, first.K
        self.parents = first.parents
        self.height = max(a.height for a in self.people)
        self.video_path = self.folder / VIDEO_FILE

    def camera_in_world(self) -> tuple[np.ndarray, np.ndarray]:
        return self.people[0].camera_in_world()

    def centre(self, frame: int) -> np.ndarray:
        """Middle of the people in view (pelvis positions, world)."""
        frame = int(np.clip(frame, 0, self.num_frames - 1))
        seen = [a.world_joints[min(frame, a.num_frames - 1), 0] for a in self.people if a.visible(frame)]
        if not seen:
            seen = [self.people[0].world_joints[min(frame, self.people[0].num_frames - 1), 0]]
        return np.mean(seen, axis=0)


def find_takes(outputs: Path) -> list[Path]:
    if not outputs.is_dir():
        return []
    takes = [p for p in outputs.iterdir() if p.is_dir() and (p / SCENE_FILE).exists()]
    return sorted(takes, key=lambda p: (p / SCENE_FILE).stat().st_mtime, reverse=True)
