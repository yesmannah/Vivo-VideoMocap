"""Keeps "down" where it is when the camera does not move.

GVHMR guesses the direction of gravity anew on every frame. While someone stands the guesses agree within a few degrees,
but when they fall or lie down the guess can turn by ten degrees and more, and the whole body leans out of the floor.
A camera that stands still sees gravity in one direction only: the one found while the person is upright. Where a frame's
guess is clearly off it and the body is down (falling, lying), the body is turned back. Standing, walking and bending over
stay exactly as GVHMR made them: a turn there would only make the feet slide.

Nothing is changed when the camera moves, when that cannot be told, or when the person is hardly ever upright.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from common import aa_to_mat, mat_to_aa, smplx_forward

STILL = 0.01         # the picture may shift by this much of its width (a tripod that is touched, compression)
UPRIGHT_DEG = 30.0   # the trunk this close to vertical counts as upright
UPRIGHT_SEC = 1.5    # so much of it is needed
AGREE_DEG = 3.0      # and this is how well its guesses must agree (median distance from their middle)
FROM_DEG, FULL_DEG = 5.0, 8.0  # a guess this far off begins to be corrected / is corrected fully
HIGH_M, DOWN_M = 0.70, 0.50    # a pelvis this far above the lowest point of the body: not down yet / down
UP = np.array([0.0, 1.0, 0.0])


def picture_shift(video, boxes=None, samples=16):
    """How far the background moves in the video, as a part of its width (largest over the samples); None if unknown."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orb = cv2.ORB_create(2500)
    seen = []
    for f in np.unique(np.linspace(0, max(n - 1, 0), samples).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if not ok:
            continue
        k = 960.0 / max(im.shape[:2])
        im = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        mask = np.full(im.shape, 255, np.uint8)
        if boxes is not None and f < len(boxes):
            x0, y0, x1, y1 = (np.asarray(boxes[f]) * k).astype(int)
            mask[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 0
        seen.append((im.shape, *orb.detectAndCompute(im, mask)))
    cap.release()
    if len(seen) < 3:
        return None
    match = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    (h, w), k0, d0 = seen[len(seen) // 2]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]], float)
    worst = 0.0
    for i, (_, k1, d1) in enumerate(seen):
        if i == len(seen) // 2:
            continue
        if d0 is None or d1 is None:
            return None
        pairs = match.match(d0, d1)
        if len(pairs) < 30:
            return None
        a = np.float32([k0[m.queryIdx].pt for m in pairs])
        b = np.float32([k1[m.trainIdx].pt for m in pairs])
        M, inside = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inside.sum() < 25:
            return None
        worst = max(worst, float(np.linalg.norm(corners @ M[:, :2].T + M[:, 2] - corners, axis=1).max()) / w)
    return worst


def level(glob_p, incam_p, body, fps, present=None):
    """Turns glob_p["global_orient"] in place. Returns what was done: {used, why, turned, most_deg}."""
    Rw, Rc = aa_to_mat(glob_p["global_orient"]), aa_to_mat(incam_p["global_orient"])
    F = len(Rw)
    present = np.ones(F, bool) if present is None else present
    up_cam = np.einsum("fij,fkj,k->fi", Rc, Rw, UP)  # GVHMR's "up", as the camera sees it
    J, V = smplx_forward(body, glob_p)
    trunk = J[:, [16, 17]].mean(1) - J[:, [1, 2]].mean(1)
    trunk /= np.maximum(np.linalg.norm(trunk, axis=1, keepdims=True), 1e-9)
    feet_down = J[:, 0, 1] - J[:, [7, 8], 1].mean(1) > 0.5 * np.linalg.norm(J[:, 0] - J[:, [7, 8]].mean(1), axis=1)
    upright = present & (trunk[:, 1] > np.cos(np.radians(UPRIGHT_DEG))) & feet_down
    if upright.sum() < UPRIGHT_SEC * fps:
        return dict(used=False, why="the person is hardly ever upright")
    steady = np.median(up_cam[upright], axis=0)
    steady /= np.linalg.norm(steady)
    off = np.degrees(np.arccos(np.clip(up_cam @ steady, -1, 1)))
    if np.median(off[upright]) > AGREE_DEG:
        return dict(used=False, why="the direction of gravity is unsure even while the person is upright")
    w = np.clip((off - FROM_DEG) / (FULL_DEG - FROM_DEG), 0, 1)
    down = np.clip((HIGH_M - (J[:, 0, 1] - V[:, :, 1].min(1))) / (HIGH_M - DOWN_M), 0, 1)
    down *= np.clip((np.degrees(np.arccos(np.clip(trunk[:, 1], -1, 1))) - 30.0) / 20.0, 0, 1)  # not squatting
    w = np.minimum(w * w * (3 - 2 * w), down * down * (3 - 2 * down))
    if not (w > 0).any():
        return dict(used=True, why="", turned=0, most_deg=0.0)
    lean = np.einsum("fij,fkj,k->fi", Rw, Rc, steady)  # where the true "up" points in GVHMR's world
    axis = np.cross(lean, UP)
    turn = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9) * np.radians(off)[:, None] * w[:, None]
    turn = gaussian_filter1d(turn, 0.08 * fps, axis=0, mode="nearest")
    turn_body(glob_p, J, turn)
    deg = np.degrees(np.linalg.norm(turn, axis=1))
    return dict(used=True, why="", turned=int((deg > 1).sum()), most_deg=float(deg.max()))


def turn_body(glob_p, J, turn):
    """Turns the whole body in the world by `turn` (axis-angle per frame), keeping the feet where they are on the floor."""
    Q = R.from_rotvec(turn).as_matrix()
    glob_p["global_orient"] = mat_to_aa(Q @ aa_to_mat(glob_p["global_orient"]))
    feet = J[:, [7, 8]].mean(1) - J[:, 0]  # the turn is about the pelvis
    move = feet - np.einsum("fij,fj->fi", Q, feet)
    glob_p["transl"] = glob_p["transl"] + move * [1.0, 0.0, 1.0]


def level_take(gdir, glob_p, incam_p, body, fps):
    """level() for a take folder, when its camera stands still."""
    import torch

    F = len(glob_p["global_orient"])
    boxes = gdir / "preprocess" / "bbx.pt"
    boxes = torch.load(boxes, map_location="cpu")["bbx_xyxy"].numpy() if boxes.exists() else None
    video = next((v for v in (gdir / "0_input_video.mp4", gdir.parent / "0_input_video.mp4") if v.exists()), None)
    shift = picture_shift(video, boxes) if video else None
    if shift is None or shift > STILL:
        return dict(used=False, why="cannot tell if the camera stands still" if shift is None else "the camera moves")
    present = None
    if (gdir / "track.npz").exists():
        p = np.load(gdir / "track.npz")["present"][:F]
        present = np.concatenate([p, np.zeros(F - len(p), bool)]).astype(bool)
    return level(glob_p, incam_p, body, fps, present)


# ---------------------------------------------------------------- a body that lies still rests on the floor
LOW = 0.50           # m: the pelvis at most this far above the lowest point of the body,
LYING_DEG = 50.0     # the trunk at least this far from vertical,
SLOW = 0.35          # m/s: and pelvis and shoulders hardly moving, count as lying
LYING_SEC = 0.3      # for at least this long
MOST_REST_DEG = 30.0 # a body that would have to turn further to come to rest is left as it is
INFO = "level.json"


def lying_still(J, low, fps, present=None):
    """Frames in which the body lies on the ground without moving much. J (F,J,3) world joints, low (F,) lowest point."""
    F = len(J)
    trunk = J[:, [16, 17]].mean(1) - J[:, [1, 2]].mean(1)
    tilt = np.degrees(np.arccos(np.clip(trunk[:, 1] / np.maximum(np.linalg.norm(trunk, axis=1), 1e-9), -1, 1)))
    P = np.stack([J[:, 0], J[:, [16, 17]].mean(1)], 1)
    k = max(1, int(round(0.1 * fps)))
    i = np.arange(F)
    a, b = np.maximum(i - k, 0), np.minimum(i + k, F - 1)
    speed = np.linalg.norm(P[b] - P[a], axis=-1).max(1) * fps / np.maximum(b - a, 1)
    ok = (J[:, 0, 1] - low < LOW) & (tilt > LYING_DEG) & (speed < SLOW)
    if present is not None:
        ok &= present
    for s, e in runs(ok):
        if e - s < LYING_SEC * fps:
            ok[s:e] = False
    return ok


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)


def ease(mask, fps, sec=0.35):
    """1 where the mask holds, running out smoothly over `sec` on either side."""
    if not mask.any():
        return np.zeros(len(mask))
    at = np.flatnonzero(mask)
    i = np.arange(len(mask))
    k = np.searchsorted(at, i)
    d = np.minimum(np.abs(i - at[np.clip(k, 0, len(at) - 1)]), np.abs(i - at[np.clip(k - 1, 0, len(at) - 1)]))
    w = np.clip(1 - d / (sec * fps), 0, 1)
    return w * w * (3 - 2 * w)


def rest_turn(V, faces):
    """The smallest turn (axis-angle) that puts a stiff body on a side it can lie on: its weight over what touches."""
    from scipy.spatial import ConvexHull

    T = V[faces]
    vol = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2]))
    com = (T.sum(1) / 4 * vol[:, None]).sum(0) / vol.sum()
    H = ConvexHull(V)
    N = H.equations[:, :3]
    A = V[H.simplices]
    foot = com - (np.einsum("ij,j->i", N, com) + H.equations[:, 3])[:, None] * N  # the weight's foot on each side's plane
    inside = np.ones(len(N), bool)
    side = np.einsum("ij,ij->i", np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), N)
    for i in range(3):
        p, q = A[:, i], A[:, (i + 1) % 3]
        inside &= np.einsum("ij,ij->i", np.cross(q - p, foot - p), N) * np.sign(side) >= -1e-9
    if not inside.any():
        return None
    N = N[inside]
    n = N[np.argmin(N[:, 1])]  # the one that already faces down the most
    axis = np.cross(n, -UP)
    s = np.linalg.norm(axis)
    return axis / max(s, 1e-9) * np.arctan2(s, -n[1])


def settle(glob_p, body, fps, present=None, every=5):
    """Turns glob_p["global_orient"] in place so that a body lying still lies on the floor. Returns what was done."""
    J, V = smplx_forward(body, glob_p)
    still = lying_still(J, V[:, :, 1].min(1), fps, present)
    if not still.any():
        return dict(lying=0, rest_deg=0.0)
    F = len(J)
    at, turns = [], []
    for s, e in runs(still):
        for f in range(s, e, every):
            t = rest_turn(V[f].astype(np.float64), body.faces.astype(int))
            if t is not None and np.linalg.norm(t) < np.radians(MOST_REST_DEG):
                at.append(f)
                turns.append(t)
            else:
                still[f:min(f + every, e)] = False
    if not at:
        return dict(lying=int(still.sum()), rest_deg=0.0)
    at, turns = np.array(at), np.array(turns)
    # which side a body rests on can flip between neighbouring frames: the middle of half a second, then smoothed
    half = 0.25 * fps
    turns = np.stack([np.median(turns[np.abs(at - f) <= half], axis=0) for f in at])
    turn = np.stack([np.interp(np.arange(F), at, turns[:, i]) for i in range(3)], 1)
    turn = gaussian_filter1d(turn, 0.15 * fps, axis=0, mode="nearest") * ease(still, fps)[:, None]
    turn_body(glob_p, J, turn)
    return dict(lying=int(still.sum()), rest_deg=float(np.degrees(np.linalg.norm(turn, axis=1)).max()))


def floor_under(low, ground, still, fps):
    """The floor curve with a body that lies still put on it: its lowest point touches, eased in and out."""
    if not still.any():
        return ground
    at = np.flatnonzero(still)
    gap = gaussian_filter1d(np.interp(np.arange(len(low)), at, (low - ground)[at]), 0.1 * fps, mode="nearest")
    return ground + gap * ease(still, fps)


def read_info(gdir):
    import json

    try:
        return json.loads((gdir / INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
