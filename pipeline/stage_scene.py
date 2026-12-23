"""Stage: write a compact scene file for the Vivo VideoMocap viewer.

The viewer has no torch / SMPL-X code, so this stage bakes what it needs into <gvhmr_dir>/vivo_scene.npz:
  - the subject's rest mesh (SMPL-X shaped by the mean betas), faces, 4 skin weights per vertex
  - rest joints and parents (55 SMPL-X joints)
  - per-frame local joint rotations (axis-angle), root rotation + translation in world and in camera space
  - camera intrinsics, video size/fps, ground offset
  - raw WiLoR 2D hand keypoints (for the "hand keypoints" overlay)
The viewer skins the mesh itself (linear blend skinning, no pose blend shapes).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import aa_to_mat, full_pose_aa, make_smplx, mat_to_aa, motion_file, motion_stamp, smplx_forward, video_fps  # noqa: E402

from level import floor_under, lying_still, read_info  # noqa: E402

SCENE_VERSION = 4  # 3: per-frame floor; 4: floor from foot contacts (long jumps kept), optional
KEYS = ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "transl", "betas"]


def load_person(gdir):
    res = dict(np.load(motion_file(gdir)))
    pw = {k: res[f"global_{k}"] for k in KEYS}
    pc = {k: res[f"incam_{k}"] for k in KEYS}
    track = gdir / "track.npz"
    F = pw["global_orient"].shape[0]
    present = np.load(track)["present"][:F] if track.exists() else np.ones(F, bool)
    if len(present) < F:
        present = np.concatenate([present, np.zeros(F - len(present), bool)])
    return res, pw, pc, present


def rest_shape(body, betas):
    import torch

    with torch.no_grad():
        b = torch.as_tensor(betas, dtype=torch.float32)
        v_shaped = body.v_template[None] + torch.einsum("bl,mkl->bmk", b, body.shapedirs[:, :, : b.shape[1]])
        rest_joints = torch.einsum("jv,bvk->bjk", body.J_regressor, v_shaped)[0].numpy()
    return v_shaped[0].numpy(), rest_joints


def mean_rotation(mats):
    U, _, Vt = np.linalg.svd(mats.sum(0))
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def camera_to_world(pw, pc, J0, present):
    """The fixed camera in this person's GVHMR world: x_world = R @ x_cam + t (from the frames in view)."""
    Rw, Rc = aa_to_mat(pw["global_orient"]), aa_to_mat(pc["global_orient"])
    R = mean_rotation((Rw @ np.transpose(Rc, (0, 2, 1)))[present])
    t = ((J0 + pw["transl"]) - (J0 + pc["transl"]) @ R.T)[present].mean(0)
    return R, t


def normalisation(body, pw, betas):
    """Ground at y = 0, start at the origin, facing +Z on the first frame (as the overlay renderer does)."""
    F = pw["global_orient"].shape[0]
    pf = {**pw, "betas": np.repeat(betas, F, 0)}
    idx = np.unique(np.concatenate([[0], np.linspace(0, F - 1, min(F, 120)).astype(int)]))
    joints_w, verts_w = smplx_forward(body, {k: v[idx] for k, v in pf.items()})
    j0 = joints_w[0]
    offset = np.array([j0[0, 0], verts_w[:, :, 1].min(), j0[0, 2]])
    left = (j0[1] - j0[2]) + (j0[16] - j0[17])
    x_dir = np.array([left[0], 0.0, left[2]])
    x_dir = x_dir / max(np.linalg.norm(x_dir), 1e-8)
    y_dir = np.array([0.0, 1.0, 0.0])
    R_face = np.stack([x_dir, y_dir, np.cross(x_dir, y_dir)], axis=-1)  # ayfz -> ay
    return offset, R_face.T


FOOT_JOINTS = (7, 8, 10, 11)  # left / right ankle (heel side), left / right foot (ball of the foot)


def lowest_per_frame(body, params, betas, batch=256):
    """Height of the lowest point of the body (normally a heel or toe), the foot joints and the body's joints, on every
    frame."""
    F = params["global_orient"].shape[0]
    low = np.empty(F)
    feet = np.empty((F, len(FOOT_JOINTS), 3))
    all_joints = np.empty((F, 22, 3))
    for s in range(0, F, batch):
        sl = slice(s, min(s + batch, F))
        part = {k: v[sl] for k, v in params.items()}
        part["betas"] = np.repeat(betas, sl.stop - sl.start, 0)
        joints, verts = smplx_forward(body, part)
        low[sl] = verts[:, :, 1].min(1)
        feet[sl] = joints[:, FOOT_JOINTS]
        all_joints[sl] = joints[:, :22]
    return low, feet, all_joints


def _running(values, size, fn):
    """fn (min, max, mean, median) over a window of `size` frames around each frame, along the first axis."""
    half = size // 2
    padded = np.pad(values, [(half, half)] + [(0, 0)] * (values.ndim - 1), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    return fn(windows, axis=-1)


def foot_contacts(feet, low, present, fps, speed=0.35, near=0.04):
    """Frames where a foot is planted: some foot joint barely moves and is (nearly) the lowest part of the feet.

    A planted foot stands still; a foot in the air moves (or falls). The test uses speed, not height, so it does
    not care where GVHMR's drifting floor is, and it finds no contact while the body is in the air, however long.
    """
    F = len(low)
    vel = np.zeros(feet.shape[:2])
    if F > 2:
        vel[1:-1] = np.linalg.norm(feet[2:] - feet[:-2], axis=-1) * fps / 2.0
        vel[0], vel[-1] = vel[1], vel[-2]
    vel = _running(vel, 5, np.median) if F >= 5 else vel  # one noisy frame does not break a contact
    lowest_foot = feet[:, :, 1].min(1, keepdims=True)
    planted = (vel < speed) & (feet[:, :, 1] < lowest_foot + near)
    return planted.any(1) & present


def floor_curve(low, contact, present, fps, smooth_sec=1.0, max_drift=0.04):
    """Where the floor is on each frame, from the lowest point of the body on frames with a planted foot, bridged
    across the frames in between (jumps, lifted feet) and smoothed, so only GVHMR's slow drift is removed.
    Returns (floor per frame, how it was found)."""
    F = len(low)
    seen = np.flatnonzero(present) if present.any() else np.arange(F)
    frames = np.flatnonzero(contact)
    if len(frames) < max(3, 0.05 * len(seen)):
        # (almost) never on the ground, e.g. hanging or on wires: one floor for the whole take, as before
        return np.full(F, low[seen].min()), "no foot contacts found: one floor height for the whole take"
    samples = low[frames]
    if len(samples) >= 9:
        samples = _running(samples, 9, np.median)  # drop single bad contacts
    # GVHMR's floor drifts slowly (a few cm per second at most); a body that rises faster is in the air, even when
    # its feet are still (hanging, wires). So the floor is the lowest of the contacts, each allowed to slope away
    # at no more than max_drift per second: a two-pass distance transform.
    step = max_drift / fps
    ground = np.full(F, np.inf)
    ground[frames] = samples
    for t in range(1, F):
        ground[t] = min(ground[t], ground[t - 1] + step)
    for t in range(F - 2, -1, -1):
        ground[t] = min(ground[t], ground[t + 1] + step)
    ground[: frames[0]] = ground[frames[0]]  # before the first / after the last contact: flat
    ground[frames[-1] + 1:] = ground[frames[-1]]
    size = max(3, int(round(smooth_sec * fps)) | 1)
    ground = _running(ground, size, np.mean)
    return ground, f"feet planted on {100 * len(frames) / len(seen):.0f}% of the frames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gvhmr_dir", required=True)
    ap.add_argument("--video", default=None, help="the working video (default: <gvhmr_dir>/0_input_video.mp4)")
    ap.add_argument("--ref_dir", default=None, help="person 1 of the take: other people are placed in its world")
    ap.add_argument("--floor", choices=["contact", "once"], default="contact",
                    help="contact: planted feet on the floor on every frame (default); once: one floor height for the take")
    args = ap.parse_args()
    gdir = Path(args.gvhmr_dir).resolve()
    video = Path(args.video).resolve() if args.video else gdir / "0_input_video.mp4"
    ref_dir = Path(args.ref_dir).resolve() if args.ref_dir else gdir

    res, pw, pc, present = load_person(gdir)
    F = pw["global_orient"].shape[0]
    body = make_smplx()
    betas = pw["betas"].mean(0, keepdims=True)
    v_shaped, rest_joints = rest_shape(body, betas)
    W = body.lbs_weights.numpy()  # (V, 55)
    top = np.argsort(-W, axis=1)[:, :4]
    tw = np.take_along_axis(W, top, axis=1)
    tw = tw / np.clip(tw.sum(1, keepdims=True), 1e-8, None)
    J0 = rest_joints[0].astype(np.float64)

    local = full_pose_aa(pw)  # (F,55,3); index 0 = world root orientation
    cam_root = pc["global_orient"].astype(np.float32)
    root = aa_to_mat(local[:, 0])
    pelvis = J0[None] + pw["transl"]

    if ref_dir != gdir:
        # Each GVHMR run has its own world (own start point and heading). Put this person into person 1's world
        # through the shared, fixed camera: turn about the vertical and shift so its path matches where the camera
        # saw it, keeping GVHMR's own (steadier) world motion.
        _, rpw, rpc, rpresent = load_person(ref_dir)
        rbetas = rpw["betas"].mean(0, keepdims=True)
        _, rjoints = rest_shape(body, rbetas)
        R_ref, t_ref = camera_to_world(rpw, rpc, rjoints[0].astype(np.float64), rpresent)
        R_own, _ = camera_to_world(pw, pc, J0, present)
        M = R_ref @ R_own.T  # own world -> ref world, ideally a turn about Y
        yaw = np.arctan2(M[0, 2] - M[2, 0], M[0, 0] + M[2, 2])
        c, s_ = np.cos(yaw), np.sin(yaw)
        Ry = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
        target = (J0[None] + pc["transl"]) @ R_ref.T + t_ref  # where the camera puts the pelvis, in ref world
        shift = (target - pelvis @ Ry.T)[present].mean(0)
        root = Ry[None] @ root
        pelvis = pelvis @ Ry.T + shift
        offset, R_T = normalisation(body, rpw, rbetas)
        print(f"[scene] placed in person 1's world: turn {np.degrees(yaw):.1f} deg, shift {np.round(shift, 2)} m")
    else:
        offset, R_T = normalisation(body, pw, betas)

    local[:, 0] = mat_to_aa(R_T[None] @ root)
    world_pelvis = (pelvis - offset[None]) @ R_T.T
    world_transl = world_pelvis - J0[None]
    fps, n, w, h = video_fps(video)
    fps = float(res["fps"]) if "fps" in res else fps

    moved = {**pw, "global_orient": local[:, 0], "transl": world_transl}
    low, feet, joints = lowest_per_frame(body, moved, betas)
    seen = present if present.any() else np.ones(F, bool)
    if args.floor == "contact":
        # planted feet on the floor (y = 0) on every frame, not only on average: removes GVHMR's slow height drift
        contact = foot_contacts(feet, low, present, fps)
        ground, how = floor_curve(low, contact, present, fps)
        if read_info(gdir).get("used"):  # someone lying still touches the floor too, with more than the feet
            still = lying_still(joints, low, fps, present)
            ground = floor_under(low, ground, still, fps)
            if still.any():
                how += f", lying on {100 * still.sum() / max(seen.sum(), 1):.0f}%"
        print(f"[scene] floor: {how}; drift {np.ptp(ground[seen]) * 100:.1f} cm removed; planted feet "
              f"{np.median((low - ground)[contact]) * 100 if contact.any() else 0:.1f} cm above the floor (median)")
    else:
        # GVHMR's own heights: only the lowest point of the whole take is put on the floor
        ground = np.full(F, low[seen].min())
        print("[scene] floor: one floor height for the whole take (Feet on Floor is off)")
    world_transl[:, 1] -= ground
    air = (low - ground)[seen]
    print(f"[scene] feet: highest {air.max() * 100:.0f} cm above the floor, lowest {air.min() * 100:.1f} cm")
    local = local.astype(np.float32)

    out = dict(
        version=np.int32(SCENE_VERSION),
        fps=np.float32(fps), num_frames=np.int32(F), video_size=np.array([w, h], np.int32),
        faces=body.faces.astype(np.int32),
        v_rest=v_shaped.astype(np.float32), skin_joints=top.astype(np.int16), skin_weights=tw.astype(np.float32),
        rest_joints=rest_joints.astype(np.float32), parents=body.parents.numpy().astype(np.int32),
        local_aa=local,
        world_transl=world_transl.astype(np.float32),
        cam_root_aa=cam_root, cam_transl=pc["transl"].astype(np.float32),
        K=res["K"].astype(np.float32),
        present=present.astype(bool),
        floor_mode=np.array(args.floor),
        motion_stamp=np.array(motion_stamp(gdir)),  # which motion (merged or cleaned, and when) the scene shows
    )
    hp = gdir / "hands_raw.npz"
    if hp.exists():
        hands = dict(np.load(hp))
        for s in ("left", "right"):
            out[f"{s}_kp2d"] = hands[f"{s}_kp2d"].astype(np.float32)
            out[f"{s}_kp_valid"] = hands[f"{s}_valid"].astype(bool)
    np.savez_compressed(gdir / "vivo_scene.npz", **out)
    print(f"[scene] saved {gdir / 'vivo_scene.npz'} ({F} frames)")


if __name__ == "__main__":
    main()
