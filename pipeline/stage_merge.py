"""Stage 3: merge GVHMR body + WiLoR hands into SMPL-X, clean + smooth, save params.

- Keeps the direction of gravity steady when the camera stands still, and rests a lying body on the floor (level.py).
- Turns the arms onto the 2D keypoints of the video (arm_fit.py).
- Converts MANO hand rotations into the SMPL-X hand frame (Kabsch-aligned templates).
- Replaces the wrist rotation with WiLoR's hand orientation (relative to GVHMR's forearm).
- Rejects outlier frames, fills short gaps with slerp, cross-fades to a relaxed hand on long gaps.
- Temporal Gaussian smoothing on quaternions.

Output: <gvhmr_dir>/smplx_result.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    L_ELBOW, L_WRIST, R_ELBOW, R_HAND0, R_WRIST, aa_to_mat, full_pose_aa, global_rotations,
    kabsch, load_gvhmr, make_mano, make_smplx, mat_to_aa, mirror_mat, smplx_forward, video_fps,
)

WRIST = {"left": L_WRIST, "right": R_WRIST}
ELBOW = {"left": L_ELBOW, "right": R_ELBOW}


# ---------------------------------------------------------------- quaternion helpers
def mats_to_quat(m):
    q = R.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(m.shape[:-2] + (4,))
    return make_continuous(q)


def make_continuous(q):
    """Flip quaternion signs so consecutive frames are on the same hemisphere. q: (F, ..., 4)."""
    q = q.copy()
    for t in range(1, q.shape[0]):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0
        q[t][flip] *= -1
    return q


def quat_to_mats(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return R.from_quat(q.reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))


def smooth_quat(q, sigma):
    if sigma <= 0:
        return q
    q = make_continuous(q)
    qs = gaussian_filter1d(q, sigma=sigma, axis=0, mode="nearest")
    return qs / np.linalg.norm(qs, axis=-1, keepdims=True)


def angle_between(ma, mb):
    rel = np.einsum("...ji,...jk->...ik", ma, mb)
    cos = np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos))


# ---------------------------------------------------------------- gap filling
def fill_rotations(mats, valid, fallback, max_gap, xfade):
    """mats (F,J,3,3) measured; valid (F,); fallback (F,J,3,3).
    Short gaps -> slerp between neighbours. Long gaps -> cross-fade towards fallback."""
    F, J = mats.shape[:2]
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return fallback.copy(), np.zeros(F)
    filled = np.empty_like(mats)
    t_all = np.arange(F)
    for j in range(J):
        rots = R.from_matrix(mats[idx, j])
        if len(idx) == 1:
            filled[:, j] = mats[idx[0], j]
            continue
        tq = np.clip(t_all, idx[0], idx[-1])
        filled[:, j] = Slerp(idx, rots)(tq).as_matrix()  # holds ends constant
    # weight = 1 where measured or inside a short gap, 0 in long gaps / outside coverage
    w = valid.astype(float).copy()
    gaps = np.flatnonzero(np.diff(np.r_[1, valid.astype(int), 1]) != 0).reshape(-1, 2)
    for s, e in gaps:  # [s, e) invalid runs
        inner = s > 0 and e < F
        if inner and (e - s) <= max_gap:
            w[s:e] = 1.0
    if xfade > 0:
        w = np.clip(gaussian_filter1d(w, sigma=xfade, mode="nearest"), 0, 1)
        w[valid] = np.maximum(w[valid], 0.999)  # keep measurements intact
    out = np.empty_like(mats)
    for j in range(J):
        qa = R.from_matrix(fallback[:, j]).as_quat()
        qb = R.from_matrix(filled[:, j]).as_quat()
        dot = np.sum(qa * qb, axis=-1, keepdims=True)
        qb = np.where(dot < 0, -qb, qb)
        q = (1 - w[:, None]) * qa + w[:, None] * qb  # nlerp, fine for blending
        out[:, j] = quat_to_mats(q)
    return out, w


def reject_outliers(mats, valid, thresh_deg, win):
    """Mark frames whose rotation jumps away from a robust (median) trajectory."""
    if valid.sum() < win:
        return valid
    v = valid.copy()
    idx = np.flatnonzero(v)
    q = make_continuous(R.from_matrix(mats[idx]).as_quat())
    qm = median_filter(q, size=(win, 1), mode="nearest")
    qm /= np.linalg.norm(qm, axis=-1, keepdims=True)
    ang = angle_between(R.from_quat(q).as_matrix(), R.from_quat(qm).as_matrix())
    v[idx[ang > thresh_deg]] = False
    return v


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gvhmr_dir", required=True)
    ap.add_argument("--fps", type=float, default=None, help="source fps (default: read from 0_input_video.mp4)")
    ap.add_argument("--min_conf", type=float, default=0.3, help="hand detector confidence threshold")
    ap.add_argument("--wrist_weight", type=float, default=1.0, help="0 = keep GVHMR wrist, 1 = use WiLoR wrist")
    ap.add_argument("--max_gap_sec", type=float, default=0.4, help="gaps shorter than this are interpolated")
    ap.add_argument("--xfade_sec", type=float, default=0.12, help="cross-fade to relaxed hand on long gaps")
    ap.add_argument("--outlier_deg", type=float, default=45.0)
    ap.add_argument("--smooth_wrist_sec", type=float, default=0.035)
    ap.add_argument("--smooth_finger_sec", type=float, default=0.045)
    ap.add_argument("--smooth_body_sec", type=float, default=0.0, help="extra body smoothing (GVHMR is already smooth)")
    ap.add_argument("--no_arm_fit", action="store_true", help="keep GVHMR's arms, do not turn them onto the 2D keypoints")
    ap.add_argument("--level", choices=["auto", "off"], default="auto",
                    help="auto: one direction of gravity when the camera stands still, lying bodies rest on the floor")
    args = ap.parse_args()

    gdir = Path(args.gvhmr_dir).resolve()
    glob_p, incam_p, K = load_gvhmr(gdir)
    hands = dict(np.load(gdir / "hands_raw.npz"))
    F = glob_p["global_orient"].shape[0]
    fps = args.fps or video_fps(gdir / "0_input_video.mp4")[0] or 30.0
    print(f"[merge] frames={F} fps={fps:.2f}")

    # --- MANO -> SMPL-X right-hand frame alignment from rest templates
    body = make_smplx()
    info = dict(used=False, why="turned off")
    if args.level == "auto":
        from level import level_take

        info = level_take(gdir, glob_p, incam_p, body, fps)
        print("[merge] gravity: " + (f"steady; {info['turned']} frames turned back, {info['most_deg']:.0f} deg at most"
                                     if info["used"] else f"as GVHMR sees it ({info['why']})"), flush=True)
    if not args.no_arm_fit:
        from arm_fit import fit_take

        fitted = fit_take(gdir, glob_p, incam_p, K, body, fps)
        if fitted:
            print("[merge] arms turned onto the video: " + ", ".join(
                f"{k[:-3].replace('_', ' ')} {a:.1f} -> {b:.1f} cm" for k, (a, b) in
                ((k, v) for k, v in fitted.items() if k.endswith("_cm"))), flush=True)
    mano = make_mano()
    import torch
    with torch.no_grad():
        mj = mano(global_orient=torch.zeros(1, 3), hand_pose=torch.zeros(1, 45), betas=torch.zeros(1, 10)).joints[0, :16].numpy()
    zero = {k: np.zeros((1, d)) for k, d in [("global_orient", 3), ("body_pose", 63), ("transl", 3), ("betas", 10)]}
    sj, _ = smplx_forward(body, zero)
    sj = sj[0]
    src = mj[1:16] - mj[0]
    dst = sj[R_HAND0:R_HAND0 + 15] - sj[R_WRIST]
    A = kabsch(src, dst)
    resid = np.linalg.norm((A @ src.T).T - dst, axis=1).mean() * 1000
    print(f"[merge] MANO->SMPL-X alignment angle={np.degrees(np.arccos(np.clip((np.trace(A)-1)/2,-1,1))):.1f}deg, residual={resid:.1f}mm")
    A_side = {"right": A, "left": mirror_mat(A)}

    # relaxed fallback hand pose (SMPL-X mean hand), expressed for flat_hand_mean=True
    import smplx
    from common import BODY_MODELS
    relaxed = {}
    try:
        mm = smplx.create(str(BODY_MODELS), model_type="smplx", gender="neutral", use_pca=False, flat_hand_mean=False)
        relaxed["left"] = mm.left_hand_mean.numpy().reshape(15, 3)
        relaxed["right"] = mm.right_hand_mean.numpy().reshape(15, 3)
    except Exception as e:  # pragma: no cover
        print(f"[merge] could not load mean hand pose ({e}); using flat hand")
        relaxed = {s: np.zeros((15, 3)) for s in ("left", "right")}

    # --- body FK in camera frame (for forearm orientation)
    parents = body.parents.numpy()
    local_incam = aa_to_mat(full_pose_aa(incam_p))  # (F,55,3,3)
    glob_incam = global_rotations(local_incam, parents)

    out_global = {k: v.copy() for k, v in glob_p.items()}
    out_incam = {k: v.copy() for k, v in incam_p.items()}
    stats = {}
    for side in ("left", "right"):
        valid = hands[f"{side}_valid"] & (hands[f"{side}_conf"] >= args.min_conf)
        go = hands[f"{side}_global_orient"]  # (F,3,3) camera frame, true side
        hp = hands[f"{side}_hand_pose"]  # (F,15,3,3)
        As = A_side[side]
        G = go @ As.T  # SMPL-X wrist global rotation in camera frame
        fingers = np.einsum("ij,fkjl,ml->fkim", As, hp, As)  # A h A^T
        wrist_local = np.einsum("fji,fjk->fik", glob_incam[:, ELBOW[side]], G)

        n0 = valid.sum()
        valid = reject_outliers(wrist_local, valid, args.outlier_deg, win=max(5, int(round(fps * 0.15)) | 1))
        stats[side] = (int(n0), int(valid.sum()))

        gv_wrist = local_incam[:, WRIST[side]]
        fb_fingers = np.broadcast_to(aa_to_mat(relaxed[side]), (F, 15, 3, 3)).copy()
        max_gap = int(round(args.max_gap_sec * fps))
        xf = args.xfade_sec * fps

        wl, w = fill_rotations(wrist_local[:, None], valid, gv_wrist[:, None], max_gap, xf)
        fg, _ = fill_rotations(fingers, valid, fb_fingers, max_gap, xf)
        if args.wrist_weight < 1:
            qa, qb = mats_to_quat(gv_wrist), mats_to_quat(wl[:, 0])
            qb = np.where(np.sum(qa * qb, -1, keepdims=True) < 0, -qb, qb)
            wl = quat_to_mats((1 - args.wrist_weight) * qa + args.wrist_weight * qb)[:, None]

        wl = quat_to_mats(smooth_quat(mats_to_quat(wl), args.smooth_wrist_sec * fps))
        fg = quat_to_mats(smooth_quat(mats_to_quat(fg), args.smooth_finger_sec * fps))

        bi = WRIST[side] - 1  # body_pose index (joint 1 -> body_pose[0])
        for d in (out_global, out_incam):
            bp = d["body_pose"].reshape(F, 21, 3)
            bp[:, bi] = mat_to_aa(wl[:, 0])
            d["body_pose"] = bp.reshape(F, 63)
            d[f"{side}_hand_pose"] = mat_to_aa(fg).reshape(F, 45)

    if args.smooth_body_sec > 0:
        sig = args.smooth_body_sec * fps
        for d in (out_global, out_incam):
            bp = aa_to_mat(d["body_pose"].reshape(F, 21, 3))
            keep = bp[:, [L_WRIST - 1, R_WRIST - 1]].copy()
            bp = quat_to_mats(smooth_quat(mats_to_quat(bp), sig))
            bp[:, [L_WRIST - 1, R_WRIST - 1]] = keep
            d["body_pose"] = mat_to_aa(bp).reshape(F, 63)
            d["global_orient"] = mat_to_aa(quat_to_mats(smooth_quat(mats_to_quat(aa_to_mat(d["global_orient"])), sig)))
            d["transl"] = gaussian_filter1d(d["transl"], sig, axis=0, mode="nearest")

    for s, (a, b) in stats.items():
        print(f"[merge] {s}: detected {a}/{F}, kept after outlier rejection {b}/{F}")

    if info["used"]:
        from level import settle

        track = gdir / "track.npz"
        present = np.load(track)["present"] if track.exists() else None
        info.update(settle(out_global, body, fps, present if present is not None and len(present) == F else None))
        if info["lying"]:
            print(f"[merge] lying still on {info['lying']} frames: rested on the floor ({info['rest_deg']:.0f} deg at most)", flush=True)

    save = {"fps": fps, "K": K, "num_frames": F}
    for pre, d in (("global", out_global), ("incam", out_incam)):
        for k, v in d.items():
            save[f"{pre}_{k}"] = v
    np.savez_compressed(gdir / "smplx_result.npz", **save)
    (gdir / "level.json").write_text(json.dumps({"level": args.level, **info}), encoding="utf-8")
    print(f"[merge] saved {gdir / 'smplx_result.npz'}")


if __name__ == "__main__":
    main()
