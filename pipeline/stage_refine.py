"""Stage: clean the body motion with Lissom Motion Refine.

Lissom removes single-frame pops, filters jitter (as strongly as the capture is noisy) and locks the feet while they
touch the floor, without changing bone lengths. It runs here in-process on its numpy pipeline, on the shared motion
format (see motion_format.py): no Blender and no FBX round trip.

The fingers keep what the merge step made of them (WiLoR, already filtered); a hand the camera never saw is left
to Lissom, which gives it a relaxed, slightly moving pose.

Input:  <gvhmr_dir>/smplx_result.npz        (merge step)
Output: <gvhmr_dir>/smplx_refined.npz       (same keys; the later steps use it when it is there)
        <gvhmr_dir>/refine_report.json      (foot sliding and jitter before and after, foot contacts)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_lissom, load_lissom, make_smplx  # noqa: E402
import motion_format as MF  # noqa: E402

KEYS = ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "transl", "betas"]


def keep_fingers(new, old, sides):
    """Put the given hands' finger rotations (local, relative to the wrist) back to the old ones."""
    for side in sides:
        new[f"{side}_hand_pose"] = old[f"{side}_hand_pose"].copy()
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gvhmr_dir", required=True)
    ap.add_argument("--lissom_dir", default=None, help="Lissom Motion Refine folder (default: found next to this engine)")
    ap.add_argument("--smooth_s", type=float, default=None, help="Lissom smoothing window in seconds (default: Lissom's)")
    ap.add_argument("--no_footlock", action="store_true", help="do not pin the feet")
    ap.add_argument("--no_adapt", action="store_true", help="full strength, not scaled to how noisy the motion is")
    ap.add_argument("--save_motion", action="store_true", help="also write the input and output in the shared format")
    ap.add_argument("--settings", default="", help="(from run_all) the settings, kept in the report to tell when to redo")
    args = ap.parse_args()

    gdir = Path(args.gvhmr_dir).resolve()
    out_file, report_file = gdir / "smplx_refined.npz", gdir / "refine_report.json"
    lissom = find_lissom(args.lissom_dir)
    if lissom is None:
        raise SystemExit("[refine] Lissom Motion Refine not found: set its folder in the program (Engine > Lissom Folder) "
                         "or VIVO_LISSOM_DIR, or turn the cleanup off")
    print(f"[refine] Lissom Motion Refine: {lissom}", flush=True)
    pipeline = load_lissom(lissom)

    res = dict(np.load(gdir / "smplx_result.npz"))
    pw = {k: res[f"global_{k}"] for k in KEYS}
    pc = {k: res[f"incam_{k}"] for k in KEYS}
    fps = float(res["fps"])
    F = pw["global_orient"].shape[0]

    body = make_smplx()
    parents = body.parents.numpy()[: MF.NUM_JOINTS].astype(int)
    J = MF.rest_joints(body, pw["betas"].mean(0))
    motion = MF.smplx_to_motion(pw, J, parents, fps)
    seen = MF.arm_visibility(gdir, F)
    if seen is not None:
        motion["seen"] = seen

    cfg = {"adapt": not args.no_adapt, "footlock": not args.no_footlock}
    if args.smooth_s is not None:
        cfg["smooth_s"] = args.smooth_s
    out = pipeline.run(motion, cfg, log=lambda text: print(f"[refine] {text}", flush=True))

    new = MF.motion_to_smplx(out["pose"], J, parents)
    relaxed = {"L": "left", "R": "right"}
    lissom_hands = [relaxed[s] for s in out["report"].get("hands_relaxed", []) if s in relaxed]
    new = keep_fingers(new, pw, [s for s in ("left", "right") if s not in lissom_hands])
    new["betas"] = pw["betas"]

    # the same change in camera space, for the overlay on the video
    cam = MF.follow_in_camera(pw, new, pc, J[0])
    new_cam = {**pc, "global_orient": cam["global_orient"], "transl": cam["transl"],
               "body_pose": new["body_pose"], "left_hand_pose": new["left_hand_pose"],
               "right_hand_pose": new["right_hand_pose"]}

    # check the round trip: the joints of the new params must be where Lissom put them
    back = MF.smplx_to_motion(new, J, parents, fps)["pose"][..., :3, 3]
    body_err = np.abs(back[:, :22] - out["pose"][:, :22, :3, 3]).max() * 1000
    print(f"[refine] round trip to SMPL-X: largest body joint difference {body_err:.3f} mm", flush=True)
    if body_err > 1.0:
        raise SystemExit(f"[refine] the cleaned motion did not convert back to SMPL-X ({body_err:.1f} mm off); not saved")

    save = dict(res)
    for k in KEYS:
        save[f"global_{k}"] = np.asarray(new[k], dtype=np.float64)
        save[f"incam_{k}"] = np.asarray(new_cam[k], dtype=np.float64)
    save["refined"] = np.array(1)
    tmp = out_file.with_suffix(".part.npz")
    np.savez_compressed(tmp, **save)
    tmp.replace(out_file)

    rep = out["report"]
    summary = {k: rep.get(k) for k in ("frames", "fps", "noise_mm", "strength", "bone_stretch_mm", "knee_change_deg",
                                       "moved_mean_pct", "jumps_smoothed", "jumps_left", "pops_repaired", "unseen_filled", "before", "after")}
    summary["hands_relaxed_by_lissom"] = lissom_hands
    summary["lissom_dir"] = str(lissom)
    summary["settings"] = args.settings
    summary["contact"] = {s: np.asarray(c, bool).astype(int).tolist() for s, c in out.get("contact", {}).items()}
    report_file.write_text(json.dumps(summary, indent=1, default=float))
    b, a = rep.get("before", {}), rep.get("after", {})
    if "foot_slide_mean" in b and "foot_slide_mean" in a:
        print(f"[refine] foot sliding while standing: {b['foot_slide_mean'] * 100:.1f} -> {a['foot_slide_mean'] * 100:.1f} cm/s "
              f"(worst {b['foot_slide_max'] * 100:.1f} -> {a['foot_slide_max'] * 100:.1f})", flush=True)
    if "jitter" in b and "jitter" in a:
        print(f"[refine] jitter (mean joint acceleration): {b['jitter']:.2f} -> {a['jitter']:.2f} m/s^2", flush=True)
    if args.save_motion:
        MF.save(gdir / "motion_in.npz", motion)
        MF.save(gdir / "motion_refined.npz", {**motion, "pose": out["pose"]})
    print(f"[refine] saved {out_file} ({F} frames)", flush=True)


if __name__ == "__main__":
    main()
