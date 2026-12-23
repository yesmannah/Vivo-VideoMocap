"""Stage 5: export the merged SMPL-X motion as BVH (+ FBX via Blender).

Skeleton: 22 body joints + 2 x 15 finger joints (jaw/eyes dropped), SMPL-X rest pose (T-pose),
Y-up, centimetres. Root translation from the world-space (gravity-aligned) GVHMR result.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import aa_to_mat, full_pose_aa, make_smplx, motion_file, smplx_forward  # noqa: E402

BLENDER_SERIES = "3.6"  # the Blender all Actorsmith Studio tools use (Rigsmith AutoRig, Lissom, One Click Retarget)


def find_blender():
    """Blender for the FBX: BLENDER_EXE, the portable one "Setup Engine" put in engine\blender, an installed 3.6
    (the one the other Actorsmith Studio tools use), else the newest installed one."""
    import os
    import re
    import shutil

    if os.environ.get("BLENDER_EXE") and Path(os.environ["BLENDER_EXE"]).is_file():
        return Path(os.environ["BLENDER_EXE"])
    root = Path(__file__).resolve().parents[1]
    portable = sorted((root / "engine" / "blender").glob("*/blender.exe")) + sorted((root / "engine" / "blender").glob("blender.exe"))
    if portable:
        return portable[-1]
    found = sorted(
        Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"),
        key=lambda p: [int(x) for x in re.findall(r"\d+", p.parent.name)] or [0],
    )
    same = [p for p in found if p.parent.name.endswith(BLENDER_SERIES)]
    if same or found:
        return (same or found)[-1]
    return Path(shutil.which("blender") or "blender.exe")


BLENDER = find_blender()

SMPLX_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
    "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye", "right_eye",
]
for side in ("left", "right"):
    for finger in ("index", "middle", "pinky", "ring", "thumb"):
        for k in (1, 2, 3):
            SMPLX_NAMES.append(f"{side}_{finger}{k}")
KEEP = list(range(22)) + list(range(25, 55))


def write_bvh(path, names, parents, offsets, root_pos, local_mats, fps):
    """parents indexes into the kept list (-1 for root). local_mats (F,J,3,3)."""
    J = len(names)
    children = {j: [c for c in range(J) if parents[c] == j] for j in range(J)}
    lines = ["HIERARCHY"]

    def emit(j, depth):
        ind = "  " * depth
        kw = "ROOT" if parents[j] < 0 else "JOINT"
        lines.append(f"{ind}{kw} {names[j]}")
        lines.append(f"{ind}{{")
        o = offsets[j]
        lines.append(f"{ind}  OFFSET {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}")
        if parents[j] < 0:
            lines.append(f"{ind}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{ind}  CHANNELS 3 Zrotation Xrotation Yrotation")
        if children[j]:
            for c in children[j]:
                emit(c, depth + 1)
        else:
            lines.append(f"{ind}  End Site")
            lines.append(f"{ind}  {{")
            tip = o * 0.5 if np.linalg.norm(o) > 1e-6 else np.array([0, 5.0, 0])
            lines.append(f"{ind}    OFFSET {tip[0]:.6f} {tip[1]:.6f} {tip[2]:.6f}")
            lines.append(f"{ind}  }}")
        lines.append(f"{ind}}}")

    order = []

    def dfs(j):
        order.append(j)
        for c in children[j]:
            dfs(c)

    emit(0, 0)
    dfs(0)
    F = local_mats.shape[0]
    eul = R.from_matrix(local_mats.reshape(-1, 3, 3)).as_euler("ZXY", degrees=True).reshape(F, J, 3)
    lines += ["MOTION", f"Frames: {F}", f"Frame Time: {1.0 / fps:.8f}"]
    for t in range(F):
        vals = [*root_pos[t]]
        for j in order:
            vals += list(eul[t, j])
        lines.append(" ".join(f"{v:.5f}" for v in vals))
    Path(path).write_text("\n".join(lines) + "\n")


BLENDER_SCRIPT = r'''
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
bvh, fbx, fps = argv[0], argv[1], float(argv[2])
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
scn.render.fps = int(round(fps)); scn.render.fps_base = round(fps) / fps if fps else 1.0
bpy.ops.import_anim.bvh(filepath=bvh, global_scale=0.01, frame_start=1, use_fps_scale=False,
                        update_scene_fps=True, update_scene_duration=True, rotate_mode="NATIVE",
                        axis_forward="-Z", axis_up="Y")
arm = [o for o in scn.objects if o.type == "ARMATURE"][0]
arm.name = "SMPLX_Skeleton"
first, last = arm.animation_data.action.frame_range
scn.frame_start, scn.frame_end = int(round(first)), int(round(last))  # not one frame more
print("FBX_FRAMES", scn.frame_start, scn.frame_end)

class rest_pose_in_fbx:
    # Blender's FBX writer stores the pose of the current frame. Without a mesh that is all a reader has to tell the
    # rest pose from, so it would take the first frame of the motion for the T-pose. The animation is sampled before.
    def __enter__(self):
        from io_scene_fbx import export_fbx_bin as fbx_out
        self.fbx_out, self.original = fbx_out, fbx_out.fbx_objects_elements
        def in_rest_pose(root, scene_data):
            arm.data.pose_position = "REST"
            bpy.context.view_layer.update()
            try:
                return self.original(root, scene_data)
            finally:
                arm.data.pose_position = "POSE"
                bpy.context.view_layer.update()
        fbx_out.fbx_objects_elements = in_rest_pose
    def __exit__(self, *_):
        self.fbx_out.fbx_objects_elements = self.original
        return False

with rest_pose_in_fbx():
    bpy.ops.export_scene.fbx(filepath=fbx, use_selection=False, object_types={"ARMATURE"},
                             add_leaf_bones=False, bake_anim=True, bake_anim_use_all_actions=False,
                             bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0.0,
                             primary_bone_axis="Y", secondary_bone_axis="X", axis_forward="-Z", axis_up="Y",
                             apply_unit_scale=True, global_scale=1.0)
print("FBX_OK", fbx)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gvhmr_dir", required=True)
    ap.add_argument("--name", default=None, help="output base name (default: folder name)")
    ap.add_argument("--no_fbx", action="store_true")
    args = ap.parse_args()

    gdir = Path(args.gvhmr_dir).resolve()
    name = args.name or gdir.name
    res = dict(np.load(motion_file(gdir)))
    fps = float(res["fps"])
    keys = ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "transl", "betas"]
    p = {k: res[f"global_{k}"] for k in keys}
    F = p["global_orient"].shape[0]

    body = make_smplx()
    parents_all = body.parents.numpy()
    betas = p["betas"].mean(0, keepdims=True)
    rest = {"global_orient": np.zeros((1, 3)), "body_pose": np.zeros((1, 63)), "transl": np.zeros((1, 3)), "betas": betas}
    rest_j, _ = smplx_forward(body, rest)
    rest_j = rest_j[0, :55] * 100.0  # cm

    remap = {old: new for new, old in enumerate(KEEP)}
    parents = np.array([-1 if parents_all[o] < 0 else remap[parents_all[o]] for o in KEEP])
    offsets = np.stack([rest_j[o] if parents_all[o] < 0 else rest_j[o] - rest_j[parents_all[o]] for o in KEEP])
    names = [SMPLX_NAMES[o] for o in KEEP]

    local = aa_to_mat(full_pose_aa(p))[:, KEEP]
    scene = gdir / "vivo_scene.npz"
    if scene.exists():
        # the same world as the 3D view: on the ground, starting at the origin facing +Z, and with several people
        # of one take placed relative to each other
        with np.load(scene) as sc:
            root_pos = (sc["rest_joints"][0].astype(np.float64) + sc["world_transl"]) * 100.0
            local[:, 0] = aa_to_mat(sc["local_aa"][:, 0])
    else:
        pf = {**p, "betas": np.repeat(betas, F, 0)}
        joints, _ = smplx_forward(body, pf)
        root_pos = joints[:, 0] * 100.0

    bvh = gdir / f"{name}.bvh"
    write_bvh(bvh, names, parents, offsets, root_pos, local, fps)
    print(f"[export] BVH -> {bvh}")
    # the same animation in the skeleton-motion format shared with Lissom Motion Refine / Actorsmith Studio (metres)
    import motion_format as MF

    motion = gdir / f"{name}.motion.npz"
    clip = MF.from_local(names, parents, offsets / 100.0, root_pos / 100.0, local, fps)
    seen = None if "refined" in res else MF.arm_visibility(gdir, F)  # the cleanup here has made use of it already
    if seen is not None:
        clip["seen"] = seen[:, KEEP]
    MF.save(motion, clip)
    print(f"[export] motion -> {motion}")

    if not args.no_fbx:
        if not BLENDER.exists():
            print(f"[export] Blender not found at {BLENDER}; skipping FBX")
            return
        script = gdir / "_bvh2fbx.py"
        script.write_text(BLENDER_SCRIPT)
        fbx = gdir / f"{name}.fbx"
        r = subprocess.run([str(BLENDER), "-b", "--factory-startup", "--python", str(script), "--", str(bvh), str(fbx), str(fps)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if "FBX_OK" in r.stdout:
            print(f"[export] FBX -> {fbx}")
        else:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit("[export] FBX conversion failed")


if __name__ == "__main__":
    main()
