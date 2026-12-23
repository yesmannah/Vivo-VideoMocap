"""The skeleton-motion format shared with Lissom Motion Refine (and the rest of Actorsmith Studio).

One clip of one skeleton, as an .npz or a dict:
    names    [J]            joint names, every parent before its children
    parents  [J]            parent index, -1 for the root
    rest     [J, 4, 4]      rest matrices in armature space
    pose     [F, J, 4, 4]   posed matrices in armature space
    obj      [F, 4, 4]      armature space -> world space, world is Z-up (Blender), metres
    fps      float
    seen     [F, J]         optional: how well the camera saw what sets a joint's rotation, 0..1, NaN = not known

Vivo's SMPL-X motion lives in GVHMR's world: Y-up, metres, the body's rest pose has no joint rotations. So the
armature space here is that Y-up space as it is, the rest matrices are pure translations (the shaped rest joints)
and `obj` is the fixed turn from Y-up to Z-up.
"""
from pathlib import Path

import numpy as np

from common import aa_to_mat, full_pose_aa, global_rotations, mat_to_aa

NUM_JOINTS = 55  # SMPL-X: 22 body, jaw, 2 eyes, 2 x 15 fingers
HAND_JOINTS = {"left": range(25, 40), "right": range(40, 55)}
SMPLX_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
    "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw", "left_eye", "right_eye",
    "left_index1", "left_index2", "left_index3", "left_middle1", "left_middle2", "left_middle3", "left_pinky1",
    "left_pinky2", "left_pinky3", "left_ring1", "left_ring2", "left_ring3", "left_thumb1", "left_thumb2", "left_thumb3",
    "right_index1", "right_index2", "right_index3", "right_middle1", "right_middle2", "right_middle3", "right_pinky1",
    "right_pinky2", "right_pinky3", "right_ring1", "right_ring2", "right_ring3", "right_thumb1", "right_thumb2",
    "right_thumb3",
]
# Y-up (GVHMR, glTF, BVH from Vivo) -> Z-up (Blender, Lissom): x stays, y becomes z, z becomes -y
Y_UP_TO_Z_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def rest_joints(body, betas):
    """Shaped rest joint positions (55, 3) of the SMPL-X model for one set of betas (10,)."""
    import torch

    with torch.no_grad():
        b = torch.as_tensor(np.asarray(betas, dtype=np.float32)[None])
        v = body.v_template[None] + torch.einsum("bl,mkl->bmk", b, body.shapedirs[:, :, : b.shape[1]])
        return torch.einsum("jv,bvk->bjk", body.J_regressor, v)[0, :NUM_JOINTS].numpy().astype(np.float64)


def arm_visibility(gdir, frames):
    """`seen` for the arms, from the confidence of the 2D keypoints GVHMR was given: the upper arm is as certain as the
    elbow, the forearm as certain as the wrist. A wrist the detector is not sure of counts less still when the hand
    detector, which looks on its own, found no hand there. None when the take has no keypoints of this length."""
    import torch

    file = Path(gdir) / "preprocess" / "vitpose.pt"
    if not file.exists():
        return None
    conf = np.asarray(torch.load(file, map_location="cpu"), dtype=np.float64)
    if conf.shape != (frames, 17, 3):
        return None
    conf = np.clip(conf[..., 2], 0.0, 1.0)
    hands = Path(gdir) / "hands_raw.npz"
    if hands.exists():
        with np.load(hands) as h:
            for side, wrist in (("left", 9), ("right", 10)):
                if f"{side}_valid" in h and h[f"{side}_valid"].shape == (frames,):
                    missed = ~(h[f"{side}_valid"] & (h[f"{side}_conf"] >= 0.3)) & (conf[:, wrist] < 0.9)
                    conf[missed, wrist] *= 0.8
    seen = np.full((frames, NUM_JOINTS), np.nan)
    for joint, keypoint in (("left_shoulder", 7), ("right_shoulder", 8), ("left_elbow", 9), ("right_elbow", 10)):
        seen[:, SMPLX_NAMES.index(joint)] = conf[:, keypoint]
    return seen


def smplx_to_motion(params, J, parents, fps):
    """SMPL-X params in the Y-up world (global_orient, body_pose, hand poses, transl) -> the shared format."""
    F = params["global_orient"].shape[0]
    local = aa_to_mat(full_pose_aa(params))  # (F, 55, 3, 3)
    Rg = global_rotations(local, parents)
    P = np.empty((F, NUM_JOINTS, 3))
    P[:, 0] = J[0] + params["transl"]  # SMPL-X turns the body about the pelvis joint
    for j in range(1, NUM_JOINTS):
        p = parents[j]
        P[:, j] = P[:, p] + Rg[:, p] @ (J[j] - J[p])
    pose = np.zeros((F, NUM_JOINTS, 4, 4))
    pose[..., :3, :3], pose[..., :3, 3], pose[..., 3, 3] = Rg, P, 1.0
    rest = np.tile(np.eye(4), (NUM_JOINTS, 1, 1))
    rest[:, :3, 3] = J
    return dict(names=np.array(SMPLX_NAMES), parents=np.asarray(parents, dtype=np.int64), rest=rest, pose=pose,
                obj=np.tile(Y_UP_TO_Z_UP, (F, 1, 1)), fps=float(fps))


def motion_to_smplx(pose, J, parents):
    """Posed matrices of the shared format (armature = Y-up world) -> SMPL-X params, as smplx_to_motion read them."""
    R = pose[..., :3, :3]
    U, _, Vt = np.linalg.svd(R)  # drop any scale or shear a filter left behind
    R = U @ Vt
    local = np.empty_like(R)
    for j, p in enumerate(parents):
        local[:, j] = R[:, j] if p < 0 else np.swapaxes(R[:, p], -1, -2) @ R[:, j]
    aa = mat_to_aa(local)
    F = pose.shape[0]
    return dict(global_orient=aa[:, 0], body_pose=aa[:, 1:22].reshape(F, 63),
                left_hand_pose=aa[:, 25:40].reshape(F, 45), right_hand_pose=aa[:, 40:55].reshape(F, 45),
                transl=pose[:, 0, :3, 3] - J[0])


def follow_in_camera(glob_old, glob_new, cam_old, J0):
    """Move the camera-space root the way the world-space root moved, frame by frame.

    GVHMR gives the same body twice: in the world and as the camera sees it, related per frame by a rigid camera
    transform. That transform is taken from the old pair and applied to the new world root, so the overlay on the
    video shows the cleaned motion too."""
    Rw, Rc, Rn = (aa_to_mat(d["global_orient"]) for d in (glob_old, cam_old, glob_new))
    Rcam = Rc @ np.swapaxes(Rw, -1, -2)
    pw, pc, pn = (J0 + d["transl"] for d in (glob_old, cam_old, glob_new))
    t = pc - np.einsum("fij,fj->fi", Rcam, pw)
    return dict(global_orient=mat_to_aa(Rcam @ Rn), transl=np.einsum("fij,fj->fi", Rcam, pn) + t - J0)


def from_local(names, parents, offsets, root_pos, local, fps):
    """A skeleton given as offsets from each parent (rest pose without rotations), root positions and local rotations,
    all in the Y-up world in metres (as Vivo's BVH, in metres) -> the shared format."""
    J, F = len(names), local.shape[0]
    rest_pos = np.zeros((J, 3))
    Rg = np.empty_like(local)
    P = np.empty((F, J, 3))
    for j, p in enumerate(parents):
        if p < 0:
            rest_pos[j], Rg[:, j], P[:, j] = offsets[j], local[:, j], root_pos
        else:
            rest_pos[j] = rest_pos[p] + offsets[j]
            Rg[:, j] = Rg[:, p] @ local[:, j]
            P[:, j] = P[:, p] + Rg[:, p] @ offsets[j]
    pose = np.zeros((F, J, 4, 4))
    pose[..., :3, :3], pose[..., :3, 3], pose[..., 3, 3] = Rg, P, 1.0
    rest_pos[:, 1] -= rest_pos[:, 1].min()  # the rest pose stands on the floor (y = 0), as tools expect of a reference pose
    rest = np.tile(np.eye(4), (J, 1, 1))
    rest[:, :3, 3] = rest_pos
    return dict(names=np.array(names), parents=np.asarray(parents, dtype=np.int64), rest=rest, pose=pose,
                obj=np.tile(Y_UP_TO_Z_UP, (F, 1, 1)), fps=float(fps))


def save(path, motion):
    np.savez_compressed(path, **motion)
