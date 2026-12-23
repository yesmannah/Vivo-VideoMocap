"""Turns the upper arms and forearms a little so that elbows and wrists lie where the 2D detector saw them in the video.

GVHMR gives a plausible body, but its arms are often a few centimetres beside the ones in the picture. The keypoints it
was given know better: they are measured on every frame. Only the shoulder and elbow rotations change, as little and as
smoothly as the keypoints ask for; how far an arm reaches towards the camera cannot be seen in 2D and stays GVHMR's.
Uncertain keypoints count less (see `MF.arm_visibility`), and a wild one is not followed.
"""
import numpy as np
import torch

from common import aa_to_mat, full_pose_aa, global_rotations, mat_to_aa, project, smplx_forward

ARMS = {"left": dict(collar=13, shoulder=16, elbow=18, wrist=20, kp=(7, 9)),
        "right": dict(collar=14, shoulder=17, elbow=19, wrist=21, kp=(8, 10))}
PIXEL_CM = 1.5     # an error of this size is within what a keypoint can be off
TURN_DEG = 6.0     # a turn of this size costs as much as that error
WAVER_DEG = 0.35   # and so does a change of the turn's speed of this size per frame, at 30 fps


def _rodrigues(v):
    a = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-12)
    k = v / a
    z = torch.zeros_like(k[..., 0])
    K = torch.stack([z, -k[..., 2], k[..., 1], k[..., 2], z, -k[..., 0], -k[..., 1], k[..., 0], z], -1).reshape(*v.shape[:-1], 3, 3)
    s, c = torch.sin(a)[..., None], torch.cos(a)[..., None]
    return torch.eye(3, dtype=v.dtype) + s * K + (1 - c) * K @ K


def fit(incam, joints, K, keypoints, parents, fps, body_cm=170.0, steps=60):
    """incam: SMPL-X params in the camera, joints: their joints (F, >=22, 3), keypoints (F, 17, 3) COCO x, y, confidence.

    Returns {body_pose index: (F, 3) axis-angle} for the four joints, and a report with the wrist and elbow errors."""
    F = len(joints)
    local = aa_to_mat(full_pose_aa(incam))
    Rg = global_rotations(local, parents)
    flat = project(joints[:, :22], K)
    conf = np.clip((keypoints[..., 2] - 0.5) / 0.4, 0.0, 1.0)
    cm = body_cm / max(float(np.median(np.ptp(flat[..., 1], axis=1))), 1.0)
    # detector and body model do not mean quite the same point by "wrist": the constant part of the difference is left
    apart = lambda k, j: (keypoints[:, k, :2] - flat[:, j]) * cm
    usual = lambda k, j: np.median(apart(k, j)[conf[:, k] > 0.5], axis=0) if (conf[:, k] > 0.5).sum() > 10 else np.zeros(2)
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
    new, report = {}, {}
    Kt = T(K)
    for side, arm in ARMS.items():
        cs, el, wr = arm["shoulder"], arm["elbow"], arm["wrist"]
        up = T(np.einsum("fji,fj->fi", Rg[:, cs], joints[:, el] - joints[:, cs]))
        fore = T(np.einsum("fji,fj->fi", Rg[:, el], joints[:, wr] - joints[:, el]))
        Rc, Rs, Re, P0 = T(Rg[:, arm["collar"]]), T(local[:, cs]), T(local[:, el]), T(joints[:, cs])
        aim = T(np.stack([keypoints[:, k, :2] * cm - usual(k, j) for k, j in zip(arm["kp"], (el, wr))], 1))
        w = T(conf[:, list(arm["kp"])])
        turn = torch.zeros((F, 2, 3), dtype=torch.float64, requires_grad=True)

        def pose(t):
            M = _rodrigues(t)
            Rs1 = Rs @ M[:, 0]
            Ru = Rc @ Rs1
            Re1 = Re @ M[:, 1]
            e = P0 + (Ru @ up[..., None])[..., 0]
            h = e + (Ru @ Re1 @ fore[..., None])[..., 0]
            p = torch.stack([e, h], 1) @ Kt.transpose(1, 2)
            return Rs1, Re1, p[..., :2] / p[..., 2:].clamp(min=1e-6) * cm

        def cost():
            off = ((pose(turn)[2] - aim) ** 2).sum(-1) / PIXEL_CM ** 2
            data = (w * 9.0 * (torch.sqrt(1.0 + off / 4.5) - 1.0)).sum()  # beyond ~3 cm a keypoint pulls no harder
            still = (turn / np.radians(TURN_DEG)).square().sum()
            bend = torch.diff(turn, 2, dim=0) if F > 2 else turn[:0]
            return data + still + (bend / np.radians(WAVER_DEG * (30.0 / fps) ** 2)).square().sum()

        opt = torch.optim.LBFGS([turn], max_iter=steps, history_size=12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            c = cost()
            c.backward()
            return c

        opt.step(closure)
        with torch.no_grad():
            Rs1, Re1, seen = pose(turn)
            _, _, before = pose(torch.zeros_like(turn))
        new[cs - 1], new[el - 1] = mat_to_aa(Rs1.numpy()), mat_to_aa(Re1.numpy())
        for i, part in enumerate(("elbow", "wrist")):
            ok = conf[:, arm["kp"][i]] > 0.5
            if ok.any():
                report[f"{side}_{part}_cm"] = [float((q[:, i] - aim[:, i]).norm(dim=-1).numpy()[ok].mean()) for q in (before, seen)]
        report[f"{side}_turn_deg"] = float(np.degrees(turn.detach().norm(dim=-1).max()))
    return new, report


def fit_take(gdir, glob, incam, K, body, fps):
    """`fit` on a take folder: puts the new arms into both parameter sets (they share the body pose). None if the take
    has no usable keypoints."""
    file = gdir / "preprocess" / "vitpose.pt"
    F = len(incam["global_orient"])
    keypoints = np.asarray(torch.load(file, map_location="cpu"), dtype=np.float64) if file.exists() else np.zeros(0)
    if F < 3 or keypoints.shape != (F, 17, 3):
        return None
    joints, _ = smplx_forward(body, incam)
    new, report = fit(incam, joints[:, :55].astype(np.float64), K.astype(np.float64), keypoints, body.parents.numpy(), fps)
    for params in (glob, incam):
        pose = params["body_pose"].reshape(F, 21, 3).copy()
        for i, aa in new.items():
            pose[:, i] = aa
        params["body_pose"] = pose.reshape(F, 63)
    return report

