"""Stage 4: render overlay videos of the merged SMPL-X (body + fingers).

Outputs in <gvhmr_dir>:
  final_overlay.mp4   mesh over the original video
  final_compare.mp4   original | overlay side by side
  final_global.mp4    world-space view with ground plane
  final_hands_kp.mp4  (with --hand_kp) raw WiLoR 2D hand keypoints, for checking detection quality
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GVHMR_DIR, make_smplx, motion_file, smplx_forward  # noqa: E402

os.chdir(GVHMR_DIR)
sys.path.insert(0, str(GVHMR_DIR))
from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay  # noqa: E402
from hmr4d.utils.video_io_utils import get_video_lwh, get_video_reader, get_writer  # noqa: E402
from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points  # noqa: E402

CRF = 20
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def params(res, pre):
    keys = ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "transl", "betas"]
    return {k: res[f"{pre}_{k}"] for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gvhmr_dir", required=True)
    ap.add_argument("--no_global", action="store_true")
    ap.add_argument("--hand_kp", action="store_true", help="also render raw WiLoR hand keypoints")
    args = ap.parse_args()

    gdir = Path(args.gvhmr_dir).resolve()
    res = dict(np.load(motion_file(gdir)))
    from fractions import Fraction

    fps = Fraction(float(res["fps"])).limit_denominator(1001)  # e.g. 30000/1001; PyAV can't take long floats
    video = gdir / "0_input_video.mp4"
    L, W, H = get_video_lwh(video)
    dev = "cuda"
    body = make_smplx(dev)
    faces = body.faces.astype(np.int64)

    # ---------------- in-camera overlay
    _, verts_c = smplx_forward(body, params(res, "incam"), dev)
    K = torch.as_tensor(res["K"][0], dtype=torch.float32)
    renderer = Renderer(W, H, device=dev, faces=faces, K=K, bin_size=0)  # SMPL-X is dense: naive raster avoids bin overflow
    reader = get_video_reader(video)
    w_ov = get_writer(gdir / "final_overlay.mp4", fps=fps, crf=CRF)
    w_cmp = get_writer(gdir / "final_compare.mp4", fps=fps, crf=CRF)
    for i, img in tqdm(enumerate(reader), total=L, desc="Render overlay"):
        if i >= len(verts_c):
            break
        ov = renderer.render_mesh(torch.as_tensor(verts_c[i], device=dev), img, [0.65, 0.74, 0.86])
        w_ov.write_frame(ov)
        w_cmp.write_frame(np.concatenate([img, ov], axis=1))
    w_ov.close(), w_cmp.close(), reader.close()

    # ---------------- raw hand keypoints (debug)
    if args.hand_kp and (gdir / "hands_raw.npz").exists():
        hands = dict(np.load(gdir / "hands_raw.npz"))
        reader = get_video_reader(video)
        w_kp = get_writer(gdir / "final_hands_kp.mp4", fps=fps, crf=CRF)
        colors = {"left": (255, 120, 60), "right": (60, 160, 255)}
        for i, img in tqdm(enumerate(reader), total=L, desc="Render hand kp"):
            img = np.ascontiguousarray(img)
            for s in ("left", "right"):
                if i < len(hands[f"{s}_valid"]) and hands[f"{s}_valid"][i]:
                    kp = hands[f"{s}_kp2d"][i].astype(int)
                    for a, b in HAND_EDGES:
                        cv2.line(img, tuple(kp[a]), tuple(kp[b]), colors[s], 2, cv2.LINE_AA)
                    x0, y0, x1, y1 = hands[f"{s}_box"][i].astype(int)
                    cv2.rectangle(img, (x0, y0), (x1, y1), colors[s], 1)
                    cv2.putText(img, f"{s} {hands[f'{s}_conf'][i]:.2f}", (x0, max(15, y0 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[s], 1, cv2.LINE_AA)
            w_kp.write_frame(img)
        w_kp.close(), reader.close()

    # ---------------- world view
    if not args.no_global:
        joints_g, verts_g = smplx_forward(body, params(res, "global"), dev)
        verts_g = torch.as_tensor(verts_g)
        joints_g = torch.as_tensor(joints_g[:, :22])
        offset = joints_g[0, 0].clone()
        offset[1] = verts_g[:, :, 1].min()
        verts_g, joints_g = verts_g - offset, joints_g - offset
        T = compute_T_ayfz2ay(joints_g[[0]], inverse=True)
        verts_g, joints_g = apply_T_on_points(verts_g, T), apply_T_on_points(joints_g, T)
        gR, gT, lights = get_global_cameras_static(verts_g, beta=2.0, cam_height_degree=20, target_center_height=1.0)
        f = max(W, H) * 1.0
        Kg = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32)
        r2 = Renderer(W, H, device=dev, faces=faces, K=Kg, bin_size=0)
        scale, cx, cz = get_ground_params_from_points(joints_g[:, 0], verts_g)
        r2.set_ground(scale * 1.5, cx, cz)
        color = torch.ones(3).float().to(dev) * 0.8
        w_g = get_writer(gdir / "final_global.mp4", fps=fps, crf=CRF)
        for i in tqdm(range(len(verts_g)), desc="Render global"):
            cams = r2.create_camera(gR[i], gT[i])
            w_g.write_frame(r2.render_with_ground(verts_g[[i]].to(dev), color[None], cams, lights))
        w_g.close()

    print(f"[render] done -> {gdir}")


if __name__ == "__main__":
    main()
