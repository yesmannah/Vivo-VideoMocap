"""Stage 2: per-frame hand reconstruction with WiLoR, guided by GVHMR's body.

For every frame we project GVHMR's wrists/elbows into the image, assign detected hand boxes
to the left/right arm by proximity (more robust than trusting the detector's L/R label),
then run WiLoR with the decided side. Results are stored in the TRUE side's convention
(left hands un-mirrored) in camera coordinates.

Output: <out_dir>/hands_raw.npz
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
from common import (  # noqa: E402
    L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST, WILOR_DIR,
    load_gvhmr, make_smplx, mirror_mat, project, smplx_forward,
)


def predicted_hand_centers(joints2d):
    """Estimate where each hand's box centre should be: a bit beyond the wrist along the forearm."""
    out = {}
    for side, (e, w) in {"left": (L_ELBOW, L_WRIST), "right": (R_ELBOW, R_WRIST)}.items():
        wrist, elbow = joints2d[:, w], joints2d[:, e]
        out[side] = wrist + 0.35 * (wrist - elbow)
    return out


def assign(boxes, confs, centers, scale, max_cost):
    """Pick at most one box per side. Returns {side: box_index}."""
    if len(boxes) == 0:
        return {}
    bc = (boxes[:, :2] + boxes[:, 2:4]) / 2
    cost = {s: np.linalg.norm(bc - centers[s], axis=1) / scale for s in ("left", "right")}
    best, best_score = {}, np.inf
    n = len(boxes)
    # brute force over (left, right) choices including "none"
    for li in [-1] + list(range(n)):
        for ri in [-1] + list(range(n)):
            if li >= 0 and li == ri:
                continue
            score, ok = 0.0, True
            for s, i in (("left", li), ("right", ri)):
                if i < 0:
                    score += max_cost  # penalty for leaving a side empty
                elif cost[s][i] > max_cost:
                    ok = False
                else:
                    score += cost[s][i] - 0.1 * confs[i]
            if ok and score < best_score:
                best_score, best = score, {s: i for s, i in (("left", li), ("right", ri)) if i >= 0}
    return best


def load_wilor_model(checkpoint_path, cfg_path):
    """wilor.models.load_wilor, but without its preview renderers: they open an OpenGL window (pyrender), which is not
    needed here and fails on Windows. Same settings as WiLoR's demo otherwise."""
    from wilor.configs import get_config
    from wilor.models.wilor import WiLoR

    cfg = get_config(cfg_path, update_cachedir=True)
    cfg.defrost()
    if "vit" in cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    if "DATA_DIR" in cfg.MANO:
        cfg.MANO.DATA_DIR = "./mano_data/"
        cfg.MANO.MODEL_PATH = "./mano_data/"
        cfg.MANO.MEAN_PARAMS = "./mano_data/mano_mean_params.npz"
    cfg.freeze()
    model = WiLoR.load_from_checkpoint(checkpoint_path, strict=False, cfg=cfg, init_renderer=False)
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gvhmr_dir", required=True, help="GVHMR output dir (has hmr4d_results.pt, 0_input_video.mp4)")
    ap.add_argument("--video", default=None, help="defaults to <gvhmr_dir>/0_input_video.mp4")
    ap.add_argument("--det_conf", type=float, default=0.25)
    ap.add_argument("--max_cost", type=float, default=0.9, help="max box distance / shoulder width")
    ap.add_argument("--rescale", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    gdir = Path(args.gvhmr_dir).resolve()
    video = Path(args.video).resolve() if args.video else gdir / "0_input_video.mp4"
    dev = "cuda"

    # --- body joints in image space from GVHMR (camera frame)
    _, incam, K = load_gvhmr(gdir)
    body = make_smplx(dev)
    joints_c, _ = smplx_forward(body, incam, dev)
    j2d = project(joints_c, K)
    centers = predicted_hand_centers(j2d)
    shoulder_w = np.linalg.norm(j2d[:, L_SHOULDER] - j2d[:, R_SHOULDER], axis=1)
    scale = np.maximum(shoulder_w, 1e-3 * np.linalg.norm(K[:, :2, 2], axis=1) + 20)
    F = joints_c.shape[0]

    # --- WiLoR (its config uses relative paths)
    os.chdir(WILOR_DIR)
    sys.path.insert(0, str(WILOR_DIR))
    from ultralytics import YOLO
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full

    model, cfg = load_wilor_model("./pretrained_models/wilor_final.ckpt", "./pretrained_models/model_config.yaml")
    model = model.to(dev).eval()
    detector = YOLO("./pretrained_models/detector.pt")

    res = {s: dict(
        valid=np.zeros(F, bool), conf=np.zeros(F), box=np.zeros((F, 4)),
        global_orient=np.zeros((F, 3, 3)), hand_pose=np.zeros((F, 15, 3, 3)), betas=np.zeros((F, 10)),
        cam_t=np.zeros((F, 3)), kp2d=np.zeros((F, 21, 2)), focal=np.zeros(F),
    ) for s in ("left", "right")}

    cap = cv2.VideoCapture(str(video))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_video != F:
        print(f"[warn] video frames {n_video} != GVHMR frames {F}; using min")
    F_use = min(F, n_video) if n_video > 0 else F

    pending = []  # (frame_idx, side, img, box, conf)

    def flush():
        if not pending:
            return
        # group by frame image is costly; run dataset per item (crop only) and batch the network
        items, meta = [], []
        for fi, side, img, box, conf in pending:
            ds = ViTDetDataset(cfg, img, box[None], np.array([1.0 if side == "right" else 0.0]),
                               rescale_factor=args.rescale)
            items.append(ds[0])
            meta.append((fi, side, box, conf))
        for s in range(0, len(items), args.batch):
            chunk = items[s:s + args.batch]
            batch = {k: torch.stack([torch.as_tensor(it[k]) for it in chunk]) for k in chunk[0]}
            batch = recursive_to(batch, dev)
            with torch.no_grad():
                out = model(batch)
            mult = 2 * batch["right"] - 1
            pred_cam = out["pred_cam"].clone()
            pred_cam[:, 1] = mult * pred_cam[:, 1]
            img_size = batch["img_size"].float()
            focal = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * img_size.max(dim=1).values
            cam_t = cam_crop_to_full(pred_cam, batch["box_center"].float(), batch["box_size"].float(),
                                     img_size, focal).cpu().numpy()
            go = out["pred_mano_params"]["global_orient"].reshape(-1, 3, 3).cpu().numpy()
            hp = out["pred_mano_params"]["hand_pose"].reshape(-1, 15, 3, 3).cpu().numpy()
            be = out["pred_mano_params"]["betas"].reshape(-1, 10).cpu().numpy()
            kp3d = out["pred_keypoints_3d"].cpu().numpy()
            for b in range(len(chunk)):
                fi, side, box, conf = meta[s + b]
                g, h, k3 = go[b], hp[b], kp3d[b].copy()
                if side == "left":  # un-mirror into the true left-hand convention
                    g, h = mirror_mat(g), mirror_mat(h)
                    k3[:, 0] *= -1
                p = k3 + cam_t[b]
                f_ = float(focal[b])
                c = img_size[b].cpu().numpy() / 2
                kp = p[:, :2] / p[:, 2:3] * f_ + c
                r = res[side]
                r["valid"][fi], r["conf"][fi], r["box"][fi] = True, conf, box[:4]
                r["global_orient"][fi], r["hand_pose"][fi], r["betas"][fi] = g, h, be[b]
                r["cam_t"][fi], r["kp2d"][fi], r["focal"][fi] = cam_t[b], kp, f_
        pending.clear()

    for fi in tqdm(range(F_use), desc="WiLoR"):
        ok, img = cap.read()
        if not ok:
            break
        det = detector(img, conf=args.det_conf, verbose=False)[0]
        if len(det.boxes) == 0:
            continue
        boxes = det.boxes.xyxy.cpu().numpy()
        confs = det.boxes.conf.cpu().numpy()
        pick = assign(boxes, confs, {s: centers[s][fi] for s in centers}, scale[fi], args.max_cost)
        for side, i in pick.items():
            pending.append((fi, side, img, boxes[i], float(confs[i])))
        if len(pending) >= args.batch * 4:
            flush()
    flush()
    cap.release()

    out = {"num_frames": F}
    for s in ("left", "right"):
        for k, v in res[s].items():
            out[f"{s}_{k}"] = v
        print(f"[WiLoR] {s} hand detected in {res[s]['valid'].sum()}/{F} frames")
    np.savez_compressed(gdir / "hands_raw.npz", **out)
    print(f"[WiLoR] saved {gdir / 'hands_raw.npz'}")


if __name__ == "__main__":
    main()
