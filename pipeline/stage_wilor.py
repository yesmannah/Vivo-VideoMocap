"""Stage 2: per-frame hand reconstruction with WiLoR, guided by GVHMR's body.

For every frame we project GVHMR's wrists/elbows of every person in view into the image and assign the detected
hand boxes to the arms by proximity, for all people at once so that no box goes to two people (more robust than
trusting the detector's L/R label), then run WiLoR with the decided side. Results are stored in the TRUE side's convention
(left hands un-mirrored) in camera coordinates.

Output: <gvhmr_dir>/hands_raw.npz for each person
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
    half_precision, load_gvhmr, make_smplx, mirror_mat, project, smplx_forward,
)


def predicted_hand_centers(joints2d):
    """Estimate where each hand's box centre should be: a bit beyond the wrist along the forearm."""
    out = {}
    for side, (e, w) in {"left": (L_ELBOW, L_WRIST), "right": (R_ELBOW, R_WRIST)}.items():
        wrist, elbow = joints2d[:, w], joints2d[:, e]
        out[side] = wrist + 0.35 * (wrist - elbow)
    return out


def assign(boxes, confs, slots, max_cost):
    """Give each hand box to at most one arm, over all people at once.

    slots: [(key, centre (2,), scale)] for every arm of every person in view on this frame. A box closer to another
    person's arm cannot be taken by this one: the choice is made for all arms together (least total cost, an arm left
    empty costs max_cost). Returns {key: box index}."""
    if len(boxes) == 0 or not slots:
        return {}
    from scipy.optimize import linear_sum_assignment

    big = 1e6
    bc = (boxes[:, :2] + boxes[:, 2:4]) / 2
    n, m = len(boxes), len(slots)
    C = np.full((m, n + m), big)
    for r, (_, centre, scale) in enumerate(slots):
        d = np.linalg.norm(bc - centre, axis=1) / scale
        C[r, :n] = np.where(d <= max_cost, d - 0.1 * confs, big)
        C[r, n + r] = max_cost  # leave this arm empty
    rows, cols = linear_sum_assignment(C)
    return {slots[r][0]: int(c) for r, c in zip(rows, cols) if c < n and C[r, c] < big}


def hand_crop(dataset, cfg, img, box, side, rescale):
    """The network's input for one hand. WiLoR's own code blurs and copies the whole frame for every hand; only the
    part around the hand matters, so it gets just that part. The numbers it stores are those of the whole frame."""
    h, w = img.shape[:2]
    reach = rescale * max(box[2] - box[0], box[3] - box[1]) * 1.4  # wider than the crop with its blur
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0, y0 = max(int(cx - reach), 0), max(int(cy - reach), 0)
    x1, y1 = min(int(cx + reach) + 2, w), min(int(cy + reach) + 2, h)
    part = np.ascontiguousarray(img[y0:y1, x0:x1])
    shift = np.array([x0, y0, x0, y0], dtype=box.dtype)
    item = dataset(cfg, part, (box - shift)[None], np.array([1.0 if side == "right" else 0.0]), rescale_factor=rescale)[0]
    item["box_center"] = item["box_center"] + shift[:2].astype(item["box_center"].dtype)
    item["img_size"] = 1.0 * np.array([w, h])
    return item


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
    ap.add_argument("--gvhmr_dir", required=True, nargs="+",
                    help="GVHMR output dir of each person of the take (has hmr4d_results.pt); all are done together")
    ap.add_argument("--video", default=None, help="defaults to <first gvhmr_dir>/0_input_video.mp4")
    ap.add_argument("--det_conf", type=float, default=0.25)
    ap.add_argument("--max_cost", type=float, default=0.9, help="max box distance / shoulder width")
    ap.add_argument("--rescale", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    gdirs = [Path(d).resolve() for d in args.gvhmr_dir]
    video = Path(args.video).resolve() if args.video else gdirs[0] / "0_input_video.mp4"
    dev = "cuda"

    # --- every person's arms in image space from GVHMR (camera frame), and the frames each person is in view
    body = make_smplx(dev)
    people = []
    for gdir in gdirs:
        _, incam, K = load_gvhmr(gdir)
        joints_c, _ = smplx_forward(body, incam, dev)
        j2d = project(joints_c, K)
        Fp = joints_c.shape[0]
        track = gdir / "track.npz"
        present = np.load(track)["present"][:Fp] if track.exists() else np.ones(Fp, bool)
        present = np.concatenate([present, np.zeros(Fp - len(present), bool)]) if len(present) < Fp else present
        shoulder_w = np.linalg.norm(j2d[:, L_SHOULDER] - j2d[:, R_SHOULDER], axis=1)
        people.append(dict(dir=gdir, F=Fp, centers=predicted_hand_centers(j2d), present=present,
                           scale=np.maximum(shoulder_w, 1e-3 * np.linalg.norm(K[:, :2, 2], axis=1) + 20)))
    del body
    F = max(p["F"] for p in people)

    # --- WiLoR (its config uses relative paths)
    os.chdir(WILOR_DIR)
    sys.path.insert(0, str(WILOR_DIR))
    from ultralytics import YOLO
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full

    model, cfg = load_wilor_model("./pretrained_models/wilor_final.ckpt", "./pretrained_models/model_config.yaml")
    model = model.to(dev).eval()
    for block in model.backbone.blocks:  # the heavy part; the pose itself is worked out in full precision
        half_precision(block)
    detector = YOLO("./pretrained_models/detector.pt")

    def empty(Fp):
        return {s: dict(
            valid=np.zeros(Fp, bool), conf=np.zeros(Fp), box=np.zeros((Fp, 4)),
            global_orient=np.zeros((Fp, 3, 3)), hand_pose=np.zeros((Fp, 15, 3, 3)), betas=np.zeros((Fp, 10)),
            cam_t=np.zeros((Fp, 3)), kp2d=np.zeros((Fp, 21, 2)), focal=np.zeros(Fp),
        ) for s in ("left", "right")}

    results = [empty(p["F"]) for p in people]

    cap = cv2.VideoCapture(str(video))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_video != F:
        print(f"[warn] video frames {n_video} != GVHMR frames {F}; using min")
    F_use = min(F, n_video) if n_video > 0 else F

    # Only the network input (a small crop) is kept until the batch runs, never the frame itself: with 4K video a
    # frame is 25 MB and a batch spans many frames.
    pending = []  # (person, frame_idx, side, crop item, box, conf)

    def flush():
        for s in range(0, len(pending), args.batch):
            chunk = pending[s:s + args.batch]
            batch = {k: torch.stack([torch.as_tensor(it[3][k]) for it in chunk]) for k in chunk[0][3]}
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
                pi, fi, side, _, box, conf = chunk[b]
                g, h, k3 = go[b], hp[b], kp3d[b].copy()
                if side == "left":  # un-mirror into the true left-hand convention
                    g, h = mirror_mat(g), mirror_mat(h)
                    k3[:, 0] *= -1
                p = k3 + cam_t[b]
                f_ = float(focal[b])
                c = img_size[b].cpu().numpy() / 2
                kp = p[:, :2] / p[:, 2:3] * f_ + c
                r = results[pi][side]
                r["valid"][fi], r["conf"][fi], r["box"][fi] = True, conf, box[:4]
                r["global_orient"][fi], r["hand_pose"][fi], r["betas"][fi] = g, h, be[b]
                r["cam_t"][fi], r["kp2d"][fi], r["focal"][fi] = cam_t[b], kp, f_
        pending.clear()

    for fi in tqdm(range(F_use), desc="WiLoR"):
        ok, img = cap.read()
        if not ok:
            break
        slots = [((pi, side), p["centers"][side][fi], p["scale"][fi])
                 for pi, p in enumerate(people) if fi < p["F"] and p["present"][fi] for side in ("left", "right")]
        if not slots:
            continue
        det = detector(img, conf=args.det_conf, verbose=False)[0]
        if len(det.boxes) == 0:
            continue
        boxes = det.boxes.xyxy.cpu().numpy()
        confs = det.boxes.conf.cpu().numpy()
        for (pi, side), i in assign(boxes, confs, slots, args.max_cost).items():
            item = hand_crop(ViTDetDataset, cfg, img, boxes[i], side, args.rescale)
            pending.append((pi, fi, side, item, boxes[i], float(confs[i])))
        if len(pending) >= args.batch * 4:
            flush()
    flush()
    cap.release()

    for p, res in zip(people, results):
        out = {"num_frames": p["F"]}
        for s in ("left", "right"):
            for k, v in res[s].items():
                out[f"{s}_{k}"] = v
            print(f"[WiLoR] {p['dir'].name}: {s} hand detected in {res[s]['valid'].sum()}/{p['F']} frames")
        np.savez_compressed(p["dir"] / "hands_raw.npz", **out)
        print(f"[WiLoR] saved {p['dir'] / 'hands_raw.npz'}")


if __name__ == "__main__":
    main()
