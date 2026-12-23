"""Stage 1: body motion with GVHMR, for one or more people.

GVHMR's own demo follows only the biggest person. Here the people tracker runs once, its tracks are stitched
into people (a person whose track id changes is still one person), the people are ranked by how big and how long
they are in view, and GVHMR runs once per person:

  outputs/<take>/                 person 1 (the same layout as a single-person take)
  outputs/<take>/person2/ ...     person 2, 3, ...
  outputs/<take>/people.json      which folders belong to the take

Each person folder gets hmr4d_results.pt, preprocess/ (box, 2D pose, features) and track.npz (the frames in which
the person is actually in view). The input video is copied once to outputs/<take>/0_input_video.mp4.
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GVHMR_DIR, copy_is_current, half_precision, make_working_copy  # noqa: E402

PEOPLE_FILE = "people.json"


# ---------------------------------------------------------------- tracks -> people
def tracks_from_history(history):
    """{track id: (frame ids, boxes xyxy)} from the per-frame tracker output."""
    frames, boxes = {}, {}
    for fi, dets in enumerate(history):
        for d in dets:
            frames.setdefault(d["id"], []).append(fi)
            boxes.setdefault(d["id"], []).append(np.asarray(d["bbx_xyxy"], np.float64))
    return {k: (np.array(frames[k]), np.stack(boxes[k])) for k in frames}


def _iou(a, b):
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2, y2 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-6)


def stitch_people(tracks, num_frames, fps, width, height):
    """Join track pieces that are the same person (one ends, the next starts nearby). Returns people, biggest first,
    each {frames: (n,), boxes: (n, 4), score}."""
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (width * height)
    order = sorted(tracks, key=lambda k: -area(tracks[k][1]).sum())
    people = []
    max_gap = int(2.0 * fps)
    for k in order:
        f, b = tracks[k]
        joined = False
        for p in people:
            shared, ia, ib = np.intersect1d(p["frames"], f, return_indices=True)
            if len(shared) > 3:
                # the same person seen twice (duplicate box)? then drop this piece
                if np.mean(_iou(p["boxes"][ia], b[ib]) > 0.6) > 0.5:
                    joined = True
                    break
                continue
            # one piece right after the other, in about the same place and size
            if f[0] > p["frames"][-1]:
                gap, pa, pb = f[0] - p["frames"][-1], p["boxes"][-1], b[0]
            elif f[-1] < p["frames"][0]:
                gap, pa, pb = p["frames"][0] - f[-1], p["boxes"][0], b[-1]
            else:
                continue  # interleaved in time: a different person
            ha, hb = pa[3] - pa[1], pb[3] - pb[1]
            dist = np.linalg.norm((pa[:2] + pa[2:]) / 2 - (pb[:2] + pb[2:]) / 2)
            if gap <= max_gap and dist < 0.8 * max(ha, hb) and 0.5 < ha / max(hb, 1e-6) < 2.0:
                all_f = np.concatenate([p["frames"], f])
                all_b = np.concatenate([p["boxes"], b])
                s = np.argsort(all_f)
                p["frames"], p["boxes"] = all_f[s], all_b[s]
                joined = True
                break
        if not joined:
            people.append({"frames": f.copy(), "boxes": b.copy()})
    for p in people:
        p["score"] = float(area(p["boxes"]).sum())
    min_frames = min(int(1.0 * fps), max(num_frames // 2, 1))
    people = [p for p in people if len(p["frames"]) >= min_frames]
    return sorted(people, key=lambda p: -p["score"])


def person_boxes(person, num_frames, fill_gap):
    """Box for every frame (gaps interpolated, before/after held), smoothed like GVHMR does; and the in-view mask."""
    f, b = person["frames"], person["boxes"]
    all_f = np.arange(num_frames)
    full = np.stack([np.interp(all_f, f, b[:, i]) for i in range(4)], axis=1)
    k = np.ones(5) / 5
    for _ in range(2):  # moving average, window 5, twice (GVHMR's tracker does the same)
        pad = np.pad(full, ((2, 2), (0, 0)), mode="edge")
        full = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(4)], axis=1)
    present = np.zeros(num_frames, bool)
    present[f] = True
    # short dropouts of the detector do not count as "out of view"
    idx = np.flatnonzero(present)
    for a, c in zip(idx[:-1], idx[1:]):
        if 1 < c - a <= fill_gap:
            present[a:c] = True
    return full, present


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--take_name", default=None, help="folder name of the take (default: the video's name)")
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--people", type=int, default=1, help="how many people to capture (biggest first)")
    ap.add_argument("--f_mm", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="redo tracking and all people")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    out_root = Path(args.output_root).resolve()
    os.chdir(GVHMR_DIR)
    sys.path.insert(0, str(GVHMR_DIR))
    import torch
    from hydra import compose, initialize_config_module

    from hmr4d.configs import register_store_gvhmr
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.video_io_utils import get_video_lwh

    spec = importlib.util.spec_from_file_location("gvhmr_demo", GVHMR_DIR / "tools" / "demo" / "demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    # the two big image networks run in 16 bit
    plain_pose, plain_features = demo.VitPoseExtractor, demo.Extractor

    def pose_extractor(*a, **k):
        e = plain_pose(*a, **k)
        half_precision(e.pose)
        return e

    def feature_extractor(*a, **k):
        e = plain_features(*a, **k)
        half_precision(e.extractor)
        return e

    demo.VitPoseExtractor, demo.Extractor = pose_extractor, feature_extractor

    # the folders are set below; Hydra only gets a plain placeholder name (take names may hold dots, spaces...)
    overrides = ["video_name=take", "static_cam=True", "verbose=False", "use_dpvo=False", f"output_root={out_root.as_posix()}"]
    if args.f_mm:
        overrides.append(f"f_mm={args.f_mm}")
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)
    take_dir = out_root / (args.take_name or video.stem)
    cfg.output_dir = str(take_dir)
    take_dir.mkdir(parents=True, exist_ok=True)
    (take_dir / "preprocess").mkdir(exist_ok=True)
    video_copy = take_dir / "0_input_video.mp4"

    # --- the working copy of the video (30 fps re-encode, as GVHMR's demo makes it, but upright)
    upright = copy_is_current(video, video_copy)
    if not upright:
        print("[gvhmr] the old working copy ignored the video's rotation; redoing this take", flush=True)
        args.force = True
    if not upright or not video_copy.exists():  # written whole (temp file, then renamed), so it is complete
        make_working_copy(video, video_copy, crf=demo.CRF)
    F, W, H = get_video_lwh(video_copy)
    fps = 30.0

    # --- track everyone once
    tracks_file = take_dir / "preprocess" / "tracks.pt"
    if args.force or not tracks_file.exists():
        from hmr4d.utils.preproc import Tracker

        tracker = Tracker()
        history = tracker.track(str(video_copy))
        del tracker
        torch.save(history, tracks_file)
    else:
        history = torch.load(tracks_file)
    people = stitch_people(tracks_from_history(history), F, fps, W, H)
    if not people:
        raise SystemExit("[gvhmr] no person found in the video")
    found = len(people)
    people = people[: args.people]
    print(f"[gvhmr] {found} people found in the video; capturing {len(people)} (biggest first)")
    if len(people) < args.people:
        print(f"[warn] asked for {args.people} people but only {len(people)} are in view long enough")

    model = None
    entries = []
    for i, person in enumerate(people):
        pdir = take_dir if i == 0 else take_dir / f"person{i + 1}"
        print(f"[person] {i + 1}/{len(people)} {pdir.name}", flush=True)
        pdir.mkdir(exist_ok=True)
        (pdir / "preprocess").mkdir(exist_ok=True)
        boxes, present = person_boxes(person, F, fill_gap=int(0.5 * fps))
        result = pdir / "hmr4d_results.pt"
        bbx_file = pdir / "preprocess" / "bbx.pt"
        # a box that changed (other person / re-tracking) invalidates the old result of this folder
        if bbx_file.exists() and not args.force:
            old = torch.load(bbx_file)["bbx_xyxy"].numpy()
            if old.shape != boxes.shape or np.abs(old - boxes).mean() > 2.0:
                print(f"[gvhmr] person {i + 1} changed; redoing it")
                for f in [result, pdir / "preprocess" / "vitpose.pt", pdir / "preprocess" / "vit_features.pt",
                          pdir / "smplx_result.npz", pdir / "smplx_refined.npz", pdir / "hands_raw.npz", pdir / "vivo_scene.npz"]:
                    f.unlink(missing_ok=True)
        if args.force:
            for f in [result, pdir / "preprocess" / "vitpose.pt", pdir / "preprocess" / "vit_features.pt"]:
                f.unlink(missing_ok=True)
        bbx_xyxy = torch.from_numpy(boxes).float()
        torch.save({"bbx_xyxy": bbx_xyxy, "bbx_xys": get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()}, bbx_file)
        np.savez(pdir / "track.npz", present=present)

        cfg.video_path = str(video_copy)
        cfg.output_dir = str(pdir)
        if not result.exists():
            demo.run_preprocess(cfg)
            data = demo.load_data_dict(cfg)
            if model is None:
                import hydra

                model = hydra.utils.instantiate(cfg.model, _recursive_=False)
                model.load_pretrained_model(cfg.ckpt_path)
                model = model.eval().cuda()
            with torch.no_grad():
                pred = model.predict(data, static_cam=True)
            torch.save(demo.detach_to_cpu(pred), result)
            print(f"[gvhmr] person {i + 1}: saved {result}")
        else:
            print(f"[gvhmr] person {i + 1}: already done")
        entries.append({"dir": "." if i == 0 else pdir.name, "frames_in_view": int(present.sum())})

    (take_dir / PEOPLE_FILE).write_text(json.dumps({"requested": args.people, "found": found, "people": entries}, indent=1))
    print(f"[gvhmr] done: {len(entries)} people -> {take_dir / PEOPLE_FILE}")


if __name__ == "__main__":
    main()
