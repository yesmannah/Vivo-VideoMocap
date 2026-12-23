"""Video -> GVHMR (body) -> WiLoR (hands) -> merge/smooth -> Lissom cleanup -> overlay videos -> BVH/FBX.

Usage (mocap env):
  python pipeline/run_all.py --video videos/take01.mp4
Outputs go to outputs/<video name>/.
Each stage is skipped if its result already exists (use --force to redo a stage onwards).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROOT, copy_is_current, find_lissom, motion_stamp, video_fps  # noqa: E402
from level import read_info  # noqa: E402
from stage_scene import SCENE_VERSION  # noqa: E402
from take_names import remember_source, take_name  # noqa: E402

import numpy as np  # noqa: E402

PY = sys.executable
# behave like an activated conda env (ffmpeg, CUDA DLLs live in <env>\Library\bin)
_env = Path(PY).parent
os.environ["PATH"] = os.pathsep.join([str(_env / "Library" / "bin"), str(_env / "Scripts"), str(_env), os.environ.get("PATH", "")])
PEOPLE_FILE = "people.json"
STAGES = ["gvhmr", "wilor", "merge", "refine", "scene", "render", "export"]
REFINE_FILES = ("smplx_refined.npz", "refine_report.json")


def run(cmd, cwd=None):
    print("\n>>", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(f"stage failed: {cmd[1]}")


def range_label(t):
    m, sec = divmod(t, 60.0)
    return f"{int(m)}m{sec:04.1f}s"


def cut_range(video, start, end, clip_dir):
    """Cut [start, end] seconds out of the video into its own clip (frame-accurate re-encode); the clip becomes the
    take, named <video>_<start>-<end>, e.g. ksw_1m05.0s-1m40.0s."""
    fps, n, w, h = video_fps(video)
    duration = n / fps if fps else 0.0
    start = max(start or 0.0, 0.0)
    end = min(end if end is not None else duration, duration) if duration else end
    if end is None or end - start < 0.2:
        raise SystemExit(f"range {start:.2f}-{end} s is empty (video is {duration:.2f} s)")
    clip_dir.mkdir(parents=True, exist_ok=True)
    base, number = f"{video.stem}_{range_label(start)}-{range_label(end)}", 1
    size = video.stat().st_size
    while True:  # another video with the same file name may have been cut at the same place: its clip is not this one's
        clip = clip_dir / (f"{base}.mp4" if number == 1 else f"{base}_{number}.mp4")
        note = clip.with_suffix(".json")
        try:
            if not clip.exists() or json.loads(note.read_text(encoding="utf-8"))["source_size"] == size:
                break
        except (OSError, ValueError, KeyError):  # a clip from before the note existed
            if video_fps(clip)[2:] == (w, h):
                break
        number += 1
    if clip.exists():
        print(f"[run] range {start:.2f}-{end:.2f} s: using {clip.name}")
        return clip
    print(f"[run] cutting {start:.2f}-{end:.2f} s out of {video.name} ...", flush=True)
    tmp = clip.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video), "-t", f"{end - start:.3f}",
           "-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", "-an", str(tmp)]
    r = subprocess.run(cmd)
    if r.returncode != 0 or not tmp.exists():
        raise SystemExit("cutting the range failed (ffmpeg)")
    tmp.replace(clip)
    note.write_text(json.dumps({"source": str(video), "source_size": size}), encoding="utf-8")
    return clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", default=None, help="base name of the BVH/FBX (default: take name)")
    ap.add_argument("--take_name", default=None, help="output folder name (default: video file name, as GVHMR names it)")
    ap.add_argument("--fps", type=float, default=None, help="frame rate of the original video (default: read from --video)")
    ap.add_argument("--f_mm", type=int, default=None, help="lens focal length (35mm equiv), improves accuracy if known")
    ap.add_argument("--floor", choices=["contact", "once"], default="contact",
                    help="contact: planted feet on the floor on every frame; once: GVHMR heights, one floor for the take")
    ap.add_argument("--level", choices=["auto", "off"], default="auto",
                    help="auto: one direction of gravity when the camera stands still, and a body lying still rests on "
                         "the floor; off: as GVHMR sees it (e.g. someone lying on a sofa)")
    ap.add_argument("--start", type=float, default=None, help="capture only from this time (seconds)")
    ap.add_argument("--end", type=float, default=None, help="capture only up to this time (seconds)")
    ap.add_argument("--people", type=int, default=1, help="how many people to capture, biggest first")
    ap.add_argument("--force", choices=STAGES, default=None, help="re-run from this stage onwards")
    ap.add_argument("--hand_kp", action="store_true", help="also render raw hand keypoint debug video")
    ap.add_argument("--no_render", action="store_true", help="skip the overlay videos (the app draws its own overlay)")
    ap.add_argument("--no_export", action="store_true", help="skip BVH/FBX export")
    ap.add_argument("--merge_args", default="", help='extra args for stage_merge, e.g. "--smooth_finger_sec 0.06"')
    ap.add_argument("--refine", choices=["auto", "on", "off"], default="auto",
                    help="clean the body with Lissom Motion Refine (foot lock, pops, jitter); auto: when Lissom is found")
    ap.add_argument("--lissom_dir", default=None, help="Lissom Motion Refine folder (default: found next to this engine)")
    ap.add_argument("--refine_args", default="", help='extra args for stage_refine, e.g. "--smooth_s 0.15"')
    args = ap.parse_args()

    video = Path(args.video).resolve()
    out_root = ROOT / "outputs"
    if args.start is not None or args.end is not None:
        video = cut_range(video, args.start, args.end, out_root / "_clips")
    fps, n, w, h = video_fps(video)
    take = args.take_name or take_name(out_root, video, n)
    if take != video.stem and not args.take_name:
        print(f"[run] another video named {video.stem} was captured before; this one is saved as {take}", flush=True)
    name = args.name or take
    gdir = out_root / take
    if not args.take_name:
        remember_source(gdir, video)
    fps = args.fps or fps
    print(f"[run] {video.name}: {n} frames, {fps:.2f} fps, {w}x{h} -> {gdir}")
    print(f"[run] take: {take}", flush=True)
    force_from = STAGES.index(args.force) if args.force else len(STAGES)

    def need(stage, marker):
        todo = STAGES.index(stage) >= force_from or not (gdir / marker).exists()
        # progress marker read by the Vivo VideoMocap app
        print(f"[stage] {stage} {STAGES.index(stage) + 1}/{len(STAGES)} {'run' if todo else 'skip'}", flush=True)
        return todo

    # --- body (GVHMR): one folder per person; person 1 is the take folder itself
    def people_dirs():
        info = gdir / PEOPLE_FILE
        if info.exists():
            data = json.loads(info.read_text())
            return data.get("requested", 1), [(gdir / e["dir"]).resolve() for e in data["people"]]
        if (gdir / "hmr4d_results.pt").exists():  # a take made before multi-person support
            return 1, [gdir]
        return 0, []

    if not copy_is_current(video, gdir / "0_input_video.mp4"):
        # made before rotation support from a sideways / upside-down phone video: everything was wrong; redo it all
        print("[run] this take was made from a turned copy of the video; redoing every step", flush=True)
        force_from = 0
        args.force = "gvhmr"
    requested, dirs = people_dirs()
    body_todo = (STAGES.index("gvhmr") >= force_from or requested < args.people
                 or not dirs or any(not (d / "hmr4d_results.pt").exists() for d in dirs[: args.people]))
    print(f"[stage] gvhmr 1/{len(STAGES)} {'run' if body_todo else 'skip'}", flush=True)
    if body_todo:
        cmd = [PY, HERE / "stage_gvhmr.py", "--video", video, "--output_root", out_root, "--take_name", take, "--people", args.people]
        if args.f_mm:
            cmd += ["--f_mm", args.f_mm]
        if args.force == "gvhmr":
            cmd.append("--force")
        run(cmd)
        requested, dirs = people_dirs()
    dirs = dirs[: args.people]
    names = [name if i == 0 else f"{name}_p{i + 1}" for i in range(len(dirs))]
    many = len(dirs) > 1
    print(f"[run] people: {len(dirs)}", flush=True)
    video_copy = gdir / "0_input_video.mp4"

    def each(stage, marker, make_cmd):
        todo = [i for i, d in enumerate(dirs) if STAGES.index(stage) >= force_from or not (d / marker(i)).exists()]
        print(f"[stage] {stage} {STAGES.index(stage) + 1}/{len(STAGES)} {'run' if todo else 'skip'}", flush=True)
        for i in todo:
            if many:
                print(f"[person] {i + 1}/{len(dirs)}", flush=True)
            run(make_cmd(i, dirs[i]))

    # a scene made by an older version of the scene stage (e.g. before the floor fix) is redone, and so is its export
    for i, d in enumerate(dirs):
        scene = d / "vivo_scene.npz"
        if scene.exists():
            try:
                with np.load(scene) as z:
                    old = int(z["version"]) < SCENE_VERSION or str(z["floor_mode"]) != args.floor
            except Exception:  # noqa: BLE001
                old = True
            if old:
                print(f"[run] person {i + 1}: 3D scene made by an older version or other floor setting; redoing it", flush=True)
                for f in (scene, d / f"{names[i]}.fbx", d / f"{names[i]}.bvh", d / f"{names[i]}.motion.npz"):
                    f.unlink(missing_ok=True)

    # hands: one pass for all people together (each hand box goes to one person only), so when any person needs it,
    # everyone's hands are redone and their merge with them
    hands_todo = [i for i, d in enumerate(dirs) if STAGES.index("wilor") >= force_from or not (d / "hands_raw.npz").exists()]
    print(f"[stage] wilor {STAGES.index('wilor') + 1}/{len(STAGES)} {'run' if hands_todo else 'skip'}", flush=True)
    if hands_todo:
        for i, d in enumerate(dirs):
            if i not in hands_todo:
                (d / "smplx_result.npz").unlink(missing_ok=True)
        run([PY, HERE / "stage_wilor.py", "--video", video_copy, "--gvhmr_dir", *dirs])
    # a motion merged with the other setting, or before there was one, is merged again
    for i, d in enumerate(dirs):
        if (d / "smplx_result.npz").exists() and read_info(d).get("level") != args.level:
            print(f"[run] person {i + 1}: merged with another Lying on Floor setting; redoing it", flush=True)
            (d / "smplx_result.npz").unlink()
    each("merge", lambda i: "smplx_result.npz",
         lambda i, d: [PY, HERE / "stage_merge.py", "--gvhmr_dir", d, "--fps", fps, "--level", args.level, *args.merge_args.split()])

    # --- cleanup with Lissom Motion Refine
    lissom = find_lissom(args.lissom_dir) if args.refine != "off" else None
    if args.refine == "on" and lissom is None:
        raise SystemExit("Lissom Motion Refine not found: give --lissom_dir, or set VIVO_LISSOM_DIR, or use --refine off")
    if lissom is None:
        print(f"[stage] refine {STAGES.index('refine') + 1}/{len(STAGES)} skip", flush=True)
        for d in dirs:  # turned off: the later steps go back to the merged motion
            for f in REFINE_FILES:
                (d / f).unlink(missing_ok=True)
    else:
        settings = " ".join(args.refine_args.split())

        def refine_current(d):
            out, rep = d / REFINE_FILES[0], d / REFINE_FILES[1]
            if not out.exists() or not rep.exists() or out.stat().st_mtime < (d / "smplx_result.npz").stat().st_mtime:
                return False
            try:
                return json.loads(rep.read_text()).get("settings", "") == settings
            except ValueError:
                return False

        for d in dirs:
            if not refine_current(d):
                (d / REFINE_FILES[0]).unlink(missing_ok=True)
        each("refine", lambda i: REFINE_FILES[0],
             lambda i, d: [PY, HERE / "stage_refine.py", "--gvhmr_dir", d, "--lissom_dir", lissom, "--settings", settings,
                           *args.refine_args.split()])

    # a scene, overlay or export made from another motion (cleanup turned on or off, or redone) is made again
    for i, d in enumerate(dirs):
        scene = d / "vivo_scene.npz"
        if not scene.exists():
            continue
        try:
            with np.load(scene) as z:
                stamp = str(z["motion_stamp"]) if "motion_stamp" in z else None
        except Exception:  # noqa: BLE001
            stamp = ""
        now = motion_stamp(d)
        if stamp is None and now.startswith("smplx_result.npz"):
            continue  # a scene from before the cleanup step existed, made from the merged motion
        if stamp != now:
            print(f"[run] person {i + 1}: the motion changed; redoing its 3D scene and export", flush=True)
            stale = [scene, d / f"{names[i]}.fbx", d / f"{names[i]}.bvh", d / f"{names[i]}.motion.npz"]
            if i == 0:
                stale += [gdir / f for f in ("final_compare.mp4", "final_overlay.mp4", "final_global.mp4")]
            for f in stale:
                f.unlink(missing_ok=True)

    each("scene", lambda i: "vivo_scene.npz",
         lambda i, d: [PY, HERE / "stage_scene.py", "--gvhmr_dir", d, "--video", video_copy, "--ref_dir", dirs[0],
                      "--floor", args.floor])
    if args.no_render:
        print("[stage] render skipped (--no_render)", flush=True)
    elif need("render", "final_compare.mp4"):  # overlay videos: person 1
        run([PY, HERE / "stage_render.py", "--gvhmr_dir", gdir] + (["--hand_kp"] if args.hand_kp else []))
    if args.no_export:
        print("[stage] export skipped (--no_export)", flush=True)
    else:
        each("export", lambda i: f"{names[i]}.fbx", lambda i, d: [PY, HERE / "stage_export.py", "--gvhmr_dir", d, "--name", names[i]])

    print(f"\n[run] done. Results in {gdir}")
    files = [gdir / f for f in ["final_compare.mp4", "final_overlay.mp4", "final_global.mp4"]]
    for d, n in zip(dirs, names):
        files += [d / f"{n}.fbx", d / f"{n}.bvh"]
    for f in files:
        if f.exists():
            print("  ", f)


if __name__ == "__main__":
    main()
