"""The extraction engine: the Vivo_VideoMocap folder (GVHMR, WiLoR, pipeline/) and its 'mocap' conda Python.

The window program stays small: the AI models (torch, CUDA, several GB) run in their own Python, started as a
separate process. This module finds that engine and builds its command lines.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

RUN_ALL = Path("pipeline") / "run_all.py"
EXPORT = Path("pipeline") / "stage_export.py"
STAGES = ["gvhmr", "wilor", "merge", "refine", "scene", "render", "export"]
STAGE_LABELS = {
    "gvhmr": "Body motion (GVHMR)",
    "wilor": "Hands and fingers (WiLoR)",
    "merge": "Merge and smoothing",
    "refine": "Cleanup (Lissom: feet, pops, jitter)",
    "scene": "Preparing the 3D view",
    "render": "Overlay videos",
    "export": "BVH / FBX export",
}
STAGE_RE = re.compile(r"^\[stage\] (\w+) (\d+)/(\d+) (run|skip)")
PERSON_RE = re.compile(r"^\[person\] (\d+)/(\d+)")
RUN_FRAMES_RE = re.compile(r"^\[run\] .+: (\d+) frames, ")
RUN_TAKE_RE = re.compile(r"^\[run\] take: (.+)$")
RUN_PEOPLE_RE = re.compile(r"^\[run\] people: (\d+)")
REMAINING_RE = re.compile(r"<((?:\d+:)?\d+:\d+)[,\]]")
# rough cost of each step on a first run: (seconds per frame per person, seconds per person). The window learns the
# real numbers of this PC from every run and keeps them.
STAGE_COST = {"gvhmr": (0.065, 25.0), "wilor": (0.03, 15.0), "merge": (0.004, 8.0), "refine": (0.004, 6.0), "scene": (0.002, 8.0),
              "render": (0.06, 10.0), "export": (0.002, 12.0)}
PERCENT_RE = re.compile(r"(\d{1,3})%\|")


def app_dir() -> Path:
    """Folder of the .exe when packaged, otherwise the source tree root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def is_engine(folder: str | Path | None) -> bool:
    return bool(folder) and (Path(folder) / RUN_ALL).is_file() and (Path(folder) / "GVHMR").is_dir()


def find_engine(saved: str | None = None) -> str:
    candidates = [saved] if saved else []
    here = app_dir()
    candidates += [str(p) for p in [here, *here.parents][:5]]
    for c in candidates:
        if is_engine(c):
            return str(Path(c).resolve())
    # not set up yet: the program's own folder (it has pipeline\), so the window can say to run Setup Engine
    for c in candidates:
        if c and (Path(c) / RUN_ALL).is_file():
            return str(Path(c).resolve())
    return saved or ""


# files the engine needs: (path in the engine folder, what it is, where it comes from)
MODEL_FILES = [
    ("GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz", "SMPL-X body model", "you (smpl-x.is.tue.mpg.de)"),
    ("WiLoR/mano_data/MANO_RIGHT.pkl", "MANO hand model", "you (mano.is.tue.mpg.de)"),
    ("GVHMR/inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt", "GVHMR weights", "Setup Engine"),
    ("GVHMR/inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt", "HMR2 weights", "Setup Engine"),
    ("GVHMR/inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth", "ViTPose weights", "Setup Engine"),
    ("GVHMR/inputs/checkpoints/yolo/yolov8x.pt", "YOLO weights", "Setup Engine"),
    ("WiLoR/pretrained_models/wilor_final.ckpt", "WiLoR weights", "Setup Engine"),
    ("WiLoR/pretrained_models/detector.pt", "WiLoR hand detector", "Setup Engine"),
]


def missing_models(folder: str | Path) -> list[tuple[str, str, str]]:
    return [m for m in MODEL_FILES if not (Path(folder) / m[0]).is_file()]


def python_ok(path: str | Path | None) -> bool:
    return bool(path) and Path(path).is_file()


def find_python(saved: str | None = None) -> str:
    if python_ok(saved):
        return str(saved)
    # the environment made by "Setup Engine" (engine\env next to the program)
    here = app_dir()
    for folder in [here, *here.parents][:3]:
        exe = folder / "engine" / "env" / "python.exe"
        if exe.is_file():
            return str(exe)
    home = Path.home()
    roots = [home / "miniconda3", home / "anaconda3", home / "miniforge3", home / "mambaforge",
             Path(os.environ.get("LOCALAPPDATA", "")) / "miniconda3", Path("C:/ProgramData/miniconda3"), Path("C:/ProgramData/anaconda3")]
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        roots.insert(0, Path(prefix).parent.parent)
    for root in roots:
        exe = root / "envs" / "mocap" / "python.exe"
        if exe.is_file():
            return str(exe)
    return saved or ""


def process_env(python: str) -> dict:
    env = dict(os.environ)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    root = Path(python).parent
    env["PATH"] = os.pathsep.join([str(root / "Library" / "bin"), str(root / "Scripts"), str(root), env.get("PATH", "")])
    return env


def is_lissom(folder: str | Path | None) -> bool:
    """A Lissom Motion Refine program folder (source checkout or the app folder of a release)."""
    return bool(folder) and (Path(folder) / "core" / "pipeline.py").is_file() and (Path(folder) / "core" / "feet.py").is_file()


def find_lissom(engine: str | None, saved: str | None = None) -> str:
    """The saved Lissom folder, VIVO_LISSOM_DIR, or one next to the engine folder (as the engine looks for it)."""
    for c in (saved, os.environ.get("VIVO_LISSOM_DIR")):
        if is_lissom(c):
            return str(Path(c).resolve())
    if not engine:
        return ""
    found = []
    for pattern in ("*", "*/*", "*/*/*"):
        try:
            found += [p for p in Path(engine).resolve().parent.glob(pattern) if p.is_dir() and is_lissom(p)]
        except OSError:
            continue
    if not found:
        return ""
    best = max(found, key=lambda p: ((p / ".git").exists(), (p / "core" / "pipeline.py").stat().st_mtime))
    return str(best.resolve())


def extract_args(engine: str, video: str, options: dict, force: str | None = None) -> list[str]:
    args = [str(Path(engine) / RUN_ALL), "--video", video]
    if options.get("people", 1) > 1:
        args += ["--people", str(int(options["people"]))]
    if options.get("f_mm"):
        args += ["--f_mm", str(int(options["f_mm"]))]
    if not options.get("render", False):
        args.append("--no_render")
    if not options.get("export", True):
        args.append("--no_export")
    if options.get("floor", "contact") != "contact":
        args += ["--floor", options["floor"]]
    if options.get("level", "auto") != "auto":
        args += ["--level", options["level"]]
    if options.get("refine") and options.get("lissom_dir"):
        args += ["--refine", "on", "--lissom_dir", options["lissom_dir"]]
    else:
        args += ["--refine", "off"]
    merge = []
    for key in ("smooth_body_sec", "smooth_wrist_sec", "smooth_finger_sec", "max_gap_sec", "min_conf"):
        if key in options:
            merge += [f"--{key}", f"{options[key]:g}"]
    if merge:
        args.append("--merge_args=" + " ".join(merge))  # "=" form: the value itself starts with "--"
    if force:
        args += ["--force", force]
    return args


def export_args(engine: str, take_folder: str, name: str, fbx: bool = True) -> list[str]:
    return [str(Path(engine) / EXPORT), "--gvhmr_dir", take_folder, "--name", name] + ([] if fbx else ["--no_fbx"])


def take_name(engine: str, video: str, frames: int | None = None) -> str:
    """The take a video belongs to, by the engine's own rule (pipeline/take_names.py)."""
    path = Path(engine) / "pipeline" / "take_names.py"
    module = _take_names.get(path)
    if module is None:
        spec = importlib.util.spec_from_file_location("vivo_take_names", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _take_names[path] = module
    return module.take_name(outputs_dir(engine), video, frames)


_take_names: dict = {}


def outputs_dir(engine: str) -> Path:
    return Path(engine) / "outputs"
