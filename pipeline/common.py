"""Shared helpers: paths, SMPL-X model, rotations, forward kinematics."""
import os
from pathlib import Path

# torch>=2.6 defaults torch.load(weights_only=True); GVHMR/WiLoR/ultralytics checkpoints are full pickles.
# All checkpoints here come from the official project sources (GVHMR Drive, WiLoR HF, Ultralytics releases).
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# WiLoR's renderer picks EGL (Linux only) unless a platform is set; on Windows name the Windows one, so the original
# WiLoR source works unchanged
os.environ.setdefault("PYOPENGL_PLATFORM", "egl" if os.name != "nt" else "nt")

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
GVHMR_DIR = ROOT / "GVHMR"
WILOR_DIR = ROOT / "WiLoR"
BODY_MODELS = GVHMR_DIR / "inputs" / "checkpoints" / "body_models"
MANO_DIR = WILOR_DIR / "mano_data"

# SMPL-X joint indices
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 18, 19, 20, 21
L_SHOULDER, R_SHOULDER = 16, 17
L_HAND0, R_HAND0 = 25, 40  # first finger joint of each hand (15 joints each)
NUM_BODY_JOINTS = 22  # pelvis..right_wrist
SIDES = ("left", "right")

# x-mirror used to convert right-hand (MANO) rotations to the left side
MIRROR = np.diag([-1.0, 1.0, 1.0])


def make_smplx(device="cpu", num_betas=10):
    import smplx

    return smplx.create(
        str(BODY_MODELS),
        model_type="smplx",
        gender="neutral",
        use_pca=False,
        flat_hand_mean=True,  # WiLoR/MANO hand pose is absolute (no mean offset)
        num_betas=num_betas,
    ).to(device)


def make_mano(device="cpu"):
    import smplx

    return smplx.create(
        str(MANO_DIR / "MANO_RIGHT.pkl"), model_type="mano", is_rhand=True, use_pca=False, flat_hand_mean=True
    ).to(device)


# ---------------------------------------------------------------- rotations
def aa_to_mat(aa):
    aa = np.asarray(aa, dtype=np.float64)
    return R.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(aa.shape[:-1] + (3, 3))


def mat_to_aa(m):
    m = np.asarray(m, dtype=np.float64)
    return R.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(m.shape[:-2] + (3,))


def mirror_mat(m):
    """Mirror rotation matrices across the YZ plane (right hand <-> left hand)."""
    return MIRROR @ m @ MIRROR


def kabsch(src, dst):
    """Rotation A minimizing ||A @ src_i - dst_i|| (points already centered at a common root)."""
    H = src.T @ dst
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


# ---------------------------------------------------------------- SMPL-X params
def full_pose_aa(params):
    """(F, 55, 3) local axis-angle pose from a SMPL-X param dict (numpy)."""
    F = params["global_orient"].shape[0]
    zeros3 = np.zeros((F, 1, 3))
    lh = params.get("left_hand_pose", np.zeros((F, 45))).reshape(F, 15, 3)
    rh = params.get("right_hand_pose", np.zeros((F, 45))).reshape(F, 15, 3)
    return np.concatenate(
        [
            params["global_orient"].reshape(F, 1, 3),
            params["body_pose"].reshape(F, 21, 3),
            zeros3, zeros3, zeros3,  # jaw, leye, reye
            lh,
            rh,
        ],
        axis=1,
    )


def global_rotations(local_mats, parents):
    """Forward kinematics on rotations. local_mats: (F, J, 3, 3)."""
    out = np.empty_like(local_mats)
    for j in range(local_mats.shape[1]):
        p = parents[j]
        out[:, j] = local_mats[:, j] if p < 0 else out[:, p] @ local_mats[:, j]
    return out


@torch.no_grad()
def smplx_forward(model, params, device="cpu", batch=256):
    """Run SMPL-X on numpy params. Returns joints (F,J,3), vertices (F,V,3)."""
    F = params["global_orient"].shape[0]
    joints, verts = [], []
    for s in range(0, F, batch):
        sl = slice(s, s + batch)
        n = params["global_orient"][sl].shape[0]
        t = lambda k, d: torch.as_tensor(params.get(k, np.zeros((F, d)))[sl], dtype=torch.float32, device=device)
        out = model(
            global_orient=t("global_orient", 3),
            body_pose=t("body_pose", 63),
            left_hand_pose=t("left_hand_pose", 45),
            right_hand_pose=t("right_hand_pose", 45),
            betas=t("betas", model.num_betas),
            transl=t("transl", 3),
            jaw_pose=torch.zeros(n, 3, device=device),
            leye_pose=torch.zeros(n, 3, device=device),
            reye_pose=torch.zeros(n, 3, device=device),
            expression=torch.zeros(n, model.num_expression_coeffs, device=device),
        )
        joints.append(out.joints.cpu().numpy())
        verts.append(out.vertices.cpu().numpy())
    return np.concatenate(joints), np.concatenate(verts)


# ---------------------------------------------------------------- Lissom Motion Refine (the cleanup step)
def is_lissom(folder) -> bool:
    return bool(folder) and (Path(folder) / "core" / "pipeline.py").is_file() and (Path(folder) / "core" / "feet.py").is_file()


def find_lissom(saved=None):
    """The Lissom Motion Refine program folder: the given one, VIVO_LISSOM_DIR, or one found next to this engine
    (a source checkout, a git one first, or the app folder of an unpacked release). None if there is none."""
    for c in (saved, os.environ.get("VIVO_LISSOM_DIR")):
        if is_lissom(c):
            return Path(c).resolve()
    found = []
    base = ROOT.parent
    for pattern in ("*", "*/*", "*/*/*"):
        try:
            found += [p for p in base.glob(pattern) if p.is_dir() and is_lissom(p)]
        except OSError:
            continue
    if not found:
        return None
    return max(found, key=lambda p: ((p / ".git").exists(), (p / "core" / "pipeline.py").stat().st_mtime)).resolve()


def load_lissom(folder):
    """Lissom's numpy pipeline (core/pipeline.py) as a module, imported under its own package name."""
    import importlib.util
    import sys

    core = Path(folder) / "core"
    name = "lissom_core"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, core / "__init__.py", submodule_search_locations=[str(core)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + ".pipeline")


def motion_file(gdir) -> Path:
    """The motion the later steps (3D view, overlay videos, export) use: cleaned by Lissom when that step ran."""
    refined = Path(gdir) / "smplx_refined.npz"
    return refined if refined.exists() else Path(gdir) / "smplx_result.npz"


def motion_stamp(gdir) -> str:
    """Which motion file the later steps would use now, and its version (time written)."""
    f = motion_file(gdir)
    return f"{f.name}:{f.stat().st_mtime_ns}" if f.exists() else ""


def project(points, K):
    """points (F,N,3) camera coords, K (F,3,3) -> (F,N,2)."""
    p = np.einsum("fij,fnj->fni", K, points)
    return p[..., :2] / np.clip(p[..., 2:3], 1e-6, None)


def half_precision(module):
    """Run a network in 16-bit floats, which is several times faster; its results come out as normal 32-bit ones.

    Measured on a 300-frame clip against 32-bit: body keypoints move 0.005 px on average, 0.13 px at most.
    Set VIVO_FULL_PRECISION=1 to go without."""
    if os.environ.get("VIVO_FULL_PRECISION") == "1" or not torch.cuda.is_available():
        return module
    plain = module.forward

    def full(x):
        if torch.is_tensor(x):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, dict):
            return {k: full(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(full(v) for v in x)
        return x

    def forward(*args, **kwargs):
        with torch.autocast("cuda", dtype=torch.float16):
            out = plain(*args, **kwargs)
        return full(out)

    module.forward = forward
    return module


def load_gvhmr(gvhmr_out_dir):
    pred = torch.load(Path(gvhmr_out_dir) / "hmr4d_results.pt", map_location="cpu")

    def conv(d):
        return {k: v.numpy().astype(np.float64) for k, v in d.items()}

    return conv(pred["smpl_params_global"]), conv(pred["smpl_params_incam"]), pred["K_fullimg"].numpy()


def video_fps(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


# ---------------------------------------------------------------- working copy of the video
# Phone videos are often stored sideways / upside down with a "rotate when showing" flag. Players and OpenCV obey the
# flag, but GVHMR's frame reader does not, so the working copy is made with ffmpeg, which applies it.
COPY_INFO = "copy.json"


def source_rotation(video) -> int:
    """Degrees the player turns the video when showing it (0, 90, 180, 270); 0 if unknown."""
    import json
    import subprocess

    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream_side_data=rotation:stream_tags=rotate", "-of", "json", str(video)],
                             capture_output=True, text=True, timeout=60).stdout
        stream = (json.loads(out or "{}").get("streams") or [{}])[0]
        angle = stream.get("tags", {}).get("rotate")
        for side in stream.get("side_data_list", []):
            if "rotation" in side:
                angle = side["rotation"]
        return int(round(float(angle or 0))) % 360
    except Exception:  # noqa: BLE001
        return 0


def copy_is_current(video, copy) -> bool:
    """False when the working copy was made the old way from a rotated video (so it is sideways / upside down)."""
    import json

    copy = Path(copy)
    info = copy.parent / "preprocess" / COPY_INFO
    if info.exists() or not copy.exists():
        return True
    if not Path(video).exists() or source_rotation(video) == 0:
        info.parent.mkdir(parents=True, exist_ok=True)
        info.write_text(json.dumps({"upright": True, "rotation": 0}))
        return True
    return False


def make_working_copy(video, copy, crf=23):
    """Re-encode every frame of the video, upright, as a 30 fps mp4 (frame count unchanged, like GVHMR's demo)."""
    import json
    import subprocess

    copy = Path(copy)
    rotation = source_rotation(video)
    tmp = copy.with_name(copy.stem + ".part.mp4")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats", "-i", str(video), "-map", "0:v:0",
           "-vf", "setpts=N/(30*TB)", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", str(tmp)]
    print(f"[copy] making the working copy (turned {rotation} deg)" if rotation else "[copy] making the working copy", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0 or not tmp.exists():
        raise SystemExit("making the working copy of the video failed (ffmpeg)")
    tmp.replace(copy)
    info = copy.parent / "preprocess" / COPY_INFO
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"upright": True, "rotation": rotation}))
