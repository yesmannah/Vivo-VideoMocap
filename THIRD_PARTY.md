# Third-party software and models

Vivo VideoMocap's own code (the window program in `vivo_mocap\`, the scripts in `pipeline\`, `setup\` and `tools\`) is
licensed under the GNU General Public License v3.0. The release zip contains no model, weight or third-party AI code:
`Setup Engine.bat` downloads them from their official sources onto your PC, and they keep their own licenses below.

## AI models (downloaded by Setup Engine) — non-commercial

| Component | Source | License |
|---|---|---|
| GVHMR (code and weights: GVHMR, HMR2, ViTPose, YOLOv8 checkpoints from the GVHMR release) | [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR), commit `ee960bb` | Copyright Zhejiang University, all rights reserved; free for non-commercial research and education only. See `GVHMR\LICENSE`. |
| WiLoR (code, weights, hand detector) | [rolpotamias/WiLoR](https://github.com/rolpotamias/WiLoR), commit `fcb9113`; weights from [Hugging Face](https://huggingface.co/spaces/rolpotamias/WiLoR) | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Used unmodified. See `WiLoR\license.txt`. |
| HMR2 / 4DHumans (weights used by GVHMR) | [shubham-goel/4D-Humans](https://github.com/shubham-goel/4D-Humans) | MIT (the weights were trained with SMPL, whose license applies) |
| ViTPose | [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose) | Apache-2.0 |
| YOLOv8 (ultralytics) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |

## Body and hand models (you download them yourself) — non-commercial

| Model | Source | License |
|---|---|---|
| SMPL-X | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) | SMPL-X Model License: non-commercial scientific research only; may not be redistributed. |
| MANO | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) | MANO Model License: non-commercial scientific research only; may not be redistributed. |

Because of these licenses, motion produced with Vivo VideoMocap may only be used non-commercially unless you obtain
commercial licenses from the respective owners (for SMPL-X / MANO: Meshcapade GmbH, for GVHMR and WiLoR: their authors).

## Engine software (installed by Setup Engine)

| Component | License |
|---|---|
| Miniforge / conda-forge packages (Python 3.10, ffmpeg GPL build, ...) | BSD-3-Clause (Miniforge); per package, ffmpeg GPL-2.0+ |
| PyTorch, torchvision (CUDA 12.8 build, includes NVIDIA CUDA runtime libraries under the NVIDIA EULA) | BSD-3-Clause |
| PyTorch3D 0.7.9 — the wheel attached to this project's release is built, unmodified except for MSVC build flags in `setup.py`, from [facebookresearch/pytorch3d](https://github.com/facebookresearch/pytorch3d) commit `33824be` | BSD-3-Clause |
| Blender 4.2 LTS (portable, only when no Blender is installed; used to write FBX) | GPL-3.0 or later, [blender.org](https://www.blender.org) |
| Other Python packages, pinned in `setup\requirements-engine.txt` (numpy, scipy, opencv-python, pytorch-lightning, hydra-core, smplx, chumpy, pyrender, trimesh, timm, einops, ...) | each under its own open-source license |

## Python packages inside `Vivo VideoMocap.exe`

| Package | License |
|---|---|
| Python | PSF License |
| PySide6 / shiboken6 (Qt for Python) | LGPL-3.0 |
| Qt 6 | LGPL-3.0 |
| NumPy | BSD-3-Clause |
| PyOpenGL | BSD-3-Clause |
| OpenCV (opencv-python-headless, includes FFmpeg under LGPL-2.1) | Apache-2.0 |
| PyInstaller bootloader | GPL-2.0 with the bootloader exception |

Vivo VideoMocap is not made or endorsed by the authors of any of the above.
