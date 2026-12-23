<div align="center">

# Vivo VideoMocap

**One video in. Body and finger motion out.**

Markerless motion capture from a single ordinary video (a phone is fine): full-body and finger animation for one or
up to 10 people, shown next to the original video and exported as FBX / BVH.

[![Download](https://img.shields.io/github/v/release/yesmannah/Vivo-VideoMocap?label=download&style=for-the-badge)](https://github.com/yesmannah/Vivo-VideoMocap/releases/latest)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?style=for-the-badge)
![NVIDIA GPU](https://img.shields.io/badge/NVIDIA-GPU-76B900?style=for-the-badge)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue?style=for-the-badge)](LICENSE)

[한국어](README.ko.md)

![Vivo VideoMocap](docs/preview.png)

</div>

> [!IMPORTANT]
> **Non-commercial use only.** The program's own code is GPL-3.0, but the AI models it runs (GVHMR, WiLoR) and the
> body / hand models (SMPL-X, MANO) are licensed for **non-commercial research only**. Motion made with Vivo
> VideoMocap therefore cannot be used in commercial work unless you get commercial licenses for those models from
> their owners. See [THIRD_PARTY.md](THIRD_PARTY.md).

## What it does

- **Body and fingers together.** [GVHMR](https://github.com/zju3dv/GVHMR) tracks the body and its path through the
  world, [WiLoR](https://github.com/rolpotamias/WiLoR) tracks both hands; Vivo VideoMocap matches each hand to its
  wrist, rejects bad detections, fills short gaps and smooths everything into one SMPL-X skeleton
  (22 body + 30 finger joints).
- **Several people.** Up to 10 people per video, biggest and longest-visible first, each in its own colour and its
  own FBX, all in the same space.
- **Feet stay on the floor.** Every moment a foot is planted it is put on the floor, so the body does not slowly float
  up or sink; jumps, raised feet and short hangs are kept. Can be turned off for wire work or trampolines.
- **Check it against the video.** The original video with the mesh, bones and raw hand points on top, next to a 3D
  view with 1 to 4 panes (perspective, top, bottom, front, back, sides), one timeline for both, reverse play.
- **Only the part you need.** Pick a range of a long video and only that part is processed.
- **Phone videos just work.** Rotation flags of phone videos are applied, so upside-down or sideways clips come out
  upright.
- **Runs on your PC.** Nothing is uploaded; after the one-time setup no internet is needed.

## Requirements

- Windows 10 or 11, 64-bit
- NVIDIA GPU with 8 GB or more video memory (RTX 20 series or newer) and a recent driver (2025 or newer)
- About 20 GB of free disk space
- Free accounts on the SMPL-X and MANO sites (for the body and hand models, see step 3)

On an RTX 5060 Ti a 10-second clip of one person takes a little over 1 minute and a 30-second one about 2.5 minutes; each extra person adds to that.

## Download and set up (Windows)

1. Download `Vivo-VideoMocap-<version>-win64.zip` from
   [Releases](https://github.com/yesmannah/Vivo-VideoMocap/releases/latest) and unzip it to a short path **without
   spaces or non-English letters**, for example `C:\Vivo-VideoMocap` or `D:\Tools\Vivo-VideoMocap`.
2. Double-click **`Setup Engine.bat`**. It installs everything the AI needs into that folder only (Python 3.10,
   PyTorch with CUDA, the original GVHMR and WiLoR code and their weights, ffmpeg, and a portable Blender for FBX if
   you have none). This downloads about 8 GB and takes 20 to 40 minutes. It is safe to run again; finished steps are
   skipped.
3. The SMPL-X and MANO models need a free sign-up, and their licenses do not let anyone else share them:
   - SMPL-X: [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) → Download → *Download SMPL-X v1.1 (NPZ+PKL, 830 MB)*
   - MANO: [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) → Download → *Models & Code* (`mano_v1_2.zip`)

   Put the two zip files, as they are, into the `models` folder and run **`Setup Engine.bat`** once more.
4. Start **`Vivo VideoMocap.exe`**. The **Engine** section on the left says *Engine ready*, or what is still missing.

## How to use

1. Drop a video on the window or press **Open Video**.
2. For a long video, turn on **Range** and set `Start` / `End` (or move the playhead and press **Set to Playhead**).
   That part becomes its own take.
3. Settings under **Extraction**:
   - **People to Track** (1 to 10).
   - **Lens Focal Length**: the lens the video was shot with (phone 0.5x / 1x / 2x / 3x / 5x, 24 to 85 mm, or a custom
     value). The 3D depth and the walking distance depend on it; `Auto` guesses when you don't know.
   - **Feet on Floor**: on by default; turn off for videos where the person hardly touches the ground.
   - **Lying on Floor**: on by default; turn off when someone lies on a sofa or a bed.
   - **Clean Up (Lissom)**: on by default when Lissom Motion Refine is found: standing feet stay pinned, pops and jitter are removed (see How it works).
4. **Extract Motion**. Progress and the time left are shown in the Progress panel at the bottom left; the time estimate learns the speed of
   your PC. Steps already done are skipped when you extract again.
5. Review: the video on the left, the 3D view on the right, one timeline for both.
   - Video: `Mesh`, `Bones`, `Hand Points`, `Opacity`, `Video`; wheel to zoom at the cursor, drag to pan,
     double-click to reset.
   - 3D: left-drag to orbit, right-drag to pan, wheel to zoom, double-click to reset (or to enlarge one pane when
     there are several). `Trail`, `Camera` (where the video camera stood), `Follow` (camera follows the person).
     The layout list on the toolbar picks 1, 2, 3 or 4 panes; click the name in a pane's corner to change its view.
   - Timeline: first frame, reverse play, play, last frame; click anywhere on the line to jump there.
     Keys: Space play / pause, ← → one frame, Home / End. Ctrl+Z undoes a change of a setting on the left, Ctrl+Shift+Z or Ctrl+Y redoes it (not takes or files).
     **↺ Reset**: *Options Only* puts the options back to their defaults, *Video and Take Only* closes what is open, *Everything* does both. Takes and videos are not deleted.
6. **Smoothing**: `Default`, `Smooth`, `Detailed` or `Custom`, then **Re-apply Smoothing** (only the later steps run
   again).
7. **Export FBX / BVH** writes `<take>.fbx` and `<take>.bvh` (then `<take>_p2.fbx`, ... for more people) to a folder of
   your choice.

Every extraction is kept in the **Takes** list; **Delete** moves a take's folder to the Recycle Bin and leaves the
video alone.

### Tips for filming

- Fixed camera, the whole body in the frame, the person filling a good part of it.
- Bright light and a fast shutter (1/250 s or faster) so hands are not blurred; 60 fps helps fast moves.
- Hands facing the camera, sleeves not covering the wrists.

## Output

| File | Contents |
|---|---|
| `<take>.fbx` / `<take>.bvh` | SMPL-X skeleton animation: 22 body + 30 finger joints, Y-up, centimetres |
| `smplx_result.npz` | SMPL-X parameters (world and camera space), as merged |
| `smplx_refined.npz`, `refine_report.json` | the same after the Lissom cleanup, and its numbers (foot sliding, jitter, foot contacts) |
| `final_overlay.mp4`, `final_compare.mp4`, `final_global.mp4` | Overlay videos (command line, without `--no_render`) |

Takes are stored in `outputs\<take>\` in the program folder.

## Command line

```powershell
engine\env\python.exe pipeline\run_all.py --video D:\clips\take01.mp4 --people 2 --f_mm 24
```

| Option | Meaning |
|---|---|
| `--people N` | number of people to capture (default 1) |
| `--f_mm 24` | 35 mm-equivalent focal length of the lens (iPhone 1x is about 24) |
| `--start 12.5 --end 20` | only this part of the video, in seconds |
| `--floor once` | one floor height for the whole take instead of following planted feet |
| `--force wilor` | redo from this step (`gvhmr`, `wilor`, `merge`, `refine`, `scene`, `render`, `export`) |
| `--refine on` / `off` | clean the body with Lissom Motion Refine (default `auto`: when Lissom is found) |
| `--lissom_dir D:\lissom` | the Lissom Motion Refine folder (default: found next to this program's folder, or `VIVO_LISSOM_DIR`) |
| `--refine_args "--smooth_s 0.15"` | fine-tune the cleanup (`--smooth_s`, `--no_footlock`, `--no_adapt`, `--save_motion`) |
| `--no_render` | skip the overlay videos |
| `--merge_args "--smooth_finger_sec 0.06"` | fine-tune the merge (`--smooth_finger_sec`, `--smooth_wrist_sec`, `--min_conf`, `--max_gap_sec`, `--wrist_weight`) |

## How it works

```
video ─┬─ GVHMR : body pose + path through the world (SMPL-X), per person
       ├─ WiLoR : both hands (MANO), matched to the GVHMR wrists
       └─ merge : arms onto the 2D keypoints → SMPL-X body + wrists + fingers → outlier rejection → gap filling → smoothing
            → cleanup (Lissom Motion Refine: pops, jitter, foot lock; bone lengths and fingers kept)
            → floor from planted feet → 3D view → BVH → FBX (Blender)
```

**Falling and lying down.** GVHMR guesses the direction of gravity on every frame, and when someone falls the guess can
turn by ten degrees or more, so the body leans out of the floor. When the background of the video stands still, the
direction found while the person is upright is kept for the frames in which the body is down, and a body that lies still
is turned the smallest amount that lets it rest on the floor (`pipeline\level.py`). Standing and walking are not changed,
nor are videos with a moving camera or without upright frames. `run_all.py --level off` leaves it out.

**Arms onto the video.** GVHMR's arms are plausible but often some centimetres beside the ones in the picture. The merge
step turns the upper arms and forearms a little, and smoothly, onto the 2D keypoints (`pipeline\arm_fit.py`). Checked
against the hand detector, which has no part in it, the wrists of a 10 s test clip went from 3.9 / 4.3 cm (left / right)
off to 3.2 / 1.6 cm. How far an arm reaches towards the camera cannot be seen in one view and stays GVHMR's.
`stage_merge.py --no_arm_fit` leaves it out. An arm that is covered for a moment follows its movement before and after
(the 2D detector's confidence and whether a hand was found decide what counts as covered); in long or fast covered
stretches it can still be 20 cm or more off.

**Cleanup with Lissom Motion Refine.** When [Lissom Motion Refine](https://github.com/yesmannah/lissom-motion-refine)
is on this PC (its source folder or an unpacked release next to this program's folder, or picked under
Engine > Lissom Folder), *Clean Up (Lissom)* runs its numpy pipeline on the motion directly, with no FBX round trip:
the SMPL-X motion goes to Lissom's skeleton format (`pipeline\motion_format.py`) and back. Feet that stand stay
pinned, pops are repaired, arms the camera hardly saw follow the movement before and after (from the keypoints'
confidence), and jitter is filtered as strongly as the capture is noisy; the 3D view, the overlay, the
videos and the FBX / BVH all show the cleaned motion. Turning it off goes back to the merged motion.

The window program (PySide6 + OpenGL) is small; the AI runs in its own Python (`engine\env`) as a separate process,
started by the window.

## Run from source

```powershell
git clone https://github.com/yesmannah/Vivo-VideoMocap
cd Vivo-VideoMocap
.\"Setup Engine.bat"                                   # the engine, as above
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-app.txt
.venv\Scripts\python run.py                            # the window
```

Build the exe with `powershell -ExecutionPolicy Bypass -File build_exe.ps1`, and the release zip with
`tools\make_release.ps1`. The pytorch3d wheel the setup installs is built from the official source for
RTX 20 to 50 series GPUs (`third_party_build\build_pytorch3d_wheel.bat`).

## License

Vivo VideoMocap's own code is licensed under the [GNU General Public License v3.0](LICENSE).

The models it downloads and runs have their own licenses, all **non-commercial research only**: GVHMR
(Zhejiang University), WiLoR (CC BY-NC-ND 4.0), SMPL-X and MANO (Max Planck Institute for Intelligent Systems).
Details and the other components are in [THIRD_PARTY.md](THIRD_PARTY.md).
