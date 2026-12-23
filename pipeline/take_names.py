"""Which take folder a video belongs to. Used by run_all.py and by the app; standard library and NumPy only.

A take is named after the video file. Phones and cameras reuse file names, so a folder of that name may hold another
video: that one is kept, and the new video gets <name>_2, <name>_3, ...
"""
import json
from pathlib import Path

SOURCE_FILE = "source_video.json"  # in the take folder: the video it was made from


def remember_source(folder, video) -> None:
    folder, video = Path(folder), Path(video)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SOURCE_FILE).write_text(json.dumps({"path": str(video), "size": video.stat().st_size}), encoding="utf-8")


def _take_frames(folder: Path):
    import numpy as np

    for name, key in (("vivo_scene.npz", "num_frames"), ("track.npz", "present")):
        try:
            with np.load(folder / name) as data:
                return int(data[key]) if key == "num_frames" else len(data[key])
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return None


def same_video(folder, video, frames=None) -> bool:
    """Whether the take folder was made from this video. The file may have been moved or be opened over the network, so
    its size counts, not its path. Takes from before SOURCE_FILE existed are told apart by their number of frames."""
    folder = Path(folder)
    try:
        return json.loads((folder / SOURCE_FILE).read_text(encoding="utf-8"))["size"] == Path(video).stat().st_size
    except (OSError, ValueError, KeyError, TypeError):
        pass
    count = _take_frames(folder)
    return not frames or count is None or abs(count - frames) <= max(5, 0.02 * count)


def take_name(outputs, video, frames=None) -> str:
    stem, number = Path(video).stem, 1
    while True:
        name = stem if number == 1 else f"{stem}_{number}"
        folder = Path(outputs) / name
        if not folder.exists() or same_video(folder, video, frames):
            return name
        number += 1
