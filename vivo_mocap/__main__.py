"""Entry point.

  python -m vivo_mocap                     open the window
  python -m vivo_mocap VIDEO_OR_TAKE       open the window with a video or a take folder loaded
  python -m vivo_mocap --screenshot PNG X  (testing) open X, save a picture of the window and quit
"""
import sys


def main() -> int:
    arguments = sys.argv[1:]
    screenshot = None
    if "--screenshot" in arguments:
        at = arguments.index("--screenshot")
        screenshot = arguments[at + 1]
        del arguments[at : at + 2]
    from .app import run

    return run(arguments, screenshot)


if __name__ == "__main__":
    sys.exit(main())
