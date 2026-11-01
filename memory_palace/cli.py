"""Command-line setup that can show help without importing camera libraries."""

import argparse
import os
import sys
from pathlib import Path

from . import __version__


def model_path():
    return (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "memory-palace"
        / "hand_landmarker.task"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Explore a folder in 3D with a mouse or webcam gestures."
    )
    parser.add_argument("directory", nargs="?", type=Path, default=Path.cwd())
    parser.add_argument("--version", action="version", version="memory-palace " + __version__)
    parser.add_argument(
        "--mouse", action="store_true", help="Use mouse and keyboard; no webcam or model needed"
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index for gesture mode")
    parser.add_argument(
        "--model", type=Path, default=model_path(), help="Hand Landmarker task file"
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download the pinned Google Hand Landmarker model",
    )
    parser.add_argument(
        "--snapshot", type=Path, help="Render a PNG without opening a camera or window"
    )
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        parser.error("directory must be an existing folder")
    if args.snapshot and args.snapshot.suffix.lower() != ".png":
        parser.error("snapshot output must use the .png extension")
    if args.camera < 0:
        parser.error("camera must be a non-negative index")
    try:
        if args.download_model:
            from .model import download_model

            download_model(args.model)
            print(f"Model ready: {args.model}")
        if not args.mouse and not args.snapshot and not args.model.is_file():
            raise RuntimeError(
                "Hand model not found. Use --download-model once, pass --model, or start with --mouse."
            )
        from .core import App

        app = App(args.directory)
        if args.snapshot:
            import cv2

            from .render import render_frame

            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.snapshot), render_frame(app, mouse_mode=True)):
                raise RuntimeError("Unable to write the snapshot. Use a .png output path.")
            print(f"Snapshot written: {args.snapshot}")
        else:
            from .runtime import run

            run(app, mouse_mode=args.mouse, camera=args.camera, model=args.model)
    except (RuntimeError, OSError, ImportError) as error:
        print(f"memory-palace: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
