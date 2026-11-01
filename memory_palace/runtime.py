"""Desktop loop. Camera resources are opened only in gesture mode."""

import os
import sys
import threading
import time

import cv2

from .core import GRAPH_W, App, H, W, _raw_gesture, find_best_node
from .render import render_frame

WINDOW = "Memory Palace"


def handle_key(app, key, now):
    if key in (13, 10):
        app.select(now)
    elif key in (8, 127):
        app.go_back(now)
    elif key == ord("."):
        app._toggle_hidden(now)
    elif key in (81, 2424832, 65361):
        app.yaw_tgt -= 0.12
    elif key in (83, 2555904, 65363):
        app.yaw_tgt += 0.12
    elif key in (82, 2490368, 65362):
        if app.open_path:
            app.file_scroll = max(0, app.file_scroll - 3)
        else:
            app.pitch_tgt -= 0.08
    elif key in (84, 2621440, 65364):
        if app.open_path:
            app.file_scroll = min(max(0, len(app.file_lines) - app.LINES_VIS), app.file_scroll + 3)
        else:
            app.pitch_tgt += 0.08


def run(app: App, *, mouse_mode: bool, camera: int, model):
    detector = capture = None
    latest = [None, 0.0]
    lock = threading.Lock()
    try:
        if not mouse_mode:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision
            except ImportError:
                raise RuntimeError(
                    "Gesture mode needs MediaPipe. Install '.[gestures]' with a supported Python version, or use --mouse."
                ) from None
            capture = cv2.VideoCapture(camera)
            if not capture.isOpened():
                raise RuntimeError(
                    f"Camera {camera} is unavailable. Check permissions or use --mouse."
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, W)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            def callback(result, _image, _timestamp):
                with lock:
                    latest[:] = [result, time.perf_counter()]

            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                result_callback=callback,
            )
            detector = vision.HandLandmarker.create_from_options(options)
        if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            raise RuntimeError(
                "No graphical session detected. Use --snapshot for a headless preview."
            )
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

        def mouse(event, x, y, flags, _parameter):
            if x < GRAPH_W:
                app.cx, app.cy = x / GRAPH_W, y / H
                app.highlighted = find_best_node(app.nodes, app.cam(), app.cx, app.cy)
            if event == cv2.EVENT_LBUTTONDBLCLK and x < GRAPH_W:
                app.select(time.perf_counter())
            elif event == cv2.EVENT_MOUSEWHEEL:
                delta = flags >> 16
                if delta > 32767:
                    delta -= 65536
                direction = 1 if delta > 0 else -1
                if app.open_path:
                    app.file_scroll = max(
                        0,
                        min(
                            max(0, len(app.file_lines) - app.LINES_VIS),
                            app.file_scroll - 3 * direction,
                        ),
                    )
                else:
                    app.dist_tgt = max(350, min(1600, app.dist_tgt - 50 * direction))

        cv2.setMouseCallback(WINDOW, mouse)
        previous = time.perf_counter()
        frame_number = 0
        help_visible = False
        while True:
            now = time.perf_counter()
            frame = None
            if capture is not None:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        "The camera stopped delivering frames. Reconnect it or use --mouse."
                    )
                frame = cv2.flip(frame, 1)
                frame_number += 1
                if frame_number % 2 == 0:
                    detector.detect_async(
                        mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                        ),
                        int(now * 1000),
                    )
                with lock:
                    result, received = latest
                landmarks = (
                    result.hand_landmarks[0]
                    if result and result.hand_landmarks and now - received < 0.4
                    else None
                )
                app.update(landmarks, _raw_gesture(landmarks) if landmarks else None, now)
            app.tick(min(now - previous, 0.05))
            previous = now
            app.highlighted = find_best_node(app.nodes, app.cam(), app.cx, app.cy)
            cv2.imshow(WINDOW, render_frame(app, frame, help_visible, mouse_mode))
            key = cv2.waitKeyEx(16)
            if (
                key in (ord("q"), ord("Q"), 27)
                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
            if key in (ord("h"), ord("H")):
                help_visible = not help_visible
            else:
                handle_key(app, key, now)
    except cv2.error as error:
        raise RuntimeError(
            "OpenCV could not open the camera, model or display. Check your graphical session and use --snapshot for a headless preview."
        ) from error
    finally:
        if detector is not None:
            detector.close()
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()
