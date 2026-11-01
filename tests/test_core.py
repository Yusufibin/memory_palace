import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from memory_palace.core import (
    MAX_FILE_BYTES,
    App,
    GestureFilter,
    _build_nodes,
    _get_layout,
    make_cam,
    project,
)
from memory_palace.runtime import handle_key


def test_hidden_files_and_directory_first_order(tmp_path):
    (tmp_path / "visible.txt").write_text("hello")
    (tmp_path / ".hidden").write_text("hidden")
    (tmp_path / "folder").mkdir()
    nodes = _build_nodes(tmp_path, False)
    assert [node.path.name for node in nodes[1:]] == ["folder", "visible.txt"]
    assert any(node.path.name == ".hidden" for node in _build_nodes(tmp_path, True))


def test_layout_is_stable_across_python_hash_seeds(tmp_path):
    script = "import json; from pathlib import Path; from memory_palace.core import _get_layout; print(json.dumps([p.tolist() for p in _get_layout(Path('example'),2,3)]))"
    outputs = []
    for seed in ("1", "42"):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=dict(os.environ, PYTHONHASHSEED=seed),
        )
        outputs.append(json.loads(result.stdout))
    assert outputs[0] == outputs[1]
    assert len(_get_layout(tmp_path, 2, 3)) == 5


def test_text_read_is_bounded_preserves_indent_and_reports_truncation(tmp_path, monkeypatch):
    file = tmp_path / "large.py"
    file.write_bytes(b"    indented\n" + b"x" * (MAX_FILE_BYTES + 20))
    app = App(tmp_path)
    original = Path.open
    reads = []

    class Reader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size):
            reads.append(size)
            return self.stream.read(size)

    def open_file(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        return Reader(stream) if path == file else stream

    monkeypatch.setattr(Path, "open", open_file)
    app.open_file(file, 1)
    assert reads == [MAX_FILE_BYTES + 1]
    assert app.file_lines[0].startswith("    indented")
    assert app.file_truncated
    assert not app.file_error


def test_bom_binary_and_missing_files(tmp_path):
    text = tmp_path / "text.txt"
    text.write_bytes("Café".encode("utf-8-sig"))
    app = App(tmp_path)
    app.open_file(text, 1)
    assert app.file_lines == ["Café"]
    binary = tmp_path / "fake.txt"
    binary.write_bytes(b"\0binary")
    app.open_file(binary, 2)
    assert "binary" in app.file_error
    app.open_file(tmp_path / "missing.txt", 3)
    assert app.file_error


def test_navigation_selection_and_keyboard_controls(tmp_path):
    folder = tmp_path / "folder"
    folder.mkdir()
    text = folder / "notes.txt"
    text.write_text("\n".join(str(i) for i in range(100)))
    app = App(tmp_path)
    app.highlighted = next(node.node_id for node in app.nodes if node.path == folder)
    handle_key(app, 13, 1)
    assert app.cwd == folder
    app.open_file(text, 2)
    handle_key(app, 84, 3)
    assert app.file_scroll == 3
    handle_key(app, 8, 4)
    assert app.open_path is None
    handle_key(app, 8, 5)
    assert app.cwd == tmp_path
    handle_key(app, ord("."), 6)
    assert app.show_hidden
    before = app.yaw_tgt
    handle_key(app, 81, 7)
    assert app.yaw_tgt < before
    app.navigate_to(tmp_path / "missing", 8)
    assert app.cwd == tmp_path


def test_losing_hand_resets_filter_and_pending_hold(tmp_path):
    app = App(tmp_path)
    app.hold["PINCH"] = 1
    app.update(None, None, 10)
    assert app.hold == {} and app.gesture == "NONE"
    gesture = GestureFilter()
    for _ in range(5):
        gesture.update("PINCH")
    assert gesture.current == "PINCH"
    assert gesture.update(None) == "NONE"


def test_projection_rejects_points_behind_camera():
    assert project(np.array([0, 0, -100]), np.eye(4))[0] is None
    assert project(np.zeros(3), make_cam(0, 0, 760))[0] is not None


def test_failed_camera_is_released_without_opening_window(tmp_path, monkeypatch):
    import types

    from memory_palace import runtime

    mp = types.ModuleType("mediapipe")
    tasks = types.ModuleType("mediapipe.tasks")
    python = types.ModuleType("mediapipe.tasks.python")
    vision = types.ModuleType("mediapipe.tasks.python.vision")
    tasks.python = python
    python.vision = vision
    for name, module in [
        ("mediapipe", mp),
        ("mediapipe.tasks", tasks),
        ("mediapipe.tasks.python", python),
        ("mediapipe.tasks.python.vision", vision),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    capture = Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(runtime.cv2, "VideoCapture", lambda index: capture)
    monkeypatch.setattr(runtime.cv2, "destroyAllWindows", Mock())
    window = Mock()
    monkeypatch.setattr(runtime.cv2, "namedWindow", window)
    import pytest

    with pytest.raises(RuntimeError, match="Camera 0 is unavailable"):
        runtime.run(App(tmp_path), mouse_mode=False, camera=0, model=tmp_path / "model.task")
    capture.release.assert_called_once()
    window.assert_not_called()
