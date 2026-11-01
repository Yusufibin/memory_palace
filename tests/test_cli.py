import io

import cv2
import pytest

from memory_palace.cli import main
from memory_palace.core import App, H, W
from memory_palace.model import download_model
from memory_palace.render import render_frame


def test_help_without_loading_camera_libraries():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from memory_palace.cli import main; import sys;\ntry: main(['--help'])\nexcept SystemExit: pass\nassert 'mediapipe' not in sys.modules; assert 'cv2' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_snapshot_is_a_real_camera_free_image(tmp_path, monkeypatch):
    (tmp_path / "hello.txt").write_text("Hello")

    def forbidden(*args):
        raise AssertionError("camera or window opened")

    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    monkeypatch.setattr(cv2, "imshow", forbidden)
    output = tmp_path / "preview.png"
    assert main([str(tmp_path), "--snapshot", str(output)]) == 0
    image = cv2.imread(str(output))
    assert image.shape == (H, W, 3) and image.max() > 100
    app = App(tmp_path)
    assert render_frame(app, help_visible=True, mouse_mode=True).shape == (H, W, 3)


def test_missing_folder_and_model_errors_are_clear(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "missing"), "--mouse"])
    assert main([str(tmp_path), "--model", str(tmp_path / "missing.task")]) == 1
    assert "--download-model" in capsys.readouterr().err


def test_model_download_rejects_corruption_atomically(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: Response(b"invalid model"))
    path = tmp_path / "model.task"
    with pytest.raises(RuntimeError, match="checksum"):
        download_model(path)
    assert not path.exists() and list(tmp_path.iterdir()) == []
    path.write_bytes(b"existing custom model")
    with pytest.raises(RuntimeError, match="existing model"):
        download_model(path)
    assert path.read_bytes() == b"existing custom model"
