"""Explicit, version-pinned model download with atomic publication."""

import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MAX_MODEL_BYTES = 15_000_000


def download_model(destination: Path) -> Path:
    destination = Path(destination)
    if destination.is_file():
        with destination.open("rb") as stream:
            data = stream.read(MAX_MODEL_BYTES + 1)
        if hashlib.sha256(data).hexdigest() == MODEL_SHA256:
            return destination
        raise RuntimeError(
            "An existing model has a different checksum. Choose a new --model path to keep it intact."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=".hand-model-", delete=False
            ) as output:
                temporary = Path(output.name)
                while chunk := response.read(64 * 1024):
                    size += len(chunk)
                    if size > MAX_MODEL_BYTES:
                        raise RuntimeError("Model download exceeds the size limit.")
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError(
                "Model checksum verification failed. The downloaded file was discarded."
            )
        os.replace(temporary, destination)
        return destination
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(
            "Unable to download the model. Check your connection or pass an existing --model file."
        ) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
