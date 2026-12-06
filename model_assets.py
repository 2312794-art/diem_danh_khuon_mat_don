"""Download and verify ONNX assets from their upstream repositories."""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from pathlib import Path
from urllib.request import Request, urlopen


MODEL_ASSETS = {
    "antispoof": (
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/"
        "MiniFASNetV2.onnx",
        "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
    ),
    "yunet": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/refs/heads/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "sface": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/refs/heads/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}
_MODEL_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_and_verify_model(model_path: Path, model_name: str) -> Path:
    """Return a checksum-verified model, downloading it atomically if needed."""
    if model_name not in MODEL_ASSETS:
        raise ValueError(f"Model chưa được cấu hình: {model_name}")
    model_url, expected_sha256 = MODEL_ASSETS[model_name]
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and _sha256(model_path) == expected_sha256:
        return model_path

    temp_path = None
    try:
        request = Request(
            model_url,
            headers={"User-Agent": "FaceAttendance/1.0", "Accept": "application/octet-stream"},
        )
        with urlopen(request, timeout=30) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f"{model_name}_", suffix=".download",
                dir=model_path.parent, delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                digest = hashlib.sha256()
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    temp_file.write(chunk)
                    digest.update(chunk)
                temp_file.flush()
                os.fsync(temp_file.fileno())

        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 của model {model_name} không khớp")
        os.replace(temp_path, model_path)
        temp_path = None
        return model_path
    except Exception as exc:
        raise RuntimeError(f"Không thể tải model {model_name} vào {model_path}: {exc}") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def ensure_model(model_path: Path, model_name: str) -> Path:
    """Serialize model checks/downloads so startup and camera cannot race."""
    with _MODEL_LOCK:
        return _download_and_verify_model(model_path, model_name)


def ensure_antispoof_model(model_path: Path) -> Path:
    return ensure_model(model_path, "antispoof")


def ensure_yunet_model(model_path: Path) -> Path:
    return ensure_model(model_path, "yunet")


def ensure_sface_model(model_path: Path) -> Path:
    return ensure_model(model_path, "sface")
