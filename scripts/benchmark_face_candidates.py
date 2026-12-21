"""Benchmark face models on the repository's local dataset, using CPU only."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_CACHE = ROOT / "temp" / "benchmark-cache"
os.environ["DEEPFACE_HOME"] = str(BENCHMARK_CACHE)
os.environ["TORCH_HOME"] = str(BENCHMARK_CACHE / "torch")
os.environ["XDG_CACHE_HOME"] = str(BENCHMARK_CACHE / "cache")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import cv2
import numpy as np
import requests

DATASET = ROOT / "dataset"
MODELS = ROOT / "models"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DETECTION_DEPLOYMENT = {
    "yunet": {"runtime": "OpenCV FaceDetectorYN + ONNX", "direct_opencv_or_onnx": True},
    "haar": {"runtime": "OpenCV CascadeClassifier", "direct_opencv_or_onnx": True},
    "mtcnn": {"runtime": "PyTorch CPU (facenet-pytorch)", "direct_opencv_or_onnx": False},
    "retinaface": {"runtime": "TensorFlow CPU (retina-face)", "direct_opencv_or_onnx": False},
}
RECOGNITION_DEPLOYMENT = {
    "sface": {"runtime": "OpenCV FaceRecognizerSF + ONNX", "direct_opencv_or_onnx": True},
    "facenet": {"runtime": "PyTorch CPU (facenet-pytorch)", "direct_opencv_or_onnx": False},
    "vgg-face": {"runtime": "DeepFace (backend selected by package)", "direct_opencv_or_onnx": False},
    "arcface": {"runtime": "DeepFace (backend selected by package)", "direct_opencv_or_onnx": False},
}
ANTISPOOF_DEPLOYMENT = {
    "v2": {"runtime": "ONNX Runtime CPU", "direct_opencv_or_onnx": True},
    "v1se": {"runtime": "ONNX Runtime CPU", "direct_opencv_or_onnx": True},
    "deeppix": {"runtime": "PyTorch CPU", "direct_opencv_or_onnx": False},
}


@dataclass(frozen=True)
class Sample:
    path: Path
    split: str
    identity: str | None
    group: str


@dataclass
class Face:
    bbox: list[float]
    landmarks: dict[str, list[float]] | None = None


def load_samples() -> list[Sample]:
    samples: list[Sample] = []
    for split in ("gallery", "probe_real", "probe_spoof"):
        folder = DATASET / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            group = path.stem.lower()
            if "kinh" in group or "glass" in group:
                group = "glasses"
            elif "nghieng" in group or "tilt" in group:
                group = "tilted"
            else:
                group = "all"
            identity = path.parent.name if split != "probe_spoof" else None
            if split == "probe_real" and path.parent.name.lower() == "unknown":
                identity = None
            samples.append(Sample(path, split, identity, group))
    if not samples:
        raise ValueError(f"Không có ảnh hợp lệ trong {DATASET}")
    if not any(sample.split == "gallery" for sample in samples):
        raise ValueError("Gallery đang trống.")
    if not any(sample.split == "probe_real" for sample in samples):
        raise ValueError("probe_real đang trống.")
    if not any(sample.split == "probe_spoof" for sample in samples):
        raise ValueError("probe_spoof đang trống.")
    return samples


def read_image(path: Path, max_side: int) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Không đọc được ảnh: {path}")
    height, width = image.shape[:2]
    largest_side = max(width, height)
    if max_side and largest_side > max_side:
        scale = max_side / largest_side
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


class Detector:
    def detect(self, image: np.ndarray) -> list[Face]:
        raise NotImplementedError


class YuNetDetector(Detector):
    def __init__(self) -> None:
        self.path = MODELS / "face_detection_yunet_2023mar.onnx"
        if not self.path.is_file():
            raise FileNotFoundError(f"Thiếu model YuNet: {self.path}")
        self.detector: Any | None = None

    def detect(self, image: np.ndarray) -> list[Face]:
        h, w = image.shape[:2]
        if self.detector is None:
            self.detector = cv2.FaceDetectorYN.create(
                str(self.path), "", (w, h), score_threshold=0.35,
                nms_threshold=0.3, top_k=5000,
            )
        else:
            self.detector.setInputSize((w, h))
        _, rows = self.detector.detect(image)
        if rows is None:
            return []
        return [
            Face(
                [float(row[0]), float(row[1]), float(row[0] + row[2]), float(row[1] + row[3])],
                {"yunet": [float(value) for value in row[4:14]]},
            )
            for row in rows
        ]


class HaarDetector(Detector):
    def __init__(self) -> None:
        cascade_type = getattr(cv2, "CascadeClassifier", None)
        if cascade_type is None:
            raise RuntimeError(
                "OpenCV build không có CascadeClassifier; cần OpenCV 4.x để chạy Haar."
            )
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.path = path
        self.classifier = cascade_type(str(path))
        if self.classifier.empty():
            raise RuntimeError(f"Không tải được Haar cascade: {path}")

    def detect(self, image: np.ndarray) -> list[Face]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = self.classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
        )
        return [
            Face([float(x), float(y), float(x + w), float(y + h)])
            for x, y, w, h in boxes
        ]


class MtcnnDetector(Detector):
    def __init__(self) -> None:
        try:
            import torch
            from facenet_pytorch import MTCNN
        except ImportError as exc:
            raise RuntimeError("MTCNN cần facenet-pytorch (và PyTorch CPU).") from exc
        self.device = torch.device("cpu")
        torch.set_num_threads(2)
        self.detector = MTCNN(keep_all=True, device=self.device)
        import facenet_pytorch

        model_dir = Path(facenet_pytorch.__file__).resolve().parent / "data"
        self.model_files = list(model_dir.glob("*.pt"))

    def detect(self, image: np.ndarray) -> list[Face]:
        boxes, _, points = self.detector.detect(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB), landmarks=True
        )
        if boxes is None:
            return []
        faces = []
        for index, box in enumerate(boxes):
            landmarks = None
            if points is not None:
                landmarks = {"mtcnn": [float(value) for value in points[index].reshape(-1)]}
            faces.append(Face([float(value) for value in box], landmarks))
        return faces


class RetinaFaceDetector(Detector):
    def __init__(self) -> None:
        try:
            from retinaface import RetinaFace
        except ImportError as exc:
            raise RuntimeError("RetinaFace cần package retina-face.") from exc
        self.retina_face = RetinaFace
        self.model_files: list[Path] = []

    def detect(self, image: np.ndarray) -> list[Face]:
        detected = self.retina_face.detect_faces(image)
        self.model_files = cached_model_files(
            BENCHMARK_CACHE / ".deepface" / "weights", ("retinaface",)
        )
        if not isinstance(detected, dict):
            return []
        faces = []
        for item in detected.values():
            x1, y1, x2, y2 = [float(value) for value in item["facial_area"]]
            landmarks = item.get("landmarks")
            points = None
            if landmarks:
                points = {
                    "retinaface": [
                        float(value)
                        for key in ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")
                        for value in landmarks[key]
                    ]
                }
            faces.append(Face([x1, y1, x2, y2], points))
        return faces


def detector_factory(name: str) -> Detector:
    factories = {
        "yunet": YuNetDetector,
        "haar": HaarDetector,
        "mtcnn": MtcnnDetector,
        "retinaface": RetinaFaceDetector,
    }
    return factories[name]()


def expanded_crop(image: np.ndarray, bbox: list[float], size: int = 160) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    face_w, face_h = x2 - x1, y2 - y1
    if face_w <= 0 or face_h <= 0:
        raise ValueError("Bounding box mặt không hợp lệ.")
    side = max(face_w, face_h) * 1.25
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
    right, bottom = min(w, int(cx + side / 2)), min(h, int(cy + side / 2))
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("Không crop được mặt.")
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


class Recognizer:
    model_files: list[Path]

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        raise NotImplementedError


class SFaceRecognizer(Recognizer):
    def __init__(self) -> None:
        self.path = MODELS / "face_recognition_sface_2021dec.onnx"
        if not self.path.is_file():
            raise FileNotFoundError(f"Thiếu model SFace: {self.path}")
        self.model_files = [self.path]
        self.recognizer = cv2.FaceRecognizerSF.create(str(self.path), "")

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        landmarks = face.landmarks.get("yunet") if face.landmarks else None
        if landmarks is not None and len(landmarks) == 10:
            x1, y1, x2, y2 = face.bbox
            row = np.asarray(
                [[x1, y1, x2 - x1, y2 - y1, *landmarks, 1.0]],
                dtype=np.float32,
            )
            crop = self.recognizer.alignCrop(image_bgr, row)
        else:
            crop = expanded_crop(image_bgr, face.bbox)
        feature = self.recognizer.feature(crop).reshape(-1)
        return normalize(feature)


class FaceNetRecognizer(Recognizer):
    def __init__(self) -> None:
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1
        except ImportError as exc:
            raise RuntimeError("FaceNet cần facenet-pytorch (và PyTorch CPU).") from exc
        self.torch = torch
        torch.set_num_threads(2)
        self.model = InceptionResnetV1(pretrained="vggface2").eval()
        self.model_files = cached_model_files(
            BENCHMARK_CACHE / "torch", ("20180402",)
        )

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        crop = expanded_crop(image_bgr, face.bbox)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = self.torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
        tensor = (tensor - 127.5) / 128.0
        with self.torch.inference_mode():
            output = self.model(tensor).cpu().numpy().reshape(-1)
        return normalize(output)


class DeepFaceRecognizer(Recognizer):
    def __init__(self, model_name: str) -> None:
        try:
            from deepface import DeepFace
        except ImportError as exc:
            raise RuntimeError(f"{model_name} cần package deepface.") from exc
        self.deepface = DeepFace
        self.model_name = model_name
        DeepFace.build_model(model_name)
        self.model_files = cached_model_files(
            BENCHMARK_CACHE / ".deepface" / "weights",
            ("vgg_face",) if model_name == "VGG-Face" else ("arcface",),
        )

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        crop = expanded_crop(image_bgr, face.bbox)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        representations = self.deepface.represent(
            img_path=rgb,
            model_name=self.model_name,
            detector_backend="skip",
            enforce_detection=False,
            normalization="base",
        )
        return normalize(np.asarray(representations[0]["embedding"], dtype=np.float32))


def normalize(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(embedding))
    if not np.isfinite(embedding).all() or norm <= 1e-12:
        raise ValueError("Embedding rỗng hoặc không hữu hạn.")
    return embedding / norm


def recognizer_factory(name: str) -> Recognizer:
    factories = {
        "sface": SFaceRecognizer,
        "facenet": FaceNetRecognizer,
        "vgg-face": lambda: DeepFaceRecognizer("VGG-Face"),
        "arcface": lambda: DeepFaceRecognizer("ArcFace"),
    }
    return factories[name]()


def cached_model_files(folder: Path, prefixes: tuple[str, ...]) -> list[Path]:
    if not folder.is_dir():
        return []
    return [
        path for path in folder.rglob("*")
        if path.is_file() and any(path.name.lower().startswith(prefix) for prefix in prefixes)
    ]


def model_size(paths: list[Path]) -> dict[str, Any]:
    unique_paths = list(dict.fromkeys(path for path in paths if path.is_file()))
    return {
        "files": [path.name for path in unique_paths],
        "total_mb": (
            round(sum(path.stat().st_size for path in unique_paths) / (1024 * 1024), 3)
            if unique_paths else None
        ),
    }


def timed_detect(detector: Detector, image: np.ndarray) -> tuple[list[Face], float]:
    started = time.perf_counter()
    faces = detector.detect(image)
    return faces, (time.perf_counter() - started) * 1000


def latency_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": float(np.percentile(values, 95)),
    }


def detection_report(
    samples: list[Sample],
    detector_name: str,
    detector: Detector,
    max_side: int,
) -> tuple[dict[str, Any], dict[Path, Face | None], dict[Path, float]]:
    faces_by_path: dict[Path, Face | None] = {}
    times_by_path: dict[Path, float] = {}
    durations: list[float] = []
    detector.detect(read_image(samples[0].path, max_side))
    for sample in samples:
        image = read_image(sample.path, max_side)
        faces, elapsed = timed_detect(detector, image)
        durations.append(elapsed)
        times_by_path[sample.path] = elapsed
        faces_by_path[sample.path] = max(
            faces,
            key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]),
            default=None,
        )

    grouped: dict[str, dict[str, int]] = {}
    for group in ("all", "tilted", "glasses"):
        group_samples = [sample for sample in samples if group == "all" or sample.group == group]
        if group_samples:
            hits = sum(faces_by_path[sample.path] is not None for sample in group_samples)
            grouped[group] = {
                "detected": hits,
                "images": len(group_samples),
                "face_detection_rate": hits / len(group_samples),
            }
    return {
        "status": "ok",
        "coverage_not_ground_truth_recall": grouped,
        "latency": latency_summary(durations),
        "model_size": model_size(
            getattr(detector, "model_files", [getattr(detector, "path", Path())])
        ),
        "deployment": DETECTION_DEPLOYMENT[detector_name],
        "cpu_only": True,
    }, faces_by_path, times_by_path


def recognition_report(
    samples: list[Sample],
    detector_faces: dict[Path, Face | None],
    detector_times: dict[Path, float],
    model_name: str,
    cosine_threshold: float,
    euclidean_threshold: float,
    max_side: int,
) -> dict[str, Any]:
    recognizer = recognizer_factory(model_name)
    gallery: dict[str, list[np.ndarray]] = {}
    probes = [sample for sample in samples if sample.split == "probe_real"]
    durations: list[float] = []
    probe_pipeline_durations: list[float] = []
    embed_cache: dict[Path, np.ndarray | None] = {}
    warmup_sample = next(
        (
            sample for sample in samples
            if sample.split in ("gallery", "probe_real")
            and detector_faces.get(sample.path) is not None
        ),
        None,
    )
    if warmup_sample is not None:
        recognizer.embed(
            read_image(warmup_sample.path, max_side),
            detector_faces[warmup_sample.path],
        )
    for sample in samples:
        if sample.split not in ("gallery", "probe_real"):
            continue
        face = detector_faces.get(sample.path)
        if face is None:
            embed_cache[sample.path] = None
            if sample.split == "probe_real":
                probe_pipeline_durations.append(detector_times.get(sample.path, 0.0))
            continue
        image = read_image(sample.path, max_side)
        started = time.perf_counter()
        embedding = recognizer.embed(image, face)
        durations.append((time.perf_counter() - started) * 1000)
        embed_cache[sample.path] = embedding
        if sample.split == "probe_real":
            probe_pipeline_durations.append(
                detector_times.get(sample.path, 0.0) + durations[-1]
            )
        if sample.split == "gallery" and sample.identity is not None:
            gallery.setdefault(sample.identity, []).append(embedding)

    gallery_vectors = {
        identity: np.mean(vectors, axis=0)
        for identity, vectors in gallery.items()
        if vectors
    }
    if not gallery_vectors:
        raise RuntimeError("Không trích được embedding từ gallery.")

    metric_results: dict[str, dict[str, Any]] = {}
    for metric in ("cosine", "euclidean"):
        correct = false_accepts = false_rejects = misidentified = 0
        known = unknown = 0
        threshold = cosine_threshold if metric == "cosine" else euclidean_threshold
        for sample in probes:
            is_unknown = sample.identity is None
            if is_unknown:
                unknown += 1
            else:
                known += 1
            embedding = embed_cache.get(sample.path)
            if embedding is None:
                predicted = None
            else:
                scores = {}
                for identity, gallery_embedding in gallery_vectors.items():
                    if metric == "cosine":
                        scores[identity] = float(np.dot(embedding, normalize(gallery_embedding)))
                    else:
                        scores[identity] = float(
                            np.linalg.norm(embedding - normalize(gallery_embedding))
                        )
                if metric == "cosine":
                    predicted_id = max(scores, key=scores.get)
                    accepted = scores[predicted_id] >= threshold
                else:
                    predicted_id = min(scores, key=scores.get)
                    accepted = scores[predicted_id] <= threshold
                predicted = predicted_id if accepted else None

            if is_unknown:
                if predicted is None:
                    correct += 1
                else:
                    false_accepts += 1
            elif predicted is None:
                false_rejects += 1
            elif predicted == sample.identity:
                correct += 1
            else:
                misidentified += 1

        total = known + unknown
        metric_results[metric] = {
            "threshold": threshold,
            "accuracy": correct / total if total else None,
            "FAR": false_accepts / unknown if unknown else None,
            "FRR": false_rejects / known if known else None,
            "known_misidentification_rate": misidentified / known if known else None,
            "correct": correct,
            "total_probe_images": total,
            "known": known,
            "unknown": unknown,
        }

    return {
        "status": "ok",
        "gallery_identities": len(gallery_vectors),
        "recognition_metrics": metric_results,
        "embedding_latency": latency_summary(durations),
        "pipeline_latency_per_probe_frame": latency_summary(probe_pipeline_durations),
        "model_size": model_size(getattr(recognizer, "model_files", [])),
        "deployment": RECOGNITION_DEPLOYMENT[model_name],
        "cpu_only": True,
    }


def antispoof_report(
    samples: list[Sample],
    faces: dict[Path, Face | None],
    detector_times: dict[Path, float],
    model_name: str,
    threshold: float,
    max_side: int,
) -> dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from scripts import antispoof_dataset_benchmark as benchmark

        cache = BENCHMARK_CACHE / "antispoof"
        if model_name == "v2":
            model_path = MODELS / "antispoof_minifasnet.onnx"
            runner = benchmark.MiniFASRunner("v2", model_path, crop_scale=2.7)
        elif model_name == "v1se":
            model_path = benchmark.download_verified(
                benchmark.V1SE_URL,
                cache / "MiniFASNetV1SE.onnx",
                benchmark.V1SE_SHA256,
            )
            runner = benchmark.MiniFASRunner("v1se", model_path, crop_scale=4.0)
        else:
            model_path = benchmark.download_verified(
                benchmark.DEEPIX_URL,
                cache / "DeepPixWeights.hdf5",
                benchmark.DEEPIX_SHA256,
            )
            runner = benchmark.DeepPixRunner(model_path)
    except (
        ImportError, RuntimeError, FileNotFoundError, OSError, ValueError,
        requests.RequestException, URLError,
    ) as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "deployment": ANTISPOOF_DEPLOYMENT[model_name],
            "cpu_only": True,
        }

    live_samples = [sample for sample in samples if sample.split == "probe_real"]
    spoof_samples = [sample for sample in samples if sample.split == "probe_spoof"]
    scores: dict[str, list[float]] = {"live": [], "spoof": []}
    durations: list[float] = []
    pipeline_durations: list[float] = []
    for label, chosen in (("live", live_samples), ("spoof", spoof_samples)):
        for sample in chosen:
            face = faces.get(sample.path)
            image = read_image(sample.path, max_side)
            if face is None and model_name != "deeppix":
                scores[label].append(0.0)
                pipeline_durations.append(detector_times.get(sample.path, 0.0))
                continue
            started = time.perf_counter()
            if model_name == "deeppix":
                score, _, inference_ms = runner.predict(image)
                if inference_ms is None:
                    elapsed = (time.perf_counter() - started) * 1000
                else:
                    elapsed = inference_ms
            else:
                score, _, inference_ms = runner.predict(image, face.bbox if face else None)
                elapsed = inference_ms or (time.perf_counter() - started) * 1000
            scores[label].append(float(score))
            durations.append(float(elapsed))
            pipeline_durations.append(
                detector_times.get(sample.path, 0.0)
                + (time.perf_counter() - started) * 1000
            )

    if not scores["live"] or not scores["spoof"]:
        raise ValueError("Cần ít nhất một ảnh probe_real và probe_spoof.")
    apcer = sum(score >= threshold for score in scores["spoof"]) / len(scores["spoof"])
    bpcer = sum(score < threshold for score in scores["live"]) / len(scores["live"])
    model_files = [model_path] if model_path.is_file() else []
    return {
        "status": "ok",
        "threshold_real_score": threshold,
        "APCER": apcer,
        "BPCER": bpcer,
        "ACER": (apcer + bpcer) / 2,
        "live_images": len(scores["live"]),
        "spoof_images": len(scores["spoof"]),
        "model_latency": latency_summary(durations),
        "pipeline_latency_per_probe_frame": latency_summary(pipeline_durations),
        "model_size": model_size(model_files),
        "deployment": ANTISPOOF_DEPLOYMENT[model_name],
        "cpu_only": True,
    }


def model_status(factory: Any, name: str) -> tuple[Any | None, str | None]:
    try:
        return factory(name), None
    except (ImportError, RuntimeError, FileNotFoundError, AttributeError, cv2.error) as exc:
        return None, str(exc)


def evaluate_recognition_and_antispoof(
    samples: list[Sample],
    detector_name: str,
    faces: dict[Path, Face | None] | None,
    times: dict[Path, float] | None,
    args: Any,
    result: dict[str, Any],
) -> None:
    if faces is None or times is None:
        for name in args.recognition:
            result["recognition"][name] = {
                "status": "unavailable",
                "reason": f"Detector {detector_name} không chạy được.",
                "deployment": RECOGNITION_DEPLOYMENT[name],
                "cpu_only": True,
            }
        for name in args.antispoof:
            result["anti_spoof"][name] = {
                "status": "unavailable",
                "reason": f"Detector {detector_name} không chạy được.",
                "deployment": ANTISPOOF_DEPLOYMENT[name],
                "cpu_only": True,
            }
        return

    for name in args.recognition:
        try:
            result["recognition"][name] = recognition_report(
                samples, faces, times, name,
                args.cosine_threshold, args.euclidean_threshold,
                args.max_side,
            )
        except (
            ImportError, RuntimeError, FileNotFoundError,
            OSError, ValueError, requests.RequestException, URLError, cv2.error,
        ) as exc:
            result["recognition"][name] = {
                "status": "unavailable",
                "reason": str(exc),
                "deployment": RECOGNITION_DEPLOYMENT[name],
                "cpu_only": True,
            }

    for name in args.antispoof:
        result["anti_spoof"][name] = antispoof_report(
            samples, faces, times, name,
            args.antispoof_threshold, args.max_side,
        )


def main(default_section: str = "all") -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=("all", "detection", "recognition", "anti-spoof"),
        default=default_section,
        help="Benchmark section to run.",
    )
    parser.add_argument(
        "--detection", nargs="+",
        choices=("yunet", "haar", "mtcnn", "retinaface"),
        default=None,
        help="Detectors to compare. MTCNN and RetinaFace need optional packages.",
    )
    parser.add_argument(
        "--recognition", nargs="+",
        choices=("sface", "facenet", "vgg-face", "arcface"),
        default=None,
        help="Recognizers to compare; optional weights may download on first run.",
    )
    parser.add_argument(
        "--antispoof", nargs="+", choices=("v2", "v1se", "deeppix"),
        default=None,
        help="Anti-spoof models to compare; optional weights may download on first run.",
    )
    parser.add_argument(
        "--recognition-detector", choices=("yunet", "haar", "mtcnn", "retinaface"),
        default="yunet",
        help="Fix one detector for every recognizer and anti-spoof model.",
    )
    parser.add_argument("--cosine-threshold", type=float, default=0.363)
    parser.add_argument("--euclidean-threshold", type=float, default=1.128)
    parser.add_argument("--antispoof-threshold", type=float, default=0.5)
    parser.add_argument(
        "--max-side", type=int, default=1280,
        help="Resize all dataset images uniformly to this maximum side; 0 keeps original size.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.max_side < 0:
        parser.error("--max-side must be zero or a positive integer")

    defaults = {
        "all": (["yunet", "haar"], ["sface"], ["v2"]),
        "detection": (
            ["yunet", "haar", "mtcnn", "retinaface"], [], []
        ),
        "recognition": (
            [], ["sface", "facenet", "vgg-face", "arcface"], []
        ),
        "anti-spoof": ([], [], ["v2", "v1se", "deeppix"]),
    }
    default_detection, default_recognition, default_antispoof = defaults[args.section]
    args.detection = args.detection or default_detection
    args.recognition = args.recognition or default_recognition
    args.antispoof = args.antispoof or default_antispoof
    default_outputs = {
        "all": "face_candidate_benchmark.json",
        "detection": "face_detection_benchmark.json",
        "recognition": "face_recognition_benchmark.json",
        "anti-spoof": "face_antispoof_benchmark.json",
    }
    args.output = args.output or Path(default_outputs[args.section])

    samples = load_samples()
    result: dict[str, Any] = {
        "dataset": str(DATASET),
        "protocol": {
            "section": args.section,
            "cpu_only": True,
            "cpu_model": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
            "max_input_side_px": args.max_side or None,
            "recognition_and_antispoof_detector": args.recognition_detector,
            "recognition_thresholds": {
                "cosine_similarity_min": args.cosine_threshold,
                "normalized_euclidean_distance_max": args.euclidean_threshold,
            },
            "anti_spoof_live_score_min": args.antispoof_threshold,
            "detection_metric_note": (
                "Tỷ lệ detect trên ảnh dự kiến có mặt; dataset không có ground-truth "
                "bbox nên không tính được recall, precision hoặc IoU."
            ),
            "image_count": len(samples),
            "images_are_not_copied_to_output": True,
        },
        "detection": {},
        "recognition": {},
        "anti_spoof": {},
    }

    detection_faces: dict[str, dict[Path, Face | None]] = {}
    detection_times: dict[str, dict[Path, float]] = {}
    if args.section == "detection":
        names = set(args.detection)
        detector_order = [
            name for name in ("yunet", "haar", "mtcnn", "retinaface")
            if name in names
        ]
    elif args.section == "all":
        names = set(args.detection + [args.recognition_detector])
        detector_order = [args.recognition_detector]
        detector_order.extend(
            name for name in ("yunet", "haar", "mtcnn", "retinaface")
            if name in names and name not in detector_order
        )
    else:
        detector_order = [args.recognition_detector]

    report_detection = args.section in ("all", "detection")
    report_other = args.section in ("all", "recognition", "anti-spoof")
    for name in detector_order:
        detector, error = model_status(lambda selected: detector_factory(selected), name)
        if detector is None:
            if report_detection:
                result["detection"][name] = {
                    "status": "unavailable",
                    "reason": error,
                    "deployment": DETECTION_DEPLOYMENT[name],
                    "cpu_only": True,
                }
            if report_other and name == args.recognition_detector:
                evaluate_recognition_and_antispoof(
                    samples, name, None, None, args, result
                )
            continue
        try:
            report, faces, times = detection_report(
                samples, name, detector, args.max_side
            )
            if report_detection:
                result["detection"][name] = report
            detection_faces[name] = faces
            detection_times[name] = times
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            if report_detection:
                result["detection"][name] = {
                    "status": "failed",
                    "reason": str(exc),
                    "deployment": DETECTION_DEPLOYMENT[name],
                    "cpu_only": True,
                }
        del detector
        gc.collect()
        if report_other and name == args.recognition_detector:
            evaluate_recognition_and_antispoof(
                samples,
                name,
                detection_faces.get(name),
                detection_times.get(name),
                args,
                result,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, report in result["detection"].items():
        status = report["status"]
        rate = report.get("coverage_not_ground_truth_recall", {}).get("all", {}).get(
            "face_detection_rate"
        )
        print(f"Detection {name}: {status}; coverage={rate}")
    for name, report in result["recognition"].items():
        print(f"Recognition {name}: {report['status']}")
    for name, report in result["anti_spoof"].items():
        print(f"Anti-spoof {name}: {report['status']}")
    print(f"Aggregate results (no images or embeddings): {args.output.resolve()}")


if __name__ == "__main__":
    main()
