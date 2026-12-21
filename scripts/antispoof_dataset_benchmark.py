"""Run a small, labeled CelebA-Spoof benchmark without saving source images."""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import random
import statistics
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from desktop.edge_ai import (  # noqa: E402
    ANTISPOOF_PATH,
    _antispoof_crop,
    detect_largest_face,
)
from model_assets import ensure_antispoof_model  # noqa: E402


DATASET = "Ar4ikov/celebA_spoof"
ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE_OFFSETS = {
    "valid": [0, 10000, 20000, 30000, 40000],
    "test": [0, 10000, 20000, 30000, 40000, 50000],
}
V1SE_URL = (
    "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/"
    "MiniFASNetV1SE.onnx"
)
V1SE_SHA256 = "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676"
DEEPIX_URL = (
    "https://raw.githubusercontent.com/Cmion/deeppixbis/"
    "82de517536b4e059492fe0621fe1fb1d3a2e6a22/DeepPixWeights.hdf5"
)
DEEPIX_SHA256 = "082681895fd8f6036d95883cc3e5407b5874d6e95d014f487b08e3e227b7ee82"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url: str, destination: Path, expected_sha256: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == expected_sha256:
        return destination

    digest = hashlib.sha256()
    temp_path = destination.with_suffix(destination.suffix + ".download")
    request = Request(url, headers={"User-Agent": "FaceAttendance-Pilot/1.0"})
    try:
        with urlopen(request, timeout=60) as response, temp_path.open("wb") as target:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {destination.name}")
        temp_path.replace(destination)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return destination


def fetch_entries(split: str, samples_per_class: int, seed: int) -> list[dict[str, Any]]:
    candidates: dict[str, list[dict[str, Any]]] = {"live": [], "spoof": []}
    for offset in PAGE_OFFSETS[split]:
        response = requests.get(
            ROWS_API,
            params={
                "dataset": DATASET,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": 100,
            },
            timeout=60,
        )
        response.raise_for_status()
        for entry in response.json()["rows"]:
            label = entry["row"].get("Class")
            if label in candidates:
                candidates[label].append(entry)
        time.sleep(0.35)

    for label, rows in candidates.items():
        if len(rows) < samples_per_class:
            raise RuntimeError(
                f"Only {len(rows)} {label} candidates in {split}; "
                f"need {samples_per_class}."
            )

    split_seed = seed if split == "valid" else seed + 1
    rng = random.Random(split_seed)
    selected = [
        entry
        for label in ("live", "spoof")
        for entry in rng.sample(candidates[label], samples_per_class)
    ]
    return selected


def download_image(entry: dict[str, Any]) -> np.ndarray:
    response = requests.get(entry["row"]["Filepath"]["src"], timeout=60)
    response.raise_for_status()
    image = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Could not decode dataset row {entry.get('row_idx')}")
    return image


def iter_downloaded_images(
    entries: list[dict[str, Any]],
    max_prefetch: int = 2,
) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    entry_iterator = iter(entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_prefetch) as pool:
        pending: dict[concurrent.futures.Future[np.ndarray], dict[str, Any]] = {}
        for _ in range(max_prefetch):
            entry = next(entry_iterator, None)
            if entry is None:
                break
            pending[pool.submit(download_image, entry)] = entry

        while pending:
            future = next(concurrent.futures.as_completed(pending))
            entry = pending.pop(future)
            image = future.result()
            next_entry = next(entry_iterator, None)
            if next_entry is not None:
                pending[pool.submit(download_image, next_entry)] = next_entry
            yield entry, image


class MiniFASRunner:
    def __init__(self, name: str, model_path: Path, crop_scale: float) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.name = name
        self.crop_scale = crop_scale
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.session.run(
            None,
            {self.input_name: np.zeros((1, 3, 80, 80), dtype=np.float32)},
        )

    def predict(
        self, image_bgr: np.ndarray, bbox: list[float] | None
    ) -> tuple[float, float | None, float | None]:
        if bbox is None:
            return 0.0, None, None

        started = time.perf_counter()
        crop = _antispoof_crop(image_bgr, bbox, scale=self.crop_scale)
        tensor = crop.astype(np.float32).transpose(2, 0, 1)[np.newaxis, ...]
        preprocessing_ms = (time.perf_counter() - started) * 1000

        durations = []
        score = None
        for _ in range(5):
            started = time.perf_counter()
            logits = np.asarray(
                self.session.run(None, {self.input_name: tensor})[0],
                dtype=np.float32,
            ).reshape(1, -1)
            durations.append((time.perf_counter() - started) * 1000)
            logits -= np.max(logits, axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= np.sum(probabilities, axis=1, keepdims=True)
            if score is None:
                score = float(probabilities[0, 1])
        return score, preprocessing_ms, statistics.median(durations)


class DeepPixRunner:
    def __init__(self, checkpoint: Path) -> None:
        try:
            import torch
            from facenet_pytorch import MTCNN
            from torch import nn
            from torchvision import transforms
            from torchvision.models import densenet121
        except ImportError as exc:
            raise RuntimeError(
                "DeepPixBiS needs torch, torchvision, and facenet-pytorch. "
                "Install these in the selected Python environment, or run "
                "--models v2 v1se."
            ) from exc

        class DeepPix(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                features = densenet121(weights=None).features
                for name in (
                    "conv0",
                    "norm0",
                    "relu0",
                    "pool0",
                    "denseblock1",
                    "transition1",
                    "denseblock2",
                    "transition2",
                ):
                    setattr(self, name, getattr(features, name))
                self.conv1x1 = nn.Conv2d(256, 1, kernel_size=1, stride=1)
                self.sigmoid1 = nn.Sigmoid()
                self.linear1 = nn.Linear(196, 1)
                self.sigmoid2 = nn.Sigmoid()

            def forward(self, image: Any) -> tuple[Any, Any]:
                for name in (
                    "conv0",
                    "norm0",
                    "relu0",
                    "pool0",
                    "denseblock1",
                    "transition1",
                    "denseblock2",
                    "transition2",
                    "conv1x1",
                ):
                    image = getattr(self, name)(image)
                pixel_map = self.sigmoid1(image)
                class_score = self.sigmoid2(self.linear1(pixel_map.view(image.shape[0], -1)))
                return class_score, pixel_map

        self.torch = torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        self.model = DeepPix()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.detector = MTCNN(margin=14, image_size=160, device=torch.device("cpu"))
        self.preprocess = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        with torch.inference_mode():
            self.model(torch.zeros(1, 3, 224, 224))

    def predict(
        self, image_bgr: np.ndarray
    ) -> tuple[float, float | None, float | None]:
        from PIL import Image

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        started = time.perf_counter()
        retry_smaller = False
        try:
            with self.torch.inference_mode():
                face = self.detector(Image.fromarray(image_rgb))
        except RuntimeError as exc:
            if "not enough memory" not in str(exc).lower():
                raise
            retry_smaller = True
        if retry_smaller:
            gc.collect()
            height, width = image_rgb.shape[:2]
            scale = min(0.5, 1024 / max(height, width))
            resized = cv2.resize(
                image_rgb,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            with self.torch.inference_mode():
                face = self.detector(Image.fromarray(resized))
        if face is None:
            return 0.0, (time.perf_counter() - started) * 1000, None
        tensor = self.preprocess(face).unsqueeze(0)
        preprocessing_ms = (time.perf_counter() - started) * 1000

        durations = []
        score = None
        with self.torch.inference_mode():
            for _ in range(5):
                started = time.perf_counter()
                _, pixel_map = self.model(tensor)
                durations.append((time.perf_counter() - started) * 1000)
                if score is None:
                    score = float(pixel_map.mean().item())
        return score, preprocessing_ms, statistics.median(durations)


def evaluate_split(
    split: str,
    entries: list[dict[str, Any]],
    runners: dict[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for entry, image in iter_downloaded_images(entries):
        face = detect_largest_face(image)
        bbox = face["bbox"] if face is not None else None
        record: dict[str, Any] = {
            "row_idx": entry.get("row_idx"),
            "label": entry["row"]["Class"],
            "scores": {},
            "preprocessing_ms": {},
            "model_latency_ms": {},
        }
        for name, runner in runners.items():
            if name == "deeppix":
                score, preprocessing_ms, inference_ms = runner.predict(image)
            else:
                score, preprocessing_ms, inference_ms = runner.predict(image, bbox)
            record["scores"][name] = score
            record["preprocessing_ms"][name] = preprocessing_ms
            record["model_latency_ms"][name] = inference_ms
        records.append(record)
        print(f"\r{split}: {len(records)}/{len(entries)}", end="", flush=True)
    print()
    records.sort(key=lambda item: item["row_idx"])
    return records


def metrics(records: list[dict[str, Any]], model: str, threshold: float) -> dict[str, Any]:
    live = [r for r in records if r["label"] == "live"]
    spoof = [r for r in records if r["label"] == "spoof"]
    apcer = sum(r["scores"][model] >= threshold for r in spoof) / len(spoof)
    bpcer = sum(r["scores"][model] < threshold for r in live) / len(live)
    return {
        "threshold": threshold,
        "APCER": apcer,
        "BPCER": bpcer,
        "ACER": (apcer + bpcer) / 2,
        "n_live": len(live),
        "n_spoof": len(spoof),
    }


def calibrated_threshold(records: list[dict[str, Any]], model: str) -> float:
    scores = sorted({record["scores"][model] for record in records})
    candidates = [0.0, 0.5, 1.0]
    candidates.extend((left + right) / 2 for left, right in zip(scores, scores[1:]))
    return min(
        candidates,
        key=lambda threshold: (
            metrics(records, model, threshold)["ACER"],
            abs(threshold - 0.5),
            threshold,
        ),
    )


def latency_summary(records: list[dict[str, Any]], field: str, model: str) -> dict[str, float] | None:
    values = [
        record[field][model]
        for record in records
        if record[field][model] is not None
    ]
    if not values:
        return None
    return {
        "median": float(statistics.median(values)),
        "p95": float(np.percentile(values, 95)),
        "mean": float(statistics.mean(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("v2", "v1se", "deeppix"),
        default=["v2"],
        help="Models to run. DeepPixBiS needs optional PyTorch dependencies.",
    )
    parser.add_argument("--samples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, default=Path("antispoof_benchmark_results.json"))
    args = parser.parse_args()
    if not 1 <= args.samples_per_class <= 100:
        parser.error("--samples-per-class must be between 1 and 100")

    cache_dir = PROJECT_ROOT / "temp" / "benchmark-cache" / "antispoof"
    runners: dict[str, Any] = {}
    if "v2" in args.models:
        ensure_antispoof_model(ANTISPOOF_PATH)
        runners["v2"] = MiniFASRunner("v2", ANTISPOOF_PATH, crop_scale=2.7)
    if "v1se" in args.models:
        v1se_path = download_verified(
            V1SE_URL,
            cache_dir / "MiniFASNetV1SE.onnx",
            V1SE_SHA256,
        )
        runners["v1se"] = MiniFASRunner("v1se", v1se_path, crop_scale=4.0)
    if "deeppix" in args.models:
        deeppix_path = download_verified(
            DEEPIX_URL,
            cache_dir / "DeepPixWeights.hdf5",
            DEEPIX_SHA256,
        )
        runners["deeppix"] = DeepPixRunner(deeppix_path)

    valid_entries = fetch_entries("valid", args.samples_per_class, args.seed)
    test_entries = fetch_entries("test", args.samples_per_class, args.seed)
    valid_records = evaluate_split("valid", valid_entries, runners)
    test_records = evaluate_split("test", test_entries, runners)

    results: dict[str, Any] = {
        "dataset": DATASET,
        "seed": args.seed,
        "samples_per_class": args.samples_per_class,
        "page_offsets": PAGE_OFFSETS,
        "threshold_calibration": "Minimum ACER on valid; test split is not used to select threshold.",
        "models": {},
        "samples": {"valid": valid_records, "test": test_records},
    }
    for name in runners:
        threshold = calibrated_threshold(valid_records, name)
        results["models"][name] = {
            "validation_at_0.5": metrics(valid_records, name, 0.5),
            "validation_at_calibrated_threshold": metrics(valid_records, name, threshold),
            "test_at_0.5": metrics(test_records, name, 0.5),
            "test_at_calibrated_threshold": metrics(test_records, name, threshold),
            "test_preprocessing_latency_ms": latency_summary(
                test_records, "preprocessing_ms", name
            ),
            "test_model_latency_ms": latency_summary(
                test_records, "model_latency_ms", name
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, result in results["models"].items():
        fixed = result["test_at_0.5"]
        tuned = result["test_at_calibrated_threshold"]
        print(
            f"{name}: @0.5 APCER/BPCER/ACER="
            f"{fixed['APCER']:.3f}/{fixed['BPCER']:.3f}/{fixed['ACER']:.3f}; "
            f"calibrated @ {tuned['threshold']:.6f}: "
            f"{tuned['APCER']:.3f}/{tuned['BPCER']:.3f}/{tuned['ACER']:.3f}"
        )
    print(f"Aggregate results and per-sample scores saved to {args.output.resolve()}")
    print("Source images were processed in memory and were not saved.")


if __name__ == "__main__":
    main()
