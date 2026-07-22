"""Ultralytics detector training, evaluation, latency measurement, and export."""
from __future__ import annotations

import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from .runtime import environment_info, git_commit, hardware_info, sha256_file, utc_now, write_json
from .types import Detection, RunManifest


CANDIDATES = {
    "yolo11n": {"weights": "yolo11n.pt", "parameter_limit": 10_100_000},
    "yolo26n": {"weights": "yolo26n.pt", "parameter_limit": 10_100_000},
    "yolo26s": {"weights": "yolo26s.pt", "parameter_limit": 10_100_000},
}


class UltralyticsDetector:
    def __init__(self, weights: str | Path, *, imgsz: int = 640, conf: float = 0.15, device: str = "0", half: bool = True):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.half = half

    def predict(self, frame: Any) -> list[Detection]:
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            quantize=16 if self.half else None,
            verbose=False,
            max_det=20,
        )[0]
        values = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            values.append(
                Detection(
                    box=(x1, y1, x2 - x1, y2 - y1),
                    confidence=float(box.conf[0]),
                    class_id=int(box.cls[0]),
                )
            )
        return values


def _model_parameters(model: Any) -> int:
    return sum(parameter.numel() for parameter in model.model.parameters())


def _model_flops(model: Any, imgsz: int) -> float:
    try:
        from ultralytics.utils.torch_utils import get_flops

        return float(get_flops(model.model, imgsz=imgsz))
    except Exception:
        return 0.0


def train_detector(
    root: Path,
    *,
    candidate: str,
    data_yaml: Path,
    dataset_manifest: Path,
    seed: int,
    epochs: int = 10,
    imgsz: int = 640,
    batch: int = 8,
    patience: int = 8,
    device: str = "0",
    optimizer: str = "auto",
    amp: bool = True,
    deterministic: bool = True,
    close_mosaic: int = 3,
) -> dict[str, Any]:
    from ultralytics import YOLO

    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate}; choose from {sorted(CANDIDATES)}")
    started = time.perf_counter()
    started_at = utc_now()
    run_id = f"{candidate}-seed{seed}"
    project = root / "outputs/runs/detection"
    model = YOLO(CANDIDATES[candidate]["weights"])
    parameters = _model_parameters(model)
    if parameters > int(CANDIDATES[candidate]["parameter_limit"]):
        raise RuntimeError(f"{candidate} has {parameters} parameters, above the 10.1M limit")
    config = {
        "candidate": candidate,
        "model": CANDIDATES[candidate]["weights"],
        "data": data_yaml.as_posix(),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "device": device,
        "seed": seed,
        "deterministic": deterministic,
        "amp": amp,
        "optimizer": optimizer,
        "standard_online_augmentation": True,
        "close_mosaic": close_mosaic,
    }
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=device,
        seed=seed,
        deterministic=deterministic,
        amp=amp,
        optimizer=optimizer,
        close_mosaic=close_mosaic,
        project=str(project),
        name=run_id,
        exist_ok=False,
        workers=4,
        plots=True,
        verbose=False,
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights/best.pt"
    if not best.is_file():
        raise RuntimeError(f"Training did not produce {best}")
    config["resolved_ultralytics_args"] = {
        key: value if isinstance(value, (str, int, float, bool, type(None), list, dict)) else str(value)
        for key, value in vars(model.trainer.args).items()
    }
    candidate_dir = root / "outputs/models/candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    copied = candidate_dir / f"{run_id}.pt"
    shutil.copy2(best, copied)
    elapsed = time.perf_counter() - started
    manifest = RunManifest(
        run_id=run_id,
        command=sys.argv,
        code_commit=git_commit(root),
        dataset_manifest_sha256=sha256_file(dataset_manifest),
        weights_sha256=sha256_file(copied),
        config=config,
        environment=environment_info(),
        hardware=hardware_info(),
        started_at=started_at,
        finished_at=utc_now(),
        elapsed_seconds=elapsed,
        metrics={"parameters": parameters},
        artifacts=[copied.relative_to(root).as_posix(), save_dir.relative_to(root).as_posix()],
    )
    manifest_path = root / "outputs/manifests" / f"{run_id}.json"
    write_json(manifest_path, manifest.to_dict())
    return {"weights": copied.as_posix(), "run_dir": save_dir.as_posix(), "manifest": manifest_path.as_posix()}


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))]


def _xyxy_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" not in parts:
        raise ValueError(f"Cannot infer label path from {image_path}")
    parts[parts.index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def _size_binned_recall(model: Any, image_paths: list[Path], imgsz: int, device: str, limit: int = 1000) -> dict[str, Any]:
    import cv2

    totals = {"tiny": 0, "small": 0, "medium": 0}
    matches = {"tiny": 0, "small": 0, "medium": 0}
    used_images = 0
    for path in image_paths[:limit]:
        image = cv2.imread(str(path))
        label_path = _label_path(path)
        if image is None or not label_path.is_file():
            continue
        height, width = image.shape[:2]
        scale = imgsz / max(height, width)
        targets = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = [float(value) for value in line.split()]
            if len(values) < 5:
                continue
            _, cx, cy, bw, bh = values[:5]
            box_width, box_height = bw * width, bh * height
            x1, y1 = cx * width - box_width / 2, cy * height - box_height / 2
            max_scaled_side = max(box_width, box_height) * scale
            size = "tiny" if max_scaled_side < 16 else "small" if max_scaled_side < 32 else "medium"
            totals[size] += 1
            targets.append((size, (x1, y1, x1 + box_width, y1 + box_height)))
        result = model.predict(image, imgsz=imgsz, conf=0.001, iou=0.7, device=device, half=True, verbose=False)[0]
        predictions = [tuple(float(value) for value in box.xyxy[0].tolist()) for box in result.boxes]
        available = set(range(len(predictions)))
        for size, target in targets:
            best = max(available, key=lambda index: _xyxy_iou(target, predictions[index]), default=None)
            if best is not None and _xyxy_iou(target, predictions[best]) >= 0.5:
                matches[size] += 1
                available.remove(best)
        used_images += 1
    return {
        "images": used_images,
        **{f"recall_{size}": matches[size] / totals[size] if totals[size] else 0.0 for size in totals},
        **{f"instances_{size}": totals[size] for size in totals},
    }


def evaluate_detector(
    root: Path,
    *,
    name: str,
    weights: Path,
    data_yaml: Path,
    val_images: Path,
    output: Path,
    imgsz: int = 640,
    device: str = "0",
    samples: int = 500,
    warmup: int = 50,
    size_samples: int = 1000,
) -> dict[str, Any]:
    import cv2
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    parameters = _model_parameters(model)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    metrics = model.val(
        data=str(data_yaml), imgsz=imgsz, batch=8, device=device, half=True, plots=False, verbose=False
    )
    image_paths = [Path(line.strip()) for line in val_images.read_text(encoding="utf-8").splitlines() if line.strip()]
    images = []
    for path in image_paths[: max(samples, warmup)]:
        image = cv2.imread(str(path))
        if image is not None:
            images.append(image)
    if not images:
        raise RuntimeError(f"No readable validation images in {val_images}")
    for image in images[:warmup]:
        model.predict(image, imgsz=imgsz, device=device, half=True, batch=1, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times_ms = []
    for image in images[:samples]:
        start = time.perf_counter()
        model.predict(image, imgsz=imgsz, device=device, half=True, batch=1, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - start) * 1000)
    mean_ms = statistics.mean(times_ms)
    peak_vram = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    row = {
        "name": name,
        "weights": weights.as_posix(),
        "weights_sha256": sha256_file(weights),
        "weights_bytes": weights.stat().st_size,
        "parameters": parameters,
        "flops_g": _model_flops(model, imgsz),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "f1": float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr))
        if metrics.box.mp + metrics.box.mr
        else 0.0,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "map75": float(metrics.box.map75),
        "latency_mean_ms": mean_ms,
        "latency_p50_ms": _percentile(times_ms, 0.50),
        "latency_p95_ms": _percentile(times_ms, 0.95),
        "fps_batch1": 1000.0 / mean_ms if mean_ms else 0.0,
        "peak_vram_bytes": peak_vram,
        "imgsz": imgsz,
        "timed_images": len(times_ms),
        "meets_parameter_limit": parameters <= 10_100_000,
        "meets_weight_limit": weights.stat().st_size <= 25 * 1024 * 1024,
    }
    row["size_binned_recall"] = _size_binned_recall(model, image_paths, imgsz, device, limit=size_samples)
    write_json(output, row)
    return row


def export_detector(weights: Path, output_dir: Path, *, imgsz: int = 640, device: str = "0") -> dict[str, str]:
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    exported: dict[str, str] = {}
    for format_name in ("torchscript", "onnx"):
        path = Path(
            model.export(
                format=format_name,
                imgsz=imgsz,
                half=True,
                batch=1,
                device=device,
                simplify=True,
            )
        )
        target = output_dir / f"best_detector.{path.suffix.lstrip('.')}"
        shutil.move(str(path), target)
        exported[format_name] = target.as_posix()
    write_json(output_dir / "exports.json", exported)
    return exported
