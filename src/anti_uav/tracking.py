"""Detector-first tracking adapters and sequence evaluation."""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import yaml

from .detection import UltralyticsDetector
from .manifest import load_manifest
from .runtime import write_json
from .types import Box, Detection, TrackResult, TrackerState


MOT_ALGORITHMS = {"bytetrack", "botsort", "ocsort", "tracktrack"}
TRACKING_VALIDATION = {"video04", "video11", "video14", "video17"}


def read_ground_truth(path: Path) -> list[Box | None]:
    rows: list[Box | None] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(value) for value in line.replace(",", " ").split()[:4]]
        if len(values) != 4 or values[2] <= 2 or values[3] <= 2:
            rows.append(None)
        else:
            rows.append(tuple(values))
    return rows


def box_iou(first: Box | None, second: Box | None) -> float:
    if first is None or second is None:
        return 0.0
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _center_distance(first: Box, second: Box) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return math.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2)


def _tracker(name: str):
    constructor = "TrackerKCF_create"
    if hasattr(cv2, constructor):
        return getattr(cv2, constructor)()
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None and hasattr(legacy, constructor):
        return getattr(legacy, constructor)()
    raise RuntimeError("OpenCV KCF tracker is unavailable")


def _choose_detection(
    detections: Iterable[Detection],
    prior: Box | None = None,
    *,
    frame_shape: tuple[int, ...] | None = None,
    max_center_shift_ratio: float = 1.0,
) -> Detection | None:
    candidates = list(detections)
    if not candidates:
        return None
    if prior is None:
        return max(candidates, key=lambda detection: detection.confidence)
    if frame_shape is not None:
        diagonal = math.hypot(frame_shape[0], frame_shape[1])
        candidates = [
            detection
            for detection in candidates
            if diagonal <= 0 or _center_distance(detection.box, prior) / diagonal <= max_center_shift_ratio
        ]
        if not candidates:
            return None
    return max(candidates, key=lambda detection: detection.confidence + 0.75 * box_iou(detection.box, prior))


@dataclass(slots=True)
class KCFConfig:
    reacquire_interval: int = 30
    lost_min_conf: float = 0.35
    max_center_shift_ratio: float = 0.28


class DetectorFirstKCF:
    """KCF with explicit searching/lost states and no ground-truth fallback."""

    def __init__(self, detector: UltralyticsDetector, config: KCFConfig):
        self.detector = detector
        self.config = config
        self.state = TrackerState.SEARCHING
        self.cv_tracker = None
        self.box: Box | None = None
        self.frame_index = -1

    def reset(self) -> None:
        self.state = TrackerState.SEARCHING
        self.cv_tracker = None
        self.box = None
        self.frame_index = -1

    def _start(self, frame: Any, detection: Detection, reacquired: bool) -> TrackResult:
        self.cv_tracker = _tracker("kcf")
        self.cv_tracker.init(frame, tuple(int(round(value)) for value in detection.box))
        self.box = detection.box
        self.state = TrackerState.REACQUIRED if reacquired else TrackerState.TRACKING
        return TrackResult(
            self.frame_index, self.box, self.state, detection.confidence, detector_ran=True
        )

    def initialize(self, frame: Any, detections: list[Detection] | None = None) -> TrackResult:
        self.frame_index += 1
        detections = detections if detections is not None else self.detector.predict(frame)
        selected = _choose_detection(detections)
        if selected is None or selected.confidence < self.config.lost_min_conf:
            self.state = TrackerState.SEARCHING
            return TrackResult(self.frame_index, None, self.state, detector_ran=True)
        return self._start(frame, selected, reacquired=False)

    def update(self, frame: Any, detections: list[Detection] | None = None) -> TrackResult:
        self.frame_index += 1
        if self.state in {TrackerState.SEARCHING, TrackerState.LOST} or self.cv_tracker is None:
            detections = detections if detections is not None else self.detector.predict(frame)
            selected = _choose_detection(
                detections,
                self.box,
                frame_shape=frame.shape,
                max_center_shift_ratio=self.config.max_center_shift_ratio,
            )
            if selected is None or selected.confidence < self.config.lost_min_conf:
                self.state = TrackerState.SEARCHING if self.box is None else TrackerState.LOST
                return TrackResult(self.frame_index, None, self.state, detector_ran=True)
            return self._start(frame, selected, reacquired=self.box is not None)

        ok, updated = self.cv_tracker.update(frame)
        if ok:
            self.box = tuple(float(value) for value in updated)
        periodic = self.config.reacquire_interval > 0 and self.frame_index % self.config.reacquire_interval == 0
        if ok and not periodic:
            self.state = TrackerState.TRACKING
            return TrackResult(self.frame_index, self.box, self.state)

        detections = detections if detections is not None else self.detector.predict(frame)
        selected = _choose_detection(
            detections,
            self.box if ok else None,
            frame_shape=frame.shape,
            max_center_shift_ratio=self.config.max_center_shift_ratio,
        )
        if selected is None or selected.confidence < self.config.lost_min_conf:
            if ok:
                self.state = TrackerState.TRACKING
                return TrackResult(self.frame_index, self.box, self.state, detector_ran=True)
            self.state = TrackerState.LOST
            self.cv_tracker = None
            return TrackResult(self.frame_index, None, self.state, detector_ran=True)
        return self._start(frame, selected, reacquired=True)


def _custom_tracker_config(
    algorithm: str, output_dir: Path, high_thresh: float, new_thresh: float, buffer: int
) -> Path:
    import ultralytics

    source = Path(ultralytics.__file__).parent / "cfg/trackers" / f"{algorithm}.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["track_high_thresh"] = high_thresh
    config["new_track_thresh"] = new_thresh
    config["track_buffer"] = buffer
    if "with_reid" in config:
        config["with_reid"] = False
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{algorithm}-h{high_thresh}-n{new_thresh}-b{buffer}.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


def _mot_result(result: Any, previous_id: int | None, previous_box: Box | None, frame_index: int) -> TrackResult:
    if result.boxes is None or len(result.boxes) == 0:
        return TrackResult(frame_index, None, TrackerState.LOST if previous_box else TrackerState.SEARCHING)
    candidates = []
    for index, item in enumerate(result.boxes):
        x1, y1, x2, y2 = (float(value) for value in item.xyxy[0].tolist())
        track_id = int(item.id[0]) if item.id is not None else index
        confidence = float(item.conf[0])
        box = (x1, y1, x2 - x1, y2 - y1)
        same_id = 1.0 if previous_id is not None and track_id == previous_id else 0.0
        continuity = box_iou(box, previous_box) if previous_box is not None else 0.0
        candidates.append((same_id * 2 + continuity + confidence, track_id, confidence, box))
    _, track_id, confidence, box = max(candidates, key=lambda row: row[0])
    reacquired = previous_box is not None and previous_id is not None and track_id != previous_id
    return TrackResult(
        frame_index,
        box,
        TrackerState.REACQUIRED if reacquired else TrackerState.TRACKING,
        confidence,
        track_id,
        detector_ran=True,
    )


def _draw(frame: Any, prediction: TrackResult, sequence: str) -> Any:
    label = f"{sequence} {prediction.state.value}"
    if prediction.box is not None:
        x, y, w, h = (int(round(value)) for value in prediction.box)
        color = (40, 210, 60) if prediction.state == TrackerState.TRACKING else (0, 180, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (max(0, x), max(22, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(frame, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return frame


def _sequence_metrics(
    sequence: str,
    predictions: list[TrackResult],
    ground_truth: list[Box | None],
    eligible: list[bool],
    frame_times_ms: list[float],
) -> dict[str, Any]:
    ious: list[float] = []
    center_hits = 0
    positives = 0
    absent = 0
    absent_false_positives = 0
    detector_runs = 0
    id_switches = 0
    last_id: int | None = None
    first_present: int | None = None
    first_acquired: int | None = None
    recoveries: list[int] = []
    waiting_since: int | None = None
    was_present = False
    for index, (prediction, gt, use) in enumerate(zip(predictions, ground_truth, eligible)):
        if not use:
            continue
        detector_runs += int(prediction.detector_ran)
        present = gt is not None
        if present:
            positives += 1
            first_present = index if first_present is None else first_present
            iou = box_iou(prediction.box, gt)
            ious.append(iou)
            if prediction.box is not None and _center_distance(prediction.box, gt) <= 20:
                center_hits += 1
            if first_acquired is None and prediction.box is not None and iou >= 0.2:
                first_acquired = index
            if not was_present:
                waiting_since = index
            if waiting_since is not None and prediction.box is not None and iou >= 0.2:
                recoveries.append(index - waiting_since)
                waiting_since = None
        else:
            absent += 1
            absent_false_positives += int(prediction.box is not None)
            waiting_since = None
        if prediction.track_id is not None:
            if last_id is not None and prediction.track_id != last_id:
                id_switches += 1
            last_id = prediction.track_id
        was_present = present
    thresholds = [step / 20 for step in range(21)]
    success_auc = statistics.mean(sum(iou >= threshold for iou in ious) / len(ious) for threshold in thresholds) if ious else 0.0
    elapsed_ms = sum(frame_times_ms)
    return {
        "sequence": sequence,
        "evaluated_frames": sum(eligible[: len(predictions)]),
        "positive_frames": positives,
        "absent_frames": absent,
        "mean_iou": statistics.mean(ious) if ious else 0.0,
        "success_auc": success_auc,
        "coverage_iou50": sum(iou >= 0.5 for iou in ious) / len(ious) if ious else 0.0,
        "center_precision_20px": center_hits / positives if positives else 0.0,
        "bad_rate_iou20": sum(iou < 0.2 for iou in ious) / len(ious) if ious else 0.0,
        "absent_false_positive_rate": absent_false_positives / absent if absent else 0.0,
        "first_acquisition_frames": (first_acquired - first_present) if first_acquired is not None and first_present is not None else None,
        "mean_recovery_frames": statistics.mean(recoveries) if recoveries else None,
        "id_switches": id_switches,
        "detector_runs": detector_runs,
        "detector_call_rate": detector_runs / len(predictions) if predictions else 0.0,
        "fps": len(predictions) * 1000 / elapsed_ms if elapsed_ms else 0.0,
        "latency_p95_ms": sorted(frame_times_ms)[max(0, int(len(frame_times_ms) * 0.95) - 1)] if frame_times_ms else 0.0,
    }


def evaluate_tracking(
    root: Path,
    *,
    weights: Path,
    algorithm: str,
    manifest_path: Path,
    sequences: list[str],
    output: Path,
    video_dir: Path | None = None,
    max_frames: int = 0,
    imgsz: int = 640,
    device: str = "0",
    high_thresh: float = 0.25,
    new_thresh: float = 0.25,
    buffer: int = 30,
    reacquire_interval: int = 30,
    lost_min_conf: float = 0.35,
    max_center_shift_ratio: float = 0.28,
) -> dict[str, Any]:
    records = load_manifest(manifest_path)
    eligibility = {(row.sequence, row.frame_index): row.eligible for row in records if row.source == "dut_tracking"}
    per_sequence = []
    for sequence in sequences:
        seq_dir = root / "data/dut/tracking/Anti-UAV-Tracking-V0" / sequence
        gt_path = root / "data/dut/tracking/Anti-UAV-Tracking-V0GT" / f"{sequence}_gt.txt"
        frame_paths = sorted(seq_dir.glob("*.jpg"))
        ground_truth = read_ground_truth(gt_path)
        if max_frames > 0:
            frame_paths = frame_paths[:max_frames]
            ground_truth = ground_truth[:max_frames]
        writer = None
        if video_dir is not None:
            first = cv2.imread(str(frame_paths[0]))
            height, width = first.shape[:2]
            if width > 960:
                height = int(round(height * 960 / width))
                width = 960
            video_dir.mkdir(parents=True, exist_ok=True)
            video_path = video_dir / f"{algorithm}_{sequence}.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height))

        predictions: list[TrackResult] = []
        frame_times: list[float] = []
        if algorithm == "kcf":
            detector = UltralyticsDetector(weights, imgsz=imgsz, conf=0.05, device=device, half=True)
            tracker = DetectorFirstKCF(
                detector,
                KCFConfig(
                    reacquire_interval=reacquire_interval,
                    lost_min_conf=lost_min_conf,
                    max_center_shift_ratio=max_center_shift_ratio,
                ),
            )
        elif algorithm in MOT_ALGORITHMS:
            from ultralytics import YOLO

            model = YOLO(str(weights))
            tracker_yaml = _custom_tracker_config(
                algorithm, root / "outputs/tracker_configs", high_thresh, new_thresh, buffer
            )
            previous_id = None
            previous_box = None
        else:
            raise ValueError(f"Unsupported tracker: {algorithm}")

        for index, frame_path in enumerate(frame_paths):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            start = time.perf_counter()
            if algorithm == "kcf":
                prediction = tracker.initialize(frame) if index == 0 else tracker.update(frame)
            else:
                result = model.track(
                    frame,
                    persist=True,
                    tracker=str(tracker_yaml),
                    imgsz=imgsz,
                    conf=0.05,
                    device=device,
                    half=True,
                    verbose=False,
                )[0]
                prediction = _mot_result(result, previous_id, previous_box, index)
                previous_id, previous_box = prediction.track_id, prediction.box
            frame_times.append((time.perf_counter() - start) * 1000)
            predictions.append(prediction)
            if writer is not None:
                rendered = _draw(frame.copy(), prediction, sequence)
                if rendered.shape[1] != width:
                    rendered = cv2.resize(rendered, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(rendered)
        if writer is not None:
            writer.release()
        eligible = [eligibility.get((sequence, index), True) for index in range(len(predictions))]
        per_sequence.append(_sequence_metrics(sequence, predictions, ground_truth, eligible, frame_times))

    numeric_keys = [
        "mean_iou",
        "success_auc",
        "coverage_iou50",
        "center_precision_20px",
        "bad_rate_iou20",
        "absent_false_positive_rate",
        "detector_call_rate",
        "fps",
        "latency_p95_ms",
    ]
    aggregate = {key: statistics.mean(float(row[key]) for row in per_sequence) for key in numeric_keys}
    result = {
        "weights": weights.as_posix(),
        "algorithm": algorithm,
        "sequences": sequences,
        "config": {
            "high_thresh": high_thresh,
            "new_thresh": new_thresh,
            "buffer": buffer,
            "reacquire_interval": reacquire_interval,
            "lost_min_conf": lost_min_conf,
            "max_center_shift_ratio": max_center_shift_ratio,
        },
        "aggregate": aggregate,
        "per_sequence": per_sequence,
    }
    write_json(output, result)
    return result
