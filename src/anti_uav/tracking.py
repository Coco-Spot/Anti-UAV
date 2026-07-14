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
from .runtime import environment_info, git_commit, hardware_info, sha256_file, utc_now, write_json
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


@dataclass(frozen=True, slots=True)
class SingleTargetConfig:
    min_confidence: float = 0.20
    reacquire_confidence: float = 0.35
    max_center_shift_ratio: float = 0.08
    max_shift_expansion: float = 2.0
    min_area_ratio: float = 0.35
    max_area_ratio: float = 2.80
    max_aspect_ratio_change: float = 2.0
    reacquire_confirm_frames: int = 3
    max_lost_frames: int = 30
    smoothing_alpha: float = 0.65


@dataclass(frozen=True, slots=True)
class _MOTCandidate:
    track_id: int
    confidence: float
    box: Box


def _box_center(box: Box) -> tuple[float, float]:
    return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0


def _smooth_box(previous: Box, current: Box, alpha: float) -> Box:
    return tuple(alpha * now + (1.0 - alpha) * old for old, now in zip(previous, current, strict=True))  # type: ignore[return-value]


class SingleTargetManager:
    """Convert MOT candidates into one conservative, temporally stable target."""

    def __init__(self, config: SingleTargetConfig) -> None:
        self.config = config
        self.track_id: int | None = None
        self.box: Box | None = None
        self.previous_box: Box | None = None
        self.lost_frames = 0
        self.pending_id: int | None = None
        self.pending_box: Box | None = None
        self.pending_count = 0

    def _plausible_against(
        self,
        candidate: _MOTCandidate,
        reference: Box | None,
        shape: tuple[int, ...],
        *,
        shift_expansion: float,
    ) -> bool:
        if reference is None:
            return True
        height, width = shape[:2]
        diagonal = (height**2 + width**2) ** 0.5
        old_center = _box_center(reference)
        new_center = _box_center(candidate.box)
        shift = ((old_center[0] - new_center[0]) ** 2 + (old_center[1] - new_center[1]) ** 2) ** 0.5
        allowed_shift = self.config.max_center_shift_ratio * diagonal * shift_expansion
        old_area = reference[2] * reference[3]
        new_area = candidate.box[2] * candidate.box[3]
        area_ratio = new_area / old_area if old_area > 0 else 0.0
        old_aspect = reference[2] / reference[3] if reference[3] > 0 else 0.0
        new_aspect = candidate.box[2] / candidate.box[3] if candidate.box[3] > 0 else 0.0
        aspect_change = max(old_aspect / new_aspect, new_aspect / old_aspect) if old_aspect > 0 and new_aspect > 0 else float("inf")
        return (
            shift <= allowed_shift
            and self.config.min_area_ratio <= area_ratio <= self.config.max_area_ratio
            and aspect_change <= self.config.max_aspect_ratio_change
        )

    def _plausible(self, candidate: _MOTCandidate, shape: tuple[int, ...]) -> bool:
        shift_expansion = min(
            self.config.max_shift_expansion,
            max(1.0, 1.0 + self.lost_frames / 10.0),
        )
        return self._plausible_against(
            candidate,
            self.box,
            shape,
            shift_expansion=shift_expansion,
        )

    def _clear_pending(self) -> None:
        self.pending_id = None
        self.pending_box = None
        self.pending_count = 0

    def _clear_active(self) -> None:
        self.track_id = None
        self.box = None
        self.previous_box = None
        self.lost_frames = 0
        self._clear_pending()

    def _confirm(self, candidate: _MOTCandidate, shape: tuple[int, ...]) -> bool:
        continues_pending = (
            candidate.track_id == self.pending_id
            and self.pending_box is not None
            and self._plausible_against(candidate, self.pending_box, shape, shift_expansion=1.0)
        )
        if continues_pending:
            self.pending_count += 1
        else:
            self.pending_id = candidate.track_id
            self.pending_count = 1
        self.pending_box = candidate.box
        return self.pending_count >= self.config.reacquire_confirm_frames

    def _confirmation_candidate(
        self,
        candidates: list[_MOTCandidate],
        shape: tuple[int, ...],
        *,
        use_active_iou: bool,
    ) -> _MOTCandidate | None:
        pending = next(
            (
                item
                for item in candidates
                if item.track_id == self.pending_id
                and self._plausible_against(item, self.pending_box, shape, shift_expansion=1.0)
            ),
            None,
        )
        if pending is not None:
            return pending
        if use_active_iou:
            return max(candidates, key=lambda item: (box_iou(item.box, self.box), item.confidence), default=None)
        return max(candidates, key=lambda item: item.confidence, default=None)

    def _update_searching(
        self, candidates: list[_MOTCandidate], frame_index: int, shape: tuple[int, ...]
    ) -> TrackResult:
        candidates_for_acquire = [
            item for item in candidates if item.confidence >= self.config.reacquire_confidence
        ]
        best = self._confirmation_candidate(candidates_for_acquire, shape, use_active_iou=False)
        if best is None:
            self._clear_pending()
            return TrackResult(frame_index, None, TrackerState.SEARCHING, detector_ran=True)
        if self._confirm(best, shape):
            return self._accept(best, frame_index, reacquired=False)
        return TrackResult(frame_index, None, TrackerState.SEARCHING, detector_ran=True)

    def _accept(self, candidate: _MOTCandidate, frame_index: int, *, reacquired: bool) -> TrackResult:
        raw_box = candidate.box
        if self.box is not None:
            raw_box = _smooth_box(self.box, raw_box, self.config.smoothing_alpha)
        self.previous_box = self.box
        self.box = raw_box
        self.track_id = candidate.track_id
        self.lost_frames = 0
        self._clear_pending()
        state = TrackerState.REACQUIRED if reacquired else TrackerState.TRACKING
        return TrackResult(frame_index, raw_box, state, candidate.confidence, candidate.track_id, True)

    def update(self, candidates: list[_MOTCandidate], frame_index: int, shape: tuple[int, ...]) -> TrackResult:
        if self.track_id is None and self.box is None:
            return self._update_searching(candidates, frame_index, shape)

        if self.lost_frames == 0:
            stable_candidates = [
                item
                for item in candidates
                if item.confidence >= self.config.min_confidence and self._plausible(item, shape)
            ]
            same_track = next((item for item in stable_candidates if item.track_id == self.track_id), None)
            if same_track is not None:
                return self._accept(same_track, frame_index, reacquired=False)

        self.lost_frames += 1
        if self.lost_frames > self.config.max_lost_frames:
            self._clear_active()
            return self._update_searching(candidates, frame_index, shape)

        eligible = [
            item
            for item in candidates
            if item.confidence >= self.config.min_confidence and self._plausible(item, shape)
        ]
        candidates_for_reacquire = [item for item in eligible if item.confidence >= self.config.reacquire_confidence]
        best = self._confirmation_candidate(candidates_for_reacquire, shape, use_active_iou=True)
        if best is not None and self._confirm(best, shape):
            return self._accept(best, frame_index, reacquired=True)
        if best is None:
            self._clear_pending()
        return TrackResult(frame_index, None, TrackerState.LOST, detector_ran=True)


def _mot_candidates(result: Any) -> list[_MOTCandidate]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    candidates: list[_MOTCandidate] = []
    for index, item in enumerate(result.boxes):
        x1, y1, x2, y2 = (float(value) for value in item.xyxy[0].tolist())
        track_id = int(item.id[0]) if item.id is not None else index
        confidence = float(item.conf[0])
        box = (x1, y1, x2 - x1, y2 - y1)
        candidates.append(_MOTCandidate(track_id, confidence, box))
    return candidates


def _select_mot_result(
    candidates: list[_MOTCandidate], previous_id: int | None, previous_box: Box | None, frame_index: int
) -> TrackResult:
    if not candidates:
        return TrackResult(frame_index, None, TrackerState.LOST if previous_box else TrackerState.SEARCHING, detector_ran=True)
    ranked = []
    for item in candidates:
        same_id = 1.0 if previous_id is not None and item.track_id == previous_id else 0.0
        continuity = box_iou(item.box, previous_box) if previous_box is not None else 0.0
        ranked.append((same_id * 2 + continuity + item.confidence, item))
    selected = max(ranked, key=lambda row: row[0])[1]
    reacquired = previous_box is not None and previous_id is not None and selected.track_id != previous_id
    return TrackResult(
        frame_index,
        selected.box,
        TrackerState.REACQUIRED if reacquired else TrackerState.TRACKING,
        selected.confidence,
        selected.track_id,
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
    frames = []
    for prediction, gt, use, latency_ms in zip(predictions, ground_truth, eligible, frame_times_ms):
        frames.append(
            {
                "frame_index": prediction.frame_index,
                "box": list(prediction.box) if prediction.box is not None else None,
                "state": prediction.state.value,
                "confidence": prediction.confidence,
                "track_id": prediction.track_id,
                "detector_ran": prediction.detector_ran,
                "eligible": use,
                "ground_truth": list(gt) if gt is not None else None,
                "iou": box_iou(prediction.box, gt),
                "latency_ms": latency_ms,
            }
        )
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
        "frames": frames,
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
    single_target: dict[str, Any] | None = None,
    protocol: dict[str, Any] | None = None,
    experiment_config: Path | None = None,
) -> dict[str, Any]:
    started_at = utc_now()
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
            target_manager = (
                SingleTargetManager(SingleTargetConfig(**single_target))
                if algorithm == "ocsort" and single_target is not None
                else None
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
                candidates = _mot_candidates(result)
                if target_manager is not None:
                    prediction = target_manager.update(candidates, index, frame.shape)
                else:
                    prediction = _select_mot_result(candidates, previous_id, previous_box, index)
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
            "single_target": single_target,
        },
        "aggregate": aggregate,
        "per_sequence": per_sequence,
        "protocol": protocol,
        "run": {
            "status": "complete",
            "started_at": started_at,
            "completed_at": utc_now(),
            "git_commit": git_commit(root),
            "environment": environment_info(),
            "hardware": hardware_info(),
            "weights_sha256": sha256_file(weights),
            "manifest_sha256": sha256_file(manifest_path),
            "experiment_config": experiment_config.as_posix() if experiment_config is not None else None,
            "experiment_config_sha256": sha256_file(experiment_config) if experiment_config is not None else None,
        },
    }
    write_json(output, result)
    return result


def track_video(
    root: Path,
    *,
    source: Path,
    output: Path,
    weights: Path,
    imgsz: int,
    device: str,
    high_thresh: float,
    new_thresh: float,
    buffer: int,
    single_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the frozen OC-SORT pipeline on an arbitrary video."""
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video writer: {output}")

    model = YOLO(str(weights))
    tracker_yaml = _custom_tracker_config("ocsort", root / "outputs/tracker_configs", high_thresh, new_thresh, buffer)
    manager = SingleTargetManager(SingleTargetConfig(**single_target)) if single_target is not None else None
    previous_id = None
    previous_box = None
    frames = 0
    tracked_frames = 0
    lost_frames = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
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
            candidates = _mot_candidates(result)
            if manager is not None:
                prediction = manager.update(candidates, frames, frame.shape)
            else:
                prediction = _select_mot_result(candidates, previous_id, previous_box, frames)
            previous_id, previous_box = prediction.track_id, prediction.box
            tracked_frames += int(prediction.box is not None)
            lost_frames += int(prediction.state in {TrackerState.LOST, TrackerState.SEARCHING})
            writer.write(_draw(frame.copy(), prediction, source.stem))
            frames += 1
    finally:
        writer.release()
        capture.release()
    elapsed = time.perf_counter() - started
    return {
        "source": source.as_posix(),
        "output": output.as_posix(),
        "weights": weights.as_posix(),
        "algorithm": "ocsort_single_target" if manager is not None else "ocsort",
        "frames": frames,
        "source_fps": fps,
        "processing_fps": frames / elapsed if elapsed else 0.0,
        "tracked_frames": tracked_frames,
        "lost_frames": lost_frames,
        "config": {
            "imgsz": imgsz,
            "device": device,
            "high_thresh": high_thresh,
            "new_thresh": new_thresh,
            "buffer": buffer,
            "single_target": single_target,
        },
    }
