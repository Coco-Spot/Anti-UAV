"""Detector-first tracking adapters and sequence evaluation."""
from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import yaml

from .manifest import load_manifest
from .runtime import environment_info, git_commit, hardware_info, sha256_file, utc_now, write_json
from .types import Box, Detection, TrackResult, TrackerState


MOT_ALGORITHMS = {"bytetrack", "botsort", "ocsort", "tracktrack"}
BASELINE_ALGORITHMS = {"yolo_per_frame"}
DEPLOYMENT_ALGORITHMS = {"yolo_guarded"}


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


def _kcf_default_parameters() -> dict[str, Any]:
    params = cv2.TrackerKCF_Params()
    return {
        "detect_thresh": float(params.detect_thresh),
        "sigma": float(params.sigma),
        "lambda": float(params.lambda_),
        "interp_factor": float(params.interp_factor),
        "output_sigma_factor": float(params.output_sigma_factor),
        "resize": bool(params.resize),
        "max_patch_size": int(params.max_patch_size),
        "split_coeff": bool(params.split_coeff),
        "wrap_kernel": bool(params.wrap_kernel),
        "desc_npca": int(params.desc_npca),
        "desc_pca": int(params.desc_pca),
        "compress_feature": bool(params.compress_feature),
        "compressed_size": int(params.compressed_size),
        "pca_learning_rate": float(params.pca_learning_rate),
    }


def _assert_default_parameters(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    if set(actual) != set(expected):
        raise RuntimeError(
            f"{label} official parameter fields changed: actual={sorted(actual)}, expected={sorted(expected)}"
        )
    mismatches = {
        key: {"actual": actual[key], "expected": expected[key]}
        for key in actual
        if actual[key] != expected[key]
        and not (
            isinstance(actual[key], float)
            and isinstance(expected[key], (int, float))
            and math.isclose(actual[key], float(expected[key]), rel_tol=1e-6, abs_tol=1e-8)
        )
    }
    if mismatches:
        raise RuntimeError(f"{label} installed defaults do not match tracking.yaml: {mismatches}")


def _official_tracker_config(algorithm: str, expected: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    import ultralytics

    if ultralytics.__version__ != str(expected["version"]):
        raise RuntimeError(
            f"Ultralytics version mismatch: installed={ultralytics.__version__}, expected={expected['version']}"
        )
    source = Path(ultralytics.__file__).parent / "cfg/trackers" / str(expected["config"])
    actual = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(actual, dict):
        raise RuntimeError(f"Invalid official tracker config: {source}")
    _assert_default_parameters(actual, expected["parameters"], f"Ultralytics {algorithm}")
    return source, actual


class OfficialKCF:
    """OpenCV default KCF initialized by YOLO once, without detector-based reacquisition."""

    def __init__(self, detector: Any, expected: dict[str, Any]):
        if cv2.__version__ != str(expected["version"]):
            raise RuntimeError(
                f"OpenCV version mismatch: installed={cv2.__version__}, expected={expected['version']}"
            )
        _assert_default_parameters(_kcf_default_parameters(), expected["parameters"], "OpenCV KCF")
        self.detector = detector
        self.state = TrackerState.SEARCHING
        self.cv_tracker = None
        self.box: Box | None = None
        self.frame_index = -1
        self.failed = False

    def reset(self) -> None:
        self.state = TrackerState.SEARCHING
        self.cv_tracker = None
        self.box = None
        self.frame_index = -1
        self.failed = False

    def _start(self, frame: Any, detection: Detection) -> TrackResult:
        self.cv_tracker = _tracker("kcf")
        self.cv_tracker.init(frame, tuple(int(round(value)) for value in detection.box))
        self.box = detection.box
        self.state = TrackerState.TRACKING
        return TrackResult(
            self.frame_index, self.box, self.state, detection.confidence, detector_ran=True
        )

    def initialize(self, frame: Any, detections: list[Detection] | None = None) -> TrackResult:
        self.frame_index += 1
        detections = detections if detections is not None else self.detector.predict(frame)
        selected = _choose_detection(detections)
        if selected is None:
            self.state = TrackerState.SEARCHING
            return TrackResult(self.frame_index, None, self.state, detector_ran=True)
        return self._start(frame, selected)

    def update(self, frame: Any) -> TrackResult:
        if self.failed:
            self.frame_index += 1
            return TrackResult(self.frame_index, None, TrackerState.LOST)
        if self.cv_tracker is None:
            return self.initialize(frame)
        self.frame_index += 1
        ok, updated = self.cv_tracker.update(frame)
        if not ok:
            self.failed = True
            self.state = TrackerState.LOST
            self.cv_tracker = None
            return TrackResult(self.frame_index, None, self.state)
        self.box = tuple(float(value) for value in updated)
        self.state = TrackerState.TRACKING
        return TrackResult(self.frame_index, self.box, self.state)


class _CommonTrackingDetector:
    """YOLO inference shared by KCF, using the same arguments as MOT tracking."""

    def __init__(self, weights: Path, *, imgsz: int, conf: float, device: str):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def predict(self, frame: Any) -> list[Detection]:
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )[0]
        detections = []
        if result.boxes is None:
            return detections
        for item in result.boxes:
            x1, y1, x2, y2 = (float(value) for value in item.xyxy[0].tolist())
            detections.append(
                Detection(
                    box=(x1, y1, x2 - x1, y2 - y1),
                    confidence=float(item.conf[0]),
                    class_id=int(item.cls[0]),
                )
            )
        return detections


@dataclass(frozen=True, slots=True)
class SingleTargetConfig:
    """Legacy research parameters; never used by the official-default protocol."""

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


@dataclass(frozen=True, slots=True)
class GuardedYOLOConfig:
    acquisition_confidence: float
    tracking_confidence: float
    reacquisition_confidence: float
    confirmation_frames: int
    edge_margin_ratio: float
    edge_acquisition_confidence: float
    edge_confirmation_frames: int
    max_center_shift_ratio: float
    min_area_ratio: float
    max_area_ratio: float
    max_aspect_ratio_change: float
    max_lost_frames: int


class GuardedYOLOManager:
    """Conservative state manager for per-frame YOLO deployment output."""

    def __init__(self, config: GuardedYOLOConfig) -> None:
        self.config = config
        self.box: Box | None = None
        self.pending_box: Box | None = None
        self.pending_count = 0
        self.lost_frames = 0
        self.ever_acquired = False

    def _is_edge_box(self, box: Box, shape: tuple[int, ...]) -> bool:
        height, width = shape[:2]
        margin_x = width * self.config.edge_margin_ratio
        margin_y = height * self.config.edge_margin_ratio
        x, y, box_width, box_height = box
        return (
            x <= margin_x
            or y <= margin_y
            or x + box_width >= width - margin_x
            or y + box_height >= height - margin_y
        )

    def _plausible(self, box: Box, reference: Box, shape: tuple[int, ...]) -> bool:
        height, width = shape[:2]
        diagonal = math.hypot(height, width)
        center = _box_center(box)
        old_center = _box_center(reference)
        center_shift = math.hypot(center[0] - old_center[0], center[1] - old_center[1])
        old_area = reference[2] * reference[3]
        area = box[2] * box[3]
        area_ratio = area / old_area if old_area > 0 else 0.0
        old_aspect = reference[2] / reference[3] if reference[3] > 0 else 0.0
        aspect = box[2] / box[3] if box[3] > 0 else 0.0
        aspect_change = (
            max(old_aspect / aspect, aspect / old_aspect)
            if old_aspect > 0 and aspect > 0
            else float("inf")
        )
        return (
            center_shift <= self.config.max_center_shift_ratio * diagonal
            and self.config.min_area_ratio <= area_ratio <= self.config.max_area_ratio
            and aspect_change <= self.config.max_aspect_ratio_change
        )

    def _clear_pending(self) -> None:
        self.pending_box = None
        self.pending_count = 0

    def _accept(self, detection: Detection, frame_index: int, *, reacquired: bool) -> TrackResult:
        self.box = detection.box
        self.lost_frames = 0
        self.ever_acquired = True
        self._clear_pending()
        state = TrackerState.REACQUIRED if reacquired else TrackerState.TRACKING
        return TrackResult(frame_index, detection.box, state, detection.confidence, detector_ran=True)

    def _acquire(
        self, detections: list[Detection], frame_index: int, shape: tuple[int, ...]
    ) -> TrackResult:
        confidence = (
            self.config.reacquisition_confidence
            if self.ever_acquired
            else self.config.acquisition_confidence
        )
        candidates = [item for item in detections if item.confidence >= confidence]
        if self.pending_box is not None:
            continuing = [
                item for item in candidates if self._plausible(item.box, self.pending_box, shape)
            ]
        else:
            continuing = []
        candidate = max(continuing or candidates, key=lambda item: item.confidence, default=None)
        if candidate is None:
            self._clear_pending()
            state = TrackerState.LOST if self.ever_acquired else TrackerState.SEARCHING
            return TrackResult(frame_index, None, state, detector_ran=True)
        edge = self._is_edge_box(candidate.box, shape)
        if edge and candidate.confidence < self.config.edge_acquisition_confidence:
            self._clear_pending()
            state = TrackerState.LOST if self.ever_acquired else TrackerState.SEARCHING
            return TrackResult(frame_index, None, state, detector_ran=True)
        if self.pending_box is not None and self._plausible(candidate.box, self.pending_box, shape):
            self.pending_count += 1
        else:
            self.pending_count = 1
        self.pending_box = candidate.box
        required = self.config.edge_confirmation_frames if edge else self.config.confirmation_frames
        if self.pending_count < required:
            state = TrackerState.LOST if self.ever_acquired else TrackerState.SEARCHING
            return TrackResult(frame_index, None, state, detector_ran=True)
        return self._accept(candidate, frame_index, reacquired=self.ever_acquired)

    def update(
        self, detections: list[Detection], frame_index: int, shape: tuple[int, ...]
    ) -> TrackResult:
        if self.box is None:
            return self._acquire(detections, frame_index, shape)
        candidates = [
            item
            for item in detections
            if item.confidence >= self.config.tracking_confidence
            and self._plausible(item.box, self.box, shape)
        ]
        if candidates:
            selected = max(
                candidates,
                key=lambda item: (box_iou(item.box, self.box), item.confidence),
            )
            return self._accept(selected, frame_index, reacquired=self.lost_frames > 0)
        self.lost_frames += 1
        if self.lost_frames > self.config.max_lost_frames:
            self.box = None
            self._clear_pending()
        return TrackResult(frame_index, None, TrackerState.LOST, detector_ran=True)


class SingleTargetManager:
    """Legacy experimental adapter retained outside every formal CLI path."""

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


def _select_official_mot_output(
    candidates: list[_MOTCandidate], previous_id: int | None, acquired: bool, frame_index: int
) -> TrackResult:
    """Map official multi-object output to one SOT box without extra association logic."""
    if not candidates:
        state = TrackerState.LOST if acquired else TrackerState.SEARCHING
        return TrackResult(frame_index, None, state, detector_ran=True)
    selected = max(candidates, key=lambda item: (item.confidence, -item.track_id))
    reacquired = acquired and previous_id is not None and selected.track_id != previous_id
    return TrackResult(
        frame_index,
        selected.box,
        TrackerState.REACQUIRED if reacquired else TrackerState.TRACKING,
        selected.confidence,
        selected.track_id,
        detector_ran=True,
    )


def _select_per_frame_detection(result: Any, frame_index: int) -> TrackResult:
    """Select one YOLO box without using any state from adjacent frames."""
    if result.boxes is None or len(result.boxes) == 0:
        return TrackResult(frame_index, None, TrackerState.SEARCHING, detector_ran=True)
    selected = max(result.boxes, key=lambda item: float(item.conf[0]))
    x1, y1, x2, y2 = (float(value) for value in selected.xyxy[0].tolist())
    return TrackResult(
        frame_index,
        (x1, y1, x2 - x1, y2 - y1),
        TrackerState.TRACKING,
        float(selected.conf[0]),
        detector_ran=True,
    )


def _detections_from_result(result: Any) -> list[Detection]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    detections = []
    for item in result.boxes:
        x1, y1, x2, y2 = (float(value) for value in item.xyxy[0].tolist())
        detections.append(
            Detection(
                box=(x1, y1, x2 - x1, y2 - y1),
                confidence=float(item.conf[0]),
                class_id=int(item.cls[0]),
            )
        )
    return detections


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


def render_saved_tracking_videos(
    root: Path,
    *,
    result_path: Path,
    sequences: list[str],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Render selected videos from saved per-frame predictions without rerunning inference."""
    result = json.loads(result_path.read_text(encoding="utf-8"))
    algorithm = result.get("algorithm")
    if not isinstance(algorithm, str) or not algorithm:
        raise ValueError(f"Tracking result does not contain an algorithm: {result_path}")
    rows = {
        row.get("sequence"): row
        for row in result.get("per_sequence") or []
        if isinstance(row, dict) and isinstance(row.get("sequence"), str)
    }
    missing = [sequence for sequence in sequences if sequence not in rows]
    if missing:
        raise ValueError(f"Saved tracking result is missing selected sequences: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_videos = []
    for sequence in sequences:
        frame_paths = sorted(
            (root / "data/dut/tracking/Anti-UAV-Tracking-V0" / sequence).glob("*.jpg")
        )
        saved_frames = rows[sequence].get("frames") or []
        if len(frame_paths) != len(saved_frames):
            raise ValueError(
                f"Saved frame count mismatch for {sequence}: "
                f"images={len(frame_paths)}, predictions={len(saved_frames)}"
            )
        first = cv2.imread(str(frame_paths[0])) if frame_paths else None
        if first is None:
            raise ValueError(f"Cannot read tracking frames for {sequence}")
        height, width = first.shape[:2]
        if width > 960:
            height = int(round(height * 960 / width))
            width = 960
        video_path = output_dir / f"{algorithm}_{sequence}.mp4"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open showcase video writer: {video_path}")
        try:
            for index, (frame_path, saved) in enumerate(zip(frame_paths, saved_frames, strict=True)):
                if int(saved.get("frame_index", -1)) != index:
                    raise ValueError(
                        f"Saved frame index mismatch for {sequence}: "
                        f"expected={index}, found={saved.get('frame_index')}"
                    )
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    raise ValueError(f"Cannot read tracking frame: {frame_path}")
                raw_box = saved.get("box")
                box = tuple(float(value) for value in raw_box) if raw_box is not None else None
                prediction = TrackResult(
                    frame_index=index,
                    box=box,
                    state=TrackerState(str(saved.get("state"))),
                    confidence=float(saved.get("confidence", 0.0)),
                    track_id=saved.get("track_id"),
                    detector_ran=bool(saved.get("detector_ran", False)),
                )
                rendered = _draw(frame, prediction, sequence)
                if rendered.shape[1] != width:
                    rendered = cv2.resize(rendered, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(rendered)
        finally:
            writer.release()
        rendered_videos.append(
            {
                "sequence": sequence,
                "path": video_path.as_posix(),
                "frames": len(saved_frames),
            }
        )
    return rendered_videos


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
    detection_confidence: float = 0.10,
    official_defaults: dict[str, Any] | None = None,
    baseline: dict[str, Any] | None = None,
    protocol: dict[str, Any] | None = None,
    experiment_config: Path | None = None,
) -> dict[str, Any]:
    started_at = utc_now()
    records = load_manifest(manifest_path)
    eligibility = {(row.sequence, row.frame_index): row.eligible for row in records if row.source == "dut_tracking"}
    per_sequence = []
    resolved_algorithm_config: dict[str, Any]
    if algorithm == "kcf":
        if official_defaults is None:
            raise ValueError("KCF requires implementation_defaults.kcf")
        resolved_algorithm_config = official_defaults
    elif algorithm in MOT_ALGORITHMS:
        if official_defaults is None:
            raise ValueError(f"{algorithm} requires its implementation_defaults entry")
        tracker_yaml, tracker_parameters = _official_tracker_config(algorithm, official_defaults)
        resolved_algorithm_config = {
            **official_defaults,
            "parameters": tracker_parameters,
            "config_sha256": sha256_file(tracker_yaml),
        }
    elif algorithm in DEPLOYMENT_ALGORITHMS:
        if baseline is None:
            raise ValueError(f"{algorithm} requires its deployment configuration")
        resolved_algorithm_config = baseline
    else:
        resolved_algorithm_config = baseline or {}
    for sequence in sequences:
        seq_dir = root / "data/dut/tracking/Anti-UAV-Tracking-V0" / sequence
        gt_path = root / "data/dut/tracking/Anti-UAV-Tracking-V0GT" / f"{sequence}_gt.txt"
        if not seq_dir.is_dir():
            raise FileNotFoundError(f"Missing tracking sequence directory: {seq_dir}")
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing tracking ground truth: {gt_path}")
        frame_paths = sorted(seq_dir.glob("*.jpg"))
        if not frame_paths:
            raise ValueError(f"Tracking sequence contains no JPG frames: {seq_dir}")
        ground_truth = read_ground_truth(gt_path)
        if len(ground_truth) != len(frame_paths):
            raise ValueError(
                f"Frame/GT length mismatch for {sequence}: frames={len(frame_paths)}, gt={len(ground_truth)}"
            )
        manifest_indices = {
            row.frame_index
            for row in records
            if row.source == "dut_tracking" and row.sequence == sequence
        }
        expected_indices = set(range(len(frame_paths)))
        if manifest_indices != expected_indices:
            raise ValueError(
                f"Manifest coverage mismatch for {sequence}: "
                f"records={len(manifest_indices)}, frames={len(frame_paths)}"
            )
        if max_frames > 0:
            frame_paths = frame_paths[:max_frames]
            ground_truth = ground_truth[:max_frames]
        writer = None
        if video_dir is not None:
            first = cv2.imread(str(frame_paths[0]))
            if first is None:
                raise ValueError(f"Cannot read tracking frame: {frame_paths[0]}")
            height, width = first.shape[:2]
            if width > 960:
                height = int(round(height * 960 / width))
                width = 960
            video_dir.mkdir(parents=True, exist_ok=True)
            video_path = video_dir / f"{algorithm}_{sequence}.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open showcase video writer: {video_path}")

        predictions: list[TrackResult] = []
        frame_times: list[float] = []
        if algorithm == "kcf":
            detector = _CommonTrackingDetector(
                weights, imgsz=imgsz, conf=detection_confidence, device=device
            )
            tracker = OfficialKCF(detector, official_defaults)
        elif algorithm in BASELINE_ALGORITHMS | MOT_ALGORITHMS | DEPLOYMENT_ALGORITHMS:
            from ultralytics import YOLO

            model = YOLO(str(weights))
            if algorithm in MOT_ALGORITHMS:
                previous_id = None
                acquired = False
            elif algorithm == "yolo_guarded":
                guard = GuardedYOLOManager(GuardedYOLOConfig(**baseline["parameters"]))
        else:
            raise ValueError(f"Unsupported tracker: {algorithm}")

        for index, frame_path in enumerate(frame_paths):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise ValueError(f"Cannot read tracking frame: {frame_path}")
            start = time.perf_counter()
            if algorithm == "kcf":
                prediction = tracker.initialize(frame) if index == 0 else tracker.update(frame)
            elif algorithm in BASELINE_ALGORITHMS:
                result = model.predict(
                    frame,
                    imgsz=imgsz,
                    conf=detection_confidence,
                    device=device,
                    verbose=False,
                )[0]
                prediction = _select_per_frame_detection(result, index)
            elif algorithm == "yolo_guarded":
                result = model.predict(
                    frame,
                    imgsz=imgsz,
                    conf=detection_confidence,
                    device=device,
                    verbose=False,
                )[0]
                prediction = guard.update(_detections_from_result(result), index, frame.shape)
            else:
                result = model.track(
                    frame,
                    persist=True,
                    tracker=str(tracker_yaml),
                    imgsz=imgsz,
                    conf=detection_confidence,
                    device=device,
                    verbose=False,
                )[0]
                candidates = _mot_candidates(result)
                prediction = _select_official_mot_output(candidates, previous_id, acquired, index)
                if prediction.track_id is not None:
                    previous_id = prediction.track_id
                    acquired = True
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
    resolved_config: dict[str, Any] = {
        "imgsz": imgsz,
        "device": device,
        "max_frames": max_frames,
        "detection_confidence": detection_confidence,
    }
    resolved_config["algorithm_defaults"] = resolved_algorithm_config
    result = {
        "weights": weights.as_posix(),
        "algorithm": algorithm,
        "sequences": sequences,
        "config": resolved_config,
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
    detection_confidence: float,
    official_defaults: dict[str, Any],
) -> dict[str, Any]:
    """Run the official-default OC-SORT pipeline on an arbitrary video."""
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
    tracker_yaml, tracker_parameters = _official_tracker_config("ocsort", official_defaults)
    previous_id = None
    acquired = False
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
                conf=detection_confidence,
                device=device,
                verbose=False,
            )[0]
            candidates = _mot_candidates(result)
            prediction = _select_official_mot_output(candidates, previous_id, acquired, frames)
            if prediction.track_id is not None:
                previous_id = prediction.track_id
                acquired = True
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
        "algorithm": "ocsort",
        "frames": frames,
        "source_fps": fps,
        "processing_fps": frames / elapsed if elapsed else 0.0,
        "tracked_frames": tracked_frames,
        "lost_frames": lost_frames,
        "config": {
            "imgsz": imgsz,
            "device": device,
            "detection_confidence": detection_confidence,
            "algorithm_defaults": {**official_defaults, "parameters": tracker_parameters},
        },
    }
