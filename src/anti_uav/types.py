"""Stable types shared by detector, tracker, evaluator, and reporting layers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, Sequence


Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    confidence: float
    class_id: int = 0


class TrackerState(StrEnum):
    SEARCHING = "searching"
    TRACKING = "tracking"
    LOST = "lost"
    REACQUIRED = "reacquired"


@dataclass(frozen=True, slots=True)
class TrackResult:
    frame_index: int
    box: Box | None
    state: TrackerState
    confidence: float = 0.0
    track_id: int | None = None
    detector_ran: bool = False


@dataclass(slots=True)
class MetricBundle:
    name: str
    metrics: dict[str, float | int | str | None]
    per_sequence: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RunManifest:
    run_id: str
    command: list[str]
    code_commit: str
    dataset_manifest_sha256: str
    weights_sha256: str | None
    config: dict[str, Any]
    environment: dict[str, Any]
    hardware: dict[str, Any]
    started_at: str
    finished_at: str | None = None
    elapsed_seconds: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Detector(Protocol):
    def predict(self, frame: Any) -> Sequence[Detection]: ...


class Tracker(Protocol):
    def initialize(self, frame: Any, detections: Sequence[Detection]) -> TrackResult: ...

    def update(self, frame: Any, detections: Sequence[Detection] | None = None) -> TrackResult: ...

    def reset(self) -> None: ...


class Evaluator(Protocol):
    def evaluate(self, *args: Any, **kwargs: Any) -> MetricBundle: ...


def relative_artifact(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()

