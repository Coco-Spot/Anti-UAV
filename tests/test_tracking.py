from anti_uav.tracking import (
    SingleTargetConfig,
    SingleTargetManager,
    _MOTCandidate,
    _sequence_metrics,
    box_iou,
    read_ground_truth,
)
from anti_uav.types import TrackResult, TrackerState


def test_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert box_iou(None, (0, 0, 10, 10)) == 0.0


def test_absent_ground_truth(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,2,10,10\n0,0,0,0\n", encoding="utf-8")
    assert read_ground_truth(path) == [(1.0, 2.0, 10.0, 10.0), None]


def test_sequence_metrics_preserve_per_frame_predictions():
    predictions = [
        TrackResult(
            frame_index=0,
            box=(1.0, 2.0, 10.0, 10.0),
            state=TrackerState.TRACKING,
            confidence=0.8,
            track_id=7,
            detector_ran=True,
        ),
        TrackResult(frame_index=1, box=None, state=TrackerState.LOST),
    ]

    result = _sequence_metrics(
        "video01",
        predictions,
        [(1.0, 2.0, 10.0, 10.0), None],
        [True, False],
        [4.5, 5.5],
    )

    assert result["frames"] == [
        {
            "frame_index": 0,
            "box": [1.0, 2.0, 10.0, 10.0],
            "state": "tracking",
            "confidence": 0.8,
            "track_id": 7,
            "detector_ran": True,
            "eligible": True,
            "ground_truth": [1.0, 2.0, 10.0, 10.0],
            "iou": 1.0,
            "latency_ms": 4.5,
        },
        {
            "frame_index": 1,
            "box": None,
            "state": "lost",
            "confidence": 0.0,
            "track_id": None,
            "detector_ran": False,
            "eligible": False,
            "ground_truth": None,
            "iou": 0.0,
            "latency_ms": 5.5,
        },
    ]


def test_single_target_manager_rejects_distant_background_false_positive():
    manager = SingleTargetManager(SingleTargetConfig(reacquire_confirm_frames=2))
    pending = manager.update([_MOTCandidate(7, 0.8, (100.0, 100.0, 20.0, 20.0))], 0, (720, 1280, 3))
    first = manager.update([_MOTCandidate(7, 0.8, (102.0, 101.0, 20.0, 20.0))], 1, (720, 1280, 3))
    lost = manager.update([_MOTCandidate(9, 0.95, (900.0, 500.0, 25.0, 25.0))], 2, (720, 1280, 3))

    assert pending.state == TrackerState.SEARCHING
    assert pending.box is None
    assert first.state == TrackerState.TRACKING
    assert lost.state == TrackerState.LOST
    assert lost.box is None


def test_single_target_manager_requires_confirmed_reacquisition():
    manager = SingleTargetManager(
        SingleTargetConfig(reacquire_confirm_frames=2, smoothing_alpha=1.0, max_center_shift_ratio=0.1)
    )
    manager.update([_MOTCandidate(7, 0.8, (100.0, 100.0, 20.0, 20.0))], 0, (720, 1280, 3))
    manager.update([_MOTCandidate(7, 0.8, (101.0, 100.0, 20.0, 20.0))], 1, (720, 1280, 3))
    pending = manager.update([_MOTCandidate(8, 0.7, (105.0, 102.0, 21.0, 20.0))], 2, (720, 1280, 3))
    accepted = manager.update([_MOTCandidate(8, 0.75, (108.0, 103.0, 21.0, 20.0))], 3, (720, 1280, 3))

    assert pending.state == TrackerState.LOST
    assert pending.box is None
    assert accepted.state == TrackerState.REACQUIRED
    assert accepted.track_id == 8


def test_single_target_manager_requires_high_confidence_and_confirmation_to_initialize():
    manager = SingleTargetManager(
        SingleTargetConfig(
            min_confidence=0.05,
            reacquire_confidence=0.30,
            reacquire_confirm_frames=2,
            smoothing_alpha=1.0,
        )
    )

    low = manager.update([_MOTCandidate(4, 0.20, (100.0, 100.0, 20.0, 20.0))], 0, (720, 1280, 3))
    pending = manager.update([_MOTCandidate(4, 0.70, (101.0, 100.0, 20.0, 20.0))], 1, (720, 1280, 3))
    accepted = manager.update([_MOTCandidate(4, 0.75, (103.0, 101.0, 20.0, 20.0))], 2, (720, 1280, 3))

    assert low.state == TrackerState.SEARCHING
    assert pending.state == TrackerState.SEARCHING
    assert accepted.state == TrackerState.TRACKING
    assert accepted.track_id == 4


def test_single_target_manager_requires_confirmation_after_a_missed_frame_even_for_same_id():
    manager = SingleTargetManager(
        SingleTargetConfig(
            min_confidence=0.05,
            reacquire_confidence=0.30,
            reacquire_confirm_frames=2,
            smoothing_alpha=1.0,
        )
    )
    manager.update([_MOTCandidate(7, 0.8, (100.0, 100.0, 20.0, 20.0))], 0, (720, 1280, 3))
    manager.update([_MOTCandidate(7, 0.8, (101.0, 100.0, 20.0, 20.0))], 1, (720, 1280, 3))

    lost = manager.update([], 2, (720, 1280, 3))
    low = manager.update([_MOTCandidate(7, 0.20, (103.0, 101.0, 20.0, 20.0))], 3, (720, 1280, 3))
    pending = manager.update([_MOTCandidate(7, 0.70, (104.0, 101.0, 20.0, 20.0))], 4, (720, 1280, 3))
    accepted = manager.update([_MOTCandidate(7, 0.75, (106.0, 102.0, 20.0, 20.0))], 5, (720, 1280, 3))

    assert lost.state == TrackerState.LOST
    assert low.state == TrackerState.LOST
    assert pending.state == TrackerState.LOST
    assert accepted.state == TrackerState.REACQUIRED


def test_single_target_manager_caps_search_expansion_during_long_loss():
    manager = SingleTargetManager(
        SingleTargetConfig(
            max_center_shift_ratio=0.05,
            max_shift_expansion=2.0,
            reacquire_confirm_frames=1,
            max_lost_frames=100,
            smoothing_alpha=1.0,
        )
    )
    manager.update([_MOTCandidate(7, 0.8, (100.0, 100.0, 20.0, 20.0))], 0, (1000, 1000, 3))
    for frame_index in range(1, 51):
        manager.update([], frame_index, (1000, 1000, 3))

    distant = manager.update(
        [_MOTCandidate(9, 0.95, (500.0, 100.0, 20.0, 20.0))],
        51,
        (1000, 1000, 3),
    )

    assert distant.state == TrackerState.LOST
    assert distant.box is None


def test_single_target_manager_does_not_accept_low_confidence_after_state_reset():
    manager = SingleTargetManager(
        SingleTargetConfig(
            min_confidence=0.05,
            reacquire_confidence=0.30,
            reacquire_confirm_frames=2,
            max_lost_frames=1,
            smoothing_alpha=1.0,
        )
    )
    manager.update([_MOTCandidate(7, 0.8, (100.0, 100.0, 20.0, 20.0))], 0, (720, 1280, 3))
    manager.update([_MOTCandidate(7, 0.8, (101.0, 100.0, 20.0, 20.0))], 1, (720, 1280, 3))
    manager.update([], 2, (720, 1280, 3))

    reset = manager.update([_MOTCandidate(9, 0.20, (900.0, 500.0, 25.0, 25.0))], 3, (720, 1280, 3))
    still_searching = manager.update(
        [_MOTCandidate(9, 0.20, (901.0, 501.0, 25.0, 25.0))],
        4,
        (720, 1280, 3),
    )

    assert reset.state == TrackerState.SEARCHING
    assert reset.box is None
    assert still_searching.state == TrackerState.SEARCHING
