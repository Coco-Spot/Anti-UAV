from pathlib import Path

from anti_uav import search


def test_tracking_grid_selects_success_auc_without_composite_score(tmp_path: Path, monkeypatch):
    config = tmp_path / "tracking.yaml"
    config.write_text(
        "detectors: top_2_validation_pareto\ntrackers: [kcf]\n"
        "validation_sequences: [video04]\ntest_sequences: [video01]\n"
        "showcase_sequences: [video01]\nruntime: {imgsz: 640, device: 0, max_frames: 0}\n"
        "mot_grid: {track_high_thresh: [0.25], new_track_thresh: [0.25], track_buffer: [30]}\n"
        "kcf_grid:\n  reacquire_interval: [15, 30]\n  lost_min_conf: [0.35]\n"
        "  max_center_shift_ratio: [0.28]\nfrozen_parameters: {}\n"
        "selection_rule:\n  priority: [success_auc, fps, bad_rate_iou20]\n  directions: [max, max, min]\n",
        encoding="utf-8",
    )

    def fake_evaluate(**kwargs):
        interval = kwargs["reacquire_interval"]
        return {
            "aggregate": {
                "success_auc": 0.7 if interval == 30 else 0.6,
                "fps": 25.0 if interval == 30 else 50.0,
                "bad_rate_iou20": 0.2,
            }
        }

    monkeypatch.setattr(search, "evaluate_tracking", fake_evaluate)
    result = search.run_tracking_grid(
        tmp_path,
        weights=tmp_path / "model.pt",
        manifest=tmp_path / "manifest.jsonl",
        config_path=config,
        output_dir=tmp_path / "grid",
    )
    assert result["best_by_algorithm"]["kcf"]["parameters"]["reacquire_interval"] == 30
    assert "score" not in result["best_by_algorithm"]["kcf"]
