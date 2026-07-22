from pathlib import Path

import pytest

from anti_uav.search import run_tracking_grid


def test_tracking_grid_is_disabled_by_official_default_protocol(tmp_path: Path):
    with pytest.raises(RuntimeError, match="official tracker defaults"):
        run_tracking_grid(
            tmp_path,
            weights=tmp_path / "model.pt",
            manifest=tmp_path / "manifest.jsonl",
            config_path=tmp_path / "tracking.yaml",
            output_dir=tmp_path / "grid",
        )
