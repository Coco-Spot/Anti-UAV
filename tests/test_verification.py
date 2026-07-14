from pathlib import Path

import pytest

from anti_uav.verification import _verify_ocsort_baseline_videos


def test_ocsort_baseline_videos_use_flat_four_file_structure(tmp_path: Path):
    baseline = tmp_path / "outputs/videos/ocsort/baseline"
    baseline.mkdir(parents=True)
    for index in range(3):
        (baseline / f"video{index}.mp4").touch()

    with pytest.raises(RuntimeError, match="Expected four OC-SORT baseline showcase videos, found 3"):
        _verify_ocsort_baseline_videos(tmp_path)
