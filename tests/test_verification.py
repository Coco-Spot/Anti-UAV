from pathlib import Path

import pytest

from anti_uav.verification import _verify_showcase_videos


def test_showcase_videos_follow_selected_best_tracker(tmp_path: Path):
    showcase = tmp_path / "outputs/videos/botsort/official-defaults-v1"
    showcase.mkdir(parents=True)
    for index in range(3):
        (showcase / f"botsort_video{index}.mp4").touch()
    selection = {
        "algorithm": "botsort",
        "selected": [
            {"sequence": "video01"},
            {"sequence": "video07"},
            {"sequence": "video14"},
            {"sequence": "video20"},
        ],
    }

    with pytest.raises(RuntimeError, match="Expected four botsort official-defaults-v1 showcase videos, found 3"):
        _verify_showcase_videos(tmp_path, selection)
