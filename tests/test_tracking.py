from anti_uav.tracking import box_iou, read_ground_truth


def test_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert box_iou(None, (0, 0, 10, 10)) == 0.0


def test_absent_ground_truth(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,2,10,10\n0,0,0,0\n", encoding="utf-8")
    assert read_ground_truth(path) == [(1.0, 2.0, 10.0, 10.0), None]
