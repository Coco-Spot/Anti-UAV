from anti_uav.manifest import _convert_dut_xml, _seeded_split, _validate_yolo_label


def test_hash_split_is_deterministic():
    digest = "a" * 64
    assert _seeded_split(digest, 42, 0.8) == _seeded_split(digest, 42, 0.8)


def test_duplicate_hashes_share_split():
    digest = "f" * 64
    splits = {_seeded_split(digest, 42, 0.8) for _ in range(20)}
    assert len(splits) == 1


def test_dut_xml_conversion_clamps_and_validates(tmp_path):
    xml = tmp_path / "sample.xml"
    xml.write_text(
        "<annotation><size><width>100</width><height>50</height></size>"
        "<object><bndbox><xmin>-5</xmin><ymin>10</ymin><xmax>110</xmax><ymax>40</ymax>"
        "</bndbox></object></annotation>",
        encoding="utf-8",
    )
    label = tmp_path / "sample.txt"
    _convert_dut_xml(xml, label)
    _validate_yolo_label(label)
    assert label.read_text(encoding="utf-8").strip() == "0 0.500000 0.500000 1.000000 0.600000"
