"""Inventory the two original datasets without copying or augmenting images."""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import yaml

from .runtime import sha256_file, write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
TRACKING_VALIDATION = {"video04", "video11", "video14", "video17"}
SHOWCASE_SEQUENCES = {"video01", "video07", "video13", "video18"}


@dataclass(slots=True)
class ManifestRecord:
    sample_id: str
    source: str
    sequence: str | None
    frame_index: int | None
    image_path: str
    label_path: str
    split: str
    sha256: str
    eligible: bool = True
    excluded_reason: str | None = None


def _images(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _hash_many(paths: Iterable[Path], workers: int) -> dict[Path, str]:
    paths = list(dict.fromkeys(paths))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        values = pool.map(sha256_file, paths)
    return dict(zip(paths, values))


def _seeded_split(content_hash: str, seed: int, train_ratio: float) -> str:
    key = hashlib.sha256(f"{seed}:{content_hash}".encode()).digest()
    value = int.from_bytes(key[:8], "big") / 2**64
    return "train" if value < train_ratio else "val"


def _convert_dut_xml(xml_path: Path, label_path: Path) -> None:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {xml_path}")
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}: {width}x{height}")
    rows = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        raw_xmin = min(width, max(0.0, float(box.findtext("xmin", "0"))))
        raw_xmax = min(width, max(0.0, float(box.findtext("xmax", "0"))))
        raw_ymin = min(height, max(0.0, float(box.findtext("ymin", "0"))))
        raw_ymax = min(height, max(0.0, float(box.findtext("ymax", "0"))))
        xmin, xmax = sorted((raw_xmin, raw_xmax))
        ymin, ymax = sorted((raw_ymin, raw_ymax))
        box_width, box_height = xmax - xmin, ymax - ymin
        if box_width <= 1 or box_height <= 1:
            continue
        rows.append(
            f"0 {(xmin + xmax) / 2 / width:.6f} {(ymin + ymax) / 2 / height:.6f} "
            f"{box_width / width:.6f} {box_height / height:.6f}"
        )
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def _validate_yolo_label(path: Path) -> None:
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Invalid YOLO label at {path}:{line_number}")
        class_id = int(values[0])
        coordinates = [float(value) for value in values[1:]]
        if class_id != 0 or any(value < 0 or value > 1 for value in coordinates) or coordinates[2] <= 0 or coordinates[3] <= 0:
            raise ValueError(f"Out-of-bounds YOLO label at {path}:{line_number}")


def _prepare_dut_detection(dut: Path) -> None:
    """Create only the allowed XML-to-YOLO labels and image-directory symlinks."""
    for split in ("train", "val"):
        image_dir = dut / split / "img"
        xml_dir = dut / split / "xml"
        if not image_dir.is_dir() or not xml_dir.is_dir():
            raise FileNotFoundError(f"Missing DUT original {split} img/xml directories")
        image_link = dut / split / "images"
        if not image_link.exists() and not image_link.is_symlink():
            image_link.symlink_to("img", target_is_directory=True)
        if image_link.resolve() != image_dir.resolve():
            raise ValueError(f"Unexpected DUT image link target: {image_link}")
        for image in _images(image_dir):
            xml_path = xml_dir / f"{image.stem}.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(f"Missing DUT XML annotation: {xml_path}")
            label_path = dut / split / "labels" / f"{image.stem}.txt"
            _convert_dut_xml(xml_path, label_path)
            _validate_yolo_label(label_path)


def inventory_original_datasets(root: Path) -> dict:
    dut = root / "data/dut/detection"
    external = root / "data/external/drone_dataset_uav"
    tracking = root / "data/dut/tracking/Anti-UAV-Tracking-V0"
    rows = {
        "dut_detection_train": len(_images(dut / "train/img")),
        "dut_detection_val": len(_images(dut / "val/img")),
        "external_uav_all": len(_images(external / "images/all")),
        "tracking_sequences": len([p for p in tracking.glob("video*") if p.is_dir()]),
        "tracking_frames": sum(len(_images(p)) for p in tracking.glob("video*") if p.is_dir()),
        "excluded_derived_paths": [
            "data/tracking_yolo26",
            "data/combined_yolo26",
            "data/external_sources",
        ],
    }
    return rows


def build_manifest(
    root: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    external_train_ratio: float = 0.8,
    workers: int = 8,
) -> dict:
    root = root.resolve()
    dut = root / "data/dut/detection"
    external = root / "data/external/drone_dataset_uav"
    tracking_images = root / "data/dut/tracking/Anti-UAV-Tracking-V0"
    tracking_gt = root / "data/dut/tracking/Anti-UAV-Tracking-V0GT"
    required = [
        dut / "train/img",
        dut / "train/xml",
        dut / "val/img",
        dut / "val/xml",
        external / "images/all",
        external / "labels/all",
        tracking_images,
        tracking_gt,
    ]
    missing = [p.as_posix() for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing original dataset paths: {missing}")
    _prepare_dut_detection(dut)

    dut_items: list[tuple[str, Path, Path, Path]] = []
    for split in ("train", "val"):
        for raw_image in _images(dut / split / "img"):
            logical_image = dut / split / "images" / raw_image.name
            label = dut / split / "labels" / f"{raw_image.stem}.txt"
            if label.is_file():
                dut_items.append((split, raw_image, logical_image, label))

    external_items: list[tuple[Path, Path]] = []
    for image in _images(external / "images/all"):
        label = external / "labels/all" / f"{image.stem}.txt"
        if label.is_file():
            _validate_yolo_label(label)
            external_items.append((image, label))

    tracking_items: list[tuple[str, int, Path, Path]] = []
    for seq_dir in sorted(p for p in tracking_images.glob("video*") if p.is_dir()):
        gt_path = tracking_gt / f"{seq_dir.name}_gt.txt"
        if not gt_path.is_file():
            continue
        for index, image in enumerate(_images(seq_dir)):
            tracking_items.append((seq_dir.name, index, image, gt_path))

    hashes = _hash_many(
        [item[1] for item in dut_items] + [item[0] for item in external_items] + [item[2] for item in tracking_items],
        workers,
    )
    train_hashes = {hashes[raw] for split, raw, _, _ in dut_items if split == "train"}

    records: list[ManifestRecord] = []
    for split, raw_image, logical_image, label in dut_items:
        digest = hashes[raw_image]
        eligible = not (split == "val" and digest in train_hashes)
        records.append(
            ManifestRecord(
                sample_id=f"dut_detection:{split}:{raw_image.stem}",
                source="dut_detection",
                sequence=None,
                frame_index=None,
                image_path=logical_image.relative_to(root).as_posix(),
                label_path=label.relative_to(root).as_posix(),
                split=split,
                sha256=digest,
                eligible=eligible,
                excluded_reason=None if eligible else "duplicate_of_dut_train",
            )
        )

    external_splits: dict[str, str] = {}
    for image, label in external_items:
        digest = hashes[image]
        split = external_splits.setdefault(digest, _seeded_split(digest, seed, external_train_ratio))
        records.append(
            ManifestRecord(
                sample_id=f"external_uav:{image.stem}",
                source="external_uav",
                sequence=None,
                frame_index=None,
                image_path=image.relative_to(root).as_posix(),
                label_path=label.relative_to(root).as_posix(),
                split=split,
                sha256=digest,
            )
        )

    detection_train_hashes = {r.sha256 for r in records if r.eligible and r.split == "train"}
    duplicate_tracking_frames = 0
    for sequence, index, image, gt_path in tracking_items:
        digest = hashes[image]
        eligible = digest not in detection_train_hashes
        if not eligible:
            duplicate_tracking_frames += 1
        split = "tracking_val" if sequence in TRACKING_VALIDATION else "tracking_test"
        records.append(
            ManifestRecord(
                sample_id=f"dut_tracking:{sequence}:{index:06d}",
                source="dut_tracking",
                sequence=sequence,
                frame_index=index,
                image_path=image.relative_to(root).as_posix(),
                label_path=gt_path.relative_to(root).as_posix(),
                split=split,
                sha256=digest,
                eligible=eligible,
                excluded_reason=None if eligible else "duplicate_of_detection_train",
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "data_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    train_images = [root / r.image_path for r in records if r.eligible and r.split == "train"]
    val_images = [root / r.image_path for r in records if r.eligible and r.split == "val"]
    train_txt = output_dir / "train_images.txt"
    val_txt = output_dir / "val_images.txt"
    train_txt.write_text("\n".join(p.as_posix() for p in train_images) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(p.as_posix() for p in val_images) + "\n", encoding="utf-8")
    data_yaml = output_dir / "original_two_datasets.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": root.as_posix(),
                "train": train_txt.resolve().as_posix(),
                "val": val_txt.resolve().as_posix(),
                "names": {0: "drone"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    counts: dict[str, int] = {}
    for record in records:
        key = f"{record.source}:{record.split}:{'eligible' if record.eligible else 'excluded'}"
        counts[key] = counts.get(key, 0) + 1
    summary = {
        "schema_version": 1,
        "seed": seed,
        "external_train_ratio": external_train_ratio,
        "records": len(records),
        "training_images": len(train_images),
        "validation_images": len(val_images),
        "duplicate_tracking_frames_excluded": duplicate_tracking_frames,
        "counts": counts,
        "showcase_sequences": sorted(SHOWCASE_SEQUENCES),
        "tracking_validation_sequences": sorted(TRACKING_VALIDATION),
        "excluded_derived_paths": ["data/tracking_yolo26", "data/combined_yolo26", "data/external_sources"],
        "manifest": manifest_path.resolve().relative_to(root).as_posix(),
        "data_yaml": data_yaml.resolve().relative_to(root).as_posix(),
    }
    write_json(output_dir / "data_summary.json", summary)
    return summary


def load_manifest(path: Path) -> list[ManifestRecord]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(ManifestRecord(**json.loads(line)))
    return rows
