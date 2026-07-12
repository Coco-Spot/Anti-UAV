"""Build manifests from original datasets without modifying their directories."""
from __future__ import annotations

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


def _prepare_dut_detection(dut: Path, output_dir: Path, config: dict) -> None:
    """Create the YOLO-compatible DUT view under outputs, never under data."""
    for split in ("train", "val"):
        image_dir = dut / config[f"{split}_images"]
        xml_dir = dut / config[f"{split}_annotations"]
        if not image_dir.is_dir() or not xml_dir.is_dir():
            raise FileNotFoundError(f"Missing DUT original {split} img/xml directories")
        view_dir = output_dir / "views/dut_detection" / split
        view_dir.mkdir(parents=True, exist_ok=True)
        image_link = view_dir / "images"
        if not image_link.exists() and not image_link.is_symlink():
            image_link.symlink_to(image_dir.resolve(), target_is_directory=True)
        if image_link.resolve() != image_dir.resolve():
            raise ValueError(f"Unexpected DUT image link target: {image_link}")
        for image in _images(image_dir):
            xml_path = xml_dir / f"{image.stem}.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(f"Missing DUT XML annotation: {xml_path}")
            label_path = view_dir / "labels" / f"{image.stem}.txt"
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
        "data_policy": "original_downloads_only",
        "external_uav_enabled": False,
    }
    return rows


def build_manifest(
    root: Path,
    output_dir: Path,
    *,
    config_path: Path | None = None,
    workers: int = 8,
) -> dict:
    root = root.resolve()
    output_dir = output_dir.resolve()
    try:
        output_dir.relative_to(root)
    except ValueError as error:
        raise ValueError("dataset outputs must stay inside the repository") from error
    config_path = (config_path or root / "config/datasets/detection.yaml").resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sources = config.get("sources") if isinstance(config, dict) else None
    if not isinstance(sources, dict) or not sources:
        raise ValueError("dataset config must contain a non-empty sources mapping")

    dut_config = sources.get("dut_detection")
    if not isinstance(dut_config, dict) or dut_config.get("enabled") is not True or dut_config.get("format") != "voc":
        raise ValueError("dut_detection must be enabled with format: voc")
    dut = root / dut_config["root"]
    tracking_images = root / "data/dut/tracking/Anti-UAV-Tracking-V0"
    tracking_gt = root / "data/dut/tracking/Anti-UAV-Tracking-V0GT"
    required = [
        dut / dut_config["train_images"],
        dut / dut_config["train_annotations"],
        dut / dut_config["val_images"],
        dut / dut_config["val_annotations"],
        tracking_images,
        tracking_gt,
    ]
    enabled_sources = ["dut_detection"]
    yolo_sources: list[tuple[str, Path, dict]] = []
    for source_name, source_config in sources.items():
        if source_name == "dut_detection" or not isinstance(source_config, dict) or source_config.get("enabled") is not True:
            continue
        if source_config.get("format") != "yolo":
            raise ValueError(f"{source_name}.format must be yolo")
        source_root = root / source_config["root"]
        train_images_dir = source_root / source_config["train_images"]
        val_images_dir = source_root / source_config["val_images"]
        if train_images_dir.resolve() == val_images_dir.resolve():
            raise ValueError(f"{source_name} must provide distinct predefined train/val directories")
        for split in ("train", "val"):
            required.extend(
                [source_root / source_config[f"{split}_images"], source_root / source_config[f"{split}_labels"]]
            )
        enabled_sources.append(source_name)
        yolo_sources.append((source_name, source_root, source_config))

    missing = [p.as_posix() for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing original dataset paths: {missing}")
    _prepare_dut_detection(dut, output_dir, dut_config)

    detection_items: list[tuple[str, str, Path, Path, Path]] = []
    for split in ("train", "val"):
        image_dir = dut / dut_config[f"{split}_images"]
        view_dir = output_dir / "views/dut_detection" / split
        for raw_image in _images(image_dir):
            logical_image = view_dir / "images" / raw_image.name
            label = view_dir / "labels" / f"{raw_image.stem}.txt"
            if label.is_file():
                detection_items.append(("dut_detection", split, raw_image, logical_image, label))

    for source_name, source_root, source_config in yolo_sources:
        for split in ("train", "val"):
            image_dir = source_root / source_config[f"{split}_images"]
            label_dir = source_root / source_config[f"{split}_labels"]
            for image in _images(image_dir):
                label = label_dir / f"{image.stem}.txt"
                if not label.is_file():
                    raise FileNotFoundError(f"Missing YOLO label: {label}")
                _validate_yolo_label(label)
                detection_items.append((source_name, split, image, image, label))

    tracking_items: list[tuple[str, int, Path, Path]] = []
    for seq_dir in sorted(p for p in tracking_images.glob("video*") if p.is_dir()):
        gt_path = tracking_gt / f"{seq_dir.name}_gt.txt"
        if not gt_path.is_file():
            continue
        for index, image in enumerate(_images(seq_dir)):
            tracking_items.append((seq_dir.name, index, image, gt_path))

    hashes = _hash_many(
        [item[2] for item in detection_items] + [item[2] for item in tracking_items],
        workers,
    )
    train_hashes = {hashes[raw] for _, split, raw, _, _ in detection_items if split == "train"}

    records: list[ManifestRecord] = []
    for source_name, split, raw_image, logical_image, label in detection_items:
        digest = hashes[raw_image]
        eligible = not (split == "val" and digest in train_hashes)
        records.append(
            ManifestRecord(
                sample_id=f"{source_name}:{split}:{raw_image.stem}",
                source=source_name,
                sequence=None,
                frame_index=None,
                image_path=logical_image.relative_to(root).as_posix(),
                label_path=label.relative_to(root).as_posix(),
                split=split,
                sha256=digest,
                eligible=eligible,
                excluded_reason=None if eligible else "duplicate_of_detection_train",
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
    data_yaml = output_dir / "detection_datasets.yaml"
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
        "dataset_config": config_path.relative_to(root).as_posix(),
        "enabled_detection_sources": enabled_sources,
        "records": len(records),
        "training_images": len(train_images),
        "validation_images": len(val_images),
        "duplicate_tracking_frames_excluded": duplicate_tracking_frames,
        "counts": counts,
        "showcase_sequences": sorted(SHOWCASE_SEQUENCES),
        "tracking_validation_sequences": sorted(TRACKING_VALIDATION),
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
