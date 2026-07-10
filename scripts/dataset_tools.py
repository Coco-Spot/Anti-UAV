#!/usr/bin/env python3
"""Dataset preparation commands for the counter-UAV project."""
from __future__ import annotations

import argparse
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    yaml = None

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    tqdm = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def resolve_external_uav_source(source: Path | None) -> Path:
    if source is not None:
        return source
    import kagglehub

    return Path(kagglehub.dataset_download("dasmehdixtr/drone-dataset-uav"))


def link_or_copy(src: Path, dst: Path, mode: str = "copy") -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "hardlink":
            os.link(src, dst)
        elif mode == "symlink":
            rel = os.path.relpath(src.resolve(), dst.parent.resolve())
            os.symlink(rel, dst)
        else:
            shutil.copy2(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_yolo_yaml(path: Path, dataset_root: Path, train: str | list[str], val: str, names: dict[int, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        data = {
            "path": str(dataset_root.resolve()),
            "train": train,
            "val": val,
            "names": names,
        }
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return

    lines = [f"path: {dataset_root.resolve().as_posix()}"]
    if isinstance(train, list):
        lines.append("train:")
        lines.extend(f"  - {item}" for item in train)
    else:
        lines.append(f"train: {train}")
    lines.extend([f"val: {val}", "names:"])
    lines.extend(f"  {idx}: {name}" for idx, name in names.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_external_uav(args) -> int:
    source = resolve_external_uav_source(args.source)
    raw = source / "drone_dataset_yolo" / "dataset_txt"
    if not raw.exists():
        raise SystemExit(f"Expected YOLO directory not found: {raw}")

    pairs = []
    for image in sorted(p for p in raw.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        label = raw / f"{image.stem}.txt"
        if label.exists():
            pairs.append((image, label))
    if not pairs:
        raise SystemExit(f"No image/label pairs found in {raw}")
    if len(pairs) <= args.train_count:
        raise SystemExit(f"Not enough pairs ({len(pairs)}) for train-count={args.train_count}")

    out = args.output
    train_pairs = pairs[: args.train_count]
    val_pairs = pairs[args.train_count :]
    for split, split_pairs in [("all", pairs), ("train", train_pairs), ("val", val_pairs)]:
        for image, label in split_pairs:
            link_or_copy(image, out / "images" / split / image.name, args.link_mode)
            link_or_copy(label, out / "labels" / split / f"{image.stem}.txt", args.link_mode)

    write_yolo_yaml(Path("data/drone_dataset_uav_all.yaml"), out, "images/all", "images/all", {0: "drone"})
    write_yolo_yaml(Path("data/drone_dataset_uav_split.yaml"), out, "images/train", "images/val", {0: "drone"})

    summary = [
        "# Drone Dataset (UAV) Prepared Summary",
        "",
        "Source: Drone Dataset (UAV) by Mehdi Ozel on Kaggle",
        "Kaggle URL: https://www.kaggle.com/datasets/dasmehdixtr/drone-dataset-uav",
        "GitHub URL: https://github.com/dasmehdix/drone-dataset",
        "",
        f"Image/label pairs: {len(pairs)}",
        f"Train split: {len(train_pairs)}",
        f"Validation split: {len(val_pairs)}",
        "Class mapping: 0 = drone",
        f"Split rule: filename-sorted deterministic split, first {args.train_count} for train.",
        "",
    ]
    (out / "SOURCE.md").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    return 0


def convert_dut_xml(xml_path: Path, label_path: Path) -> None:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing size in {xml_path}")
    w_img = float(size.findtext("width", "0"))
    h_img = float(size.findtext("height", "0"))
    rows = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None or w_img <= 0 or h_img <= 0:
            continue
        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))
        xmin, xmax = sorted((max(0, xmin), min(w_img, xmax)))
        ymin, ymax = sorted((max(0, ymin), min(h_img, ymax)))
        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 1 or bh <= 1:
            continue
        xc = (xmin + xmax) / 2 / w_img
        yc = (ymin + ymax) / 2 / h_img
        rows.append(f"0 {xc:.6f} {yc:.6f} {bw / w_img:.6f} {bh / h_img:.6f}")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def prepare_dut_detection(args) -> int:
    iterator = tqdm if tqdm is not None else lambda items, **_: items
    for split in ["train", "val"]:
        xml_dir = args.root / split / "xml"
        label_dir = args.root / split / "labels"
        if not xml_dir.exists():
            raise SystemExit(f"Missing XML directory: {xml_dir}")
        for xml_path in iterator(sorted(xml_dir.glob("*.xml")), desc=f"convert {split}"):
            convert_dut_xml(xml_path, label_dir / f"{xml_path.stem}.txt")
        link = args.root / split / "images"
        target = args.root / split / "img"
        if not link.exists():
            link.symlink_to(target.name, target_is_directory=True)

    write_yolo_yaml(args.out, args.root, "train/images", "val/images", {0: "drone"})
    print(f"Wrote {args.out}")
    return 0


def read_tracking_boxes(path: Path) -> list[tuple[float, float, float, float]]:
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        vals = [float(v) for v in line.replace(",", " ").split()[:4]]
        if len(vals) == 4:
            boxes.append(tuple(vals))
    return boxes


def tracking_yolo_line(box, width: int, height: int) -> str | None:
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return None
    x1 = max(0.0, min(float(width - 1), x))
    y1 = max(0.0, min(float(height - 1), y))
    x2 = max(0.0, min(float(width), x + w))
    y2 = max(0.0, min(float(height), y + h))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    return f"0 {cx:.6f} {cy:.6f} {bw / width:.6f} {bh / height:.6f}\n"


def prepare_tracking_yolo(args) -> int:
    import cv2

    if args.stride < 1:
        raise SystemExit("--stride must be >= 1")
    image_out = args.out_root / "train" / "images"
    label_out = args.out_root / "train" / "labels"
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    candidates = [args.img_root / s for s in args.sequences] if args.sequences else sorted(args.img_root.glob("video*"))
    total = 0
    for seq_dir in candidates:
        gt_file = args.gt_root / f"{seq_dir.name}_gt.txt"
        if not seq_dir.is_dir() or not gt_file.is_file():
            print(f"skip missing {seq_dir.name}")
            continue
        frames = sorted(seq_dir.glob("*.jpg"))
        boxes = read_tracking_boxes(gt_file)
        kept = 0
        for idx, frame_path in enumerate(frames):
            if idx >= len(boxes) or idx % args.stride != 0 or kept >= args.max_per_sequence:
                continue
            x, y, w, h = boxes[idx]
            if w < args.min_box_size or h < args.min_box_size:
                continue
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            height, width = frame.shape[:2]
            line = tracking_yolo_line((x, y, w, h), width, height)
            if line is None:
                continue
            stem = f"{seq_dir.name}_{frame_path.stem}"
            link_or_copy(frame_path, image_out / f"{stem}.jpg", "symlink")
            (label_out / f"{stem}.txt").write_text(line, encoding="utf-8")
            kept += 1
            total += 1
        print(f"{seq_dir.name}: kept={kept}")

    args.yaml_out.write_text(
        "path: /home/jiabao/develop/UAV\n"
        "train:\n"
        "  - data/dut/detection/train/images\n"
        "  - data/tracking_yolo26/train/images\n"
        "val: data/dut/detection/val/images\n"
        "names:\n"
        "  0: drone\n",
        encoding="utf-8",
    )
    print(f"total_tracking_images={total}")
    print(f"yaml={args.yaml_out}")
    return 0


def existing_image_dir(path: Path) -> bool:
    if not path.exists():
        return False
    return any(path.glob("*.jpg")) or any(path.glob("*.jpeg")) or any(path.glob("*.png"))


def label_dir_for(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    if "images" not in parts:
        raise ValueError(f"Cannot infer label directory from {image_dir}")
    parts[parts.index("images")] = "labels"
    return Path(*parts)


def reset_combined_dir(path: Path) -> None:
    resolved = path.resolve()
    expected_parent = (Path.cwd() / "data").resolve()
    if not str(resolved).startswith(str(expected_parent)):
        raise SystemExit(f"Refusing to rebuild outside data/: {path}")
    if path.exists():
        shutil.rmtree(path)


def copy_yolo_pairs(source_name: str, image_dir: Path, split: str, out_root: Path, mode: str) -> int:
    label_dir = label_dir_for(image_dir)
    if not image_dir.exists() or not label_dir.exists():
        print(f"skip missing {source_name}: images={image_dir} labels={label_dir}")
        return 0

    count = 0
    for image in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            continue
        stem = f"{source_name}_{image.stem}"
        link_or_copy(image, out_root / "images" / split / f"{stem}{image.suffix.lower()}", mode)
        link_or_copy(label, out_root / "labels" / split / f"{stem}.txt", mode)
        count += 1
    print(f"use {source_name} {split}: {count} pairs")
    return count


def write_combined_yolo26(args) -> int:
    """Build one concrete YOLO dataset using every locally prepared UAV source."""
    if args.rebuild:
        reset_combined_dir(args.output)

    train_count = 0
    val_count = 0
    train_count += copy_yolo_pairs("dut_det", Path("data/dut/detection/train/images"), "train", args.output, args.link_mode)
    train_count += copy_yolo_pairs("dut_track", Path("data/tracking_yolo26/train/images"), "train", args.output, args.link_mode)
    train_count += copy_yolo_pairs("external_uav", Path("data/external/drone_dataset_uav/images/train"), "train", args.output, args.link_mode)
    val_count += copy_yolo_pairs("dut_det", Path("data/dut/detection/val/images"), "val", args.output, args.link_mode)
    val_count += copy_yolo_pairs("external_uav", Path("data/external/drone_dataset_uav/images/val"), "val", args.output, args.link_mode)

    if train_count <= 0:
        raise SystemExit("No training sources found. Prepare DUT/external datasets first.")
    if val_count <= 0:
        raise SystemExit("No validation sources found. Prepare DUT/external datasets first.")

    write_yolo_yaml(args.out, args.output, "images/train", "images/val", {0: "drone"})
    summary = [
        "# YOLO26 Counter-UAV Combined Dataset",
        "",
        f"Train image/label pairs: {train_count}",
        f"Validation image/label pairs: {val_count}",
        "",
        "Included sources:",
        "- DUT detection train/val",
        "- DUT tracking ground-truth frames converted to YOLO detection labels",
        "- Drone Dataset (UAV) train/val",
        "",
        "External source folders under `data/external_sources/` are documented but not counted here unless their images and labels are locally prepared.",
    ]
    (args.output / "SOURCE.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"train_pairs={train_count} val_pairs={val_count}")
    print(f"Wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    external = sub.add_parser("external-uav", help="Prepare the Kaggle Drone Dataset (UAV).")
    external.add_argument("--source", type=Path, default=None)
    external.add_argument("--output", type=Path, default=Path("data/external/drone_dataset_uav"))
    external.add_argument("--train-count", type=int, default=1012)
    external.add_argument("--link-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    external.set_defaults(func=prepare_external_uav)

    dut = sub.add_parser("dut-detection", help="Convert DUT Anti-UAV detection XML to YOLO labels.")
    dut.add_argument("--root", type=Path, default=Path("data/dut/detection"))
    dut.add_argument("--out", type=Path, default=Path("data/dut/dut_drone.yaml"))
    dut.set_defaults(func=prepare_dut_detection)

    tracking = sub.add_parser("tracking-yolo", help="Build a YOLO detection set from DUT tracking GT.")
    tracking.add_argument("--img-root", type=Path, default=Path("data/dut/tracking/Anti-UAV-Tracking-V0"))
    tracking.add_argument("--gt-root", type=Path, default=Path("data/dut/tracking/Anti-UAV-Tracking-V0GT"))
    tracking.add_argument("--out-root", type=Path, default=Path("data/tracking_yolo26"))
    tracking.add_argument("--sequences", nargs="*", default=None)
    tracking.add_argument("--stride", type=int, default=3)
    tracking.add_argument("--max-per-sequence", type=int, default=600)
    tracking.add_argument("--min-box-size", type=int, default=3)
    tracking.add_argument("--yaml-out", type=Path, default=Path("data/yolo26_dut_plus_tracking.yaml"))
    tracking.set_defaults(func=prepare_tracking_yolo)

    combined = sub.add_parser("combined-yolo26", help="Build one concrete YOLO26 dataset from all locally prepared UAV datasets.")
    combined.add_argument("--output", type=Path, default=Path("data/combined_yolo26"))
    combined.add_argument("--out", type=Path, default=Path("data/yolo26_counter_uav_all.yaml"))
    combined.add_argument("--link-mode", choices=["hardlink", "symlink", "copy"], default="symlink")
    combined.add_argument("--rebuild", action=argparse.BooleanOptionalAction, default=True)
    combined.set_defaults(func=write_combined_yolo26)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
