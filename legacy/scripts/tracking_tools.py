#!/usr/bin/env python3
"""Video generation and detector-assisted tracking commands."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    YOLO = None

from common import config_default, load_yaml_config


DEFAULT_CONFIG = Path("config/tracking_best_model.yaml")
PATH_DEFAULT_KEYS = {"img_root", "gt_root", "output_dir"}


def require_cv2() -> None:
    if cv2 is None:
        raise SystemExit("OpenCV is required for tracking commands. Install the project environment first.")


def require_numpy() -> None:
    if np is None:
        raise SystemExit("NumPy is required for comparison videos. Install the project environment first.")


def require_yolo() -> None:
    if YOLO is None:
        raise SystemExit("ultralytics is required for detector-assisted tracking. Install the project environment first.")


def create_tracker(name: str):
    require_cv2()
    legacy = getattr(cv2, "legacy", None)
    ctor = {"kcf": "TrackerKCF_create", "csrt": "TrackerCSRT_create", "mosse": "TrackerMOSSE_create"}[name]
    if hasattr(cv2, ctor):
        return getattr(cv2, ctor)()
    if legacy is not None and hasattr(legacy, ctor):
        return getattr(legacy, ctor)()
    raise RuntimeError(f"OpenCV tracker unavailable: {name}")


def read_boxes(path: Path) -> list[tuple[int, int, int, int]]:
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        vals = [float(v) for v in line.replace(",", " ").split()[:4]]
        if len(vals) != 4:
            continue
        x, y, w, h = vals
        boxes.append((int(round(x)), int(round(y)), int(round(w)), int(round(h))))
    return boxes


def first_valid(boxes):
    for i, box in enumerate(boxes):
        x, y, w, h = box
        if w > 2 and h > 2:
            return i, box
    raise ValueError("No valid box in GT")


def resize_frame_with_scale(frame, width: int):
    if width <= 0 or frame.shape[1] <= width:
        return frame, 1.0
    scale = width / frame.shape[1]
    height = int(round(frame.shape[0] * scale))
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return resized, scale


def resize_frame(frame, width: int):
    return resize_frame_with_scale(frame, width)[0]


def scale_box(box, scale: float):
    if scale == 1.0:
        return box
    return tuple(int(round(v * scale)) for v in box)


def sanitize_box(box, shape):
    h_img, w_img = shape[:2]
    x, y, w, h = [int(round(float(v))) for v in box]
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = max(1, min(w, w_img - x))
    h = max(1, min(h, h_img - y))
    return x, y, w, h


def box_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def center_distance_ratio(a, b, shape) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
    diag = (shape[0] ** 2 + shape[1] ** 2) ** 0.5
    return (((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5) / diag if diag > 0 else 0.0


def box_shape_ok(box, shape, args) -> bool:
    _, _, w, h = box
    area_ratio = (w * h) / float(shape[0] * shape[1])
    aspect = w / float(h) if h > 0 else 0.0
    return (
        getattr(args, "min_box_area_ratio", 0.0) <= area_ratio <= getattr(args, "max_box_area_ratio", 1.0)
        and getattr(args, "min_aspect", 0.0) <= aspect <= getattr(args, "max_aspect", 999.0)
    )


def draw(frame, box, ok, idx, tracker_name, seq, algorithm_tag=None):
    color = (40, 220, 80) if ok else (0, 0, 255)
    if box is not None:
        x, y, w, h = sanitize_box(box, frame.shape)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label = algorithm_tag or tracker_name.upper()
    cv2.putText(
        frame,
        f"{label} | {seq} | frame {idx} | {'TRACKED' if ok else 'SEARCHING'}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )
    return frame


def detector_predict_args(args):
    predict_args = {
        "imgsz": args.det_imgsz,
        "conf": args.det_conf,
        "iou": args.det_iou,
        "max_det": args.det_max_det,
        "verbose": False,
    }
    if args.det_device is not None:
        predict_args["device"] = args.det_device
    if args.det_half:
        predict_args["half"] = True
    return predict_args


def detect_box(model, frame, fallback_box, args, prior_box=None, periodic=False, initial=False):
    if model is None:
        return fallback_box, "gt"
    result = model.predict(frame, **detector_predict_args(args))[0]
    if len(result.boxes) == 0:
        return fallback_box, "tracker-fallback" if periodic else "gt-fallback"

    candidates = []
    for det in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in det.xyxy[0].tolist()]
        det_box = sanitize_box((x1, y1, x2 - x1, y2 - y1), frame.shape)
        conf = float(det.conf[0])
        if not box_shape_ok(det_box, frame.shape, args):
            continue
        overlap = box_iou(det_box, prior_box) if prior_box is not None else 0.0
        shift = center_distance_ratio(det_box, prior_box, frame.shape) if prior_box is not None else 0.0
        if periodic and prior_box is not None and shift > getattr(args, "max_center_shift_ratio", 1.0):
            continue
        candidates.append((conf + 0.5 * overlap - 0.25 * shift, conf, overlap, shift, det_box))

    if not candidates:
        return fallback_box, "shape-filtered-fallback" if periodic else "shape-filtered-gt-fallback"

    _, conf, overlap, shift, best_box = max(candidates, key=lambda item: item[0])
    min_conf = getattr(args, "periodic_min_conf", 0.0) if periodic else getattr(args, "lost_min_conf", 0.0)
    if initial:
        min_conf = getattr(args, "init_min_conf", min_conf)
    if conf < min_conf:
        return fallback_box, f"conf-filtered-conf{conf:.2f}-min{min_conf:.2f}"
    if periodic and prior_box is not None and overlap < args.reacquire_min_iou:
        return fallback_box, f"tracker-kept-conf{conf:.2f}-iou{overlap:.2f}"
    return best_box, f"detector-conf{conf:.2f}-iou{overlap:.2f}-shift{shift:.2f}"


def reset_tracker(name: str, frame, box):
    tracker = create_tracker(name)
    tracker.init(frame, tuple(sanitize_box(box, frame.shape)))
    return tracker


def add_detector_tracking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tracker", choices=["kcf", "csrt", "mosse"], default="kcf")
    parser.add_argument("--detector-weights", default="models/drone_v3.pt")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-iou", type=float, default=0.7)
    parser.add_argument("--det-imgsz", type=int, default=640)
    parser.add_argument("--det-device", default=None)
    parser.add_argument("--det-half", action="store_true")
    parser.add_argument("--det-max-det", type=int, default=5)
    parser.add_argument("--reacquire-interval", type=int, default=30)
    parser.add_argument("--reacquire-min-iou", type=float, default=0.02)
    parser.add_argument("--init-min-conf", type=float, default=0.35)
    parser.add_argument("--lost-min-conf", type=float, default=0.45)
    parser.add_argument("--periodic-min-conf", type=float, default=0.30)
    parser.add_argument("--min-box-area-ratio", type=float, default=0.00001)
    parser.add_argument("--max-box-area-ratio", type=float, default=0.08)
    parser.add_argument("--min-aspect", type=float, default=0.25)
    parser.add_argument("--max-aspect", type=float, default=8.0)
    parser.add_argument("--max-center-shift-ratio", type=float, default=0.28)
    parser.add_argument(
        "--detector-only-init",
        action="store_true",
        help="Initialize only from detector output; never read GT boxes during inference.",
    )
    parser.add_argument("--algorithm-tag", default=None, help="Algorithm label burned into every output frame.")


def run_dut_sequence(seq_dir: Path, gt_file: Path, out_file: Path, args, detector=None) -> None:
    frames = sorted(seq_dir.glob("*.jpg"))
    if args.detector_only_init:
        start, box = 0, None
    else:
        boxes = read_boxes(gt_file)
        start, box = first_valid(boxes)
    frame_limit = args.max_frames if args.max_frames > 0 else len(frames)
    frames = frames[start : start + frame_limit]
    if not frames:
        raise ValueError(f"No frames for {seq_dir}")
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise ValueError(f"Cannot read {frames[0]}")
    first, scale = resize_frame_with_scale(first, args.resize_width)
    if box is not None:
        box = sanitize_box(scale_box(box, scale), first.shape)
    h, w = first.shape[:2]
    box, source = detect_box(detector, first, box, args, initial=True)
    print(f"  init={source} box={box}")
    tracker = reset_tracker(args.tracker, first, box) if box is not None else None
    out_file.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer {out_file}")
    det_runs = 1 if detector is not None else 0
    t0 = time.perf_counter()
    try:
        writer.write(
            draw(
                first.copy(), box, tracker is not None, start + 1, args.tracker, seq_dir.name, args.algorithm_tag
            )
        )
        for offset, frame_path in enumerate(frames[1:], start=1):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            frame = resize_frame(frame, args.resize_width)
            if tracker is None:
                box, source = detect_box(detector, frame, None, args, initial=True)
                det_runs += 1
                ok = box is not None
                if ok:
                    tracker = reset_tracker(args.tracker, frame, box)
            else:
                ok, box = tracker.update(frame)
                box = sanitize_box(box, frame.shape)
            should_detect = detector is not None and (
                tracker is not None
                and (not ok or (args.reacquire_interval > 0 and offset % args.reacquire_interval == 0))
            )
            if should_detect:
                det_runs += 1
                prior = box if ok else None
                new_box, source = detect_box(detector, frame, box, args, prior_box=prior, periodic=bool(ok))
                if source.startswith("detector"):
                    box = sanitize_box(new_box, frame.shape)
                    ok = True
                    tracker = reset_tracker(args.tracker, frame, box)
            writer.write(
                draw(frame, box, bool(ok), start + offset + 1, args.tracker, seq_dir.name, args.algorithm_tag)
            )
    finally:
        writer.release()
    elapsed = time.perf_counter() - t0
    print(f"  frames={len(frames)} det_runs={det_runs} elapsed_s={elapsed:.2f} fps={len(frames) / elapsed:.1f}")


def dut_videos(args) -> int:
    require_cv2()
    require_yolo()
    candidates = [args.img_root / name for name in args.sequences] if args.sequences else sorted(args.img_root.glob("video*"))
    seqs = []
    missing = []
    for seq_dir in candidates:
        gt = args.gt_root / f"{seq_dir.name}_gt.txt"
        if seq_dir.exists() and gt.exists():
            seqs.append((seq_dir, gt))
        else:
            missing.append(seq_dir.name)
    if missing:
        raise SystemExit(f"Missing sequences or GT: {missing}")
    if len(seqs) < args.num_videos:
        raise SystemExit(f"Need {args.num_videos} sequences, found {len(seqs)}")
    detector = YOLO(args.detector_weights) if args.detector_weights else None
    for i, (seq_dir, gt) in enumerate(seqs[: args.num_videos], start=1):
        stem = f"counter_uav_tracking_{i}" if not args.algorithm_tag else args.algorithm_tag.lower().replace(" + ", "_").replace(" ", "_")
        out = args.output_dir / f"{stem}_{seq_dir.name}.mp4"
        print(f"{seq_dir} -> {out}")
        run_dut_sequence(seq_dir, gt, out, args, detector)
    return 0


def fallback_box(frame):
    h, w = frame.shape[:2]
    side = max(12, min(w, h) // 20)
    return (w // 2 - side // 2, h // 2 - side // 2, side, side)


def single_video(args) -> int:
    require_cv2()
    require_yolo()
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source video: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    model = YOLO(args.detector_weights)

    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"No frames in source video: {args.source}")
    frame = resize_frame(frame, args.resize_width)
    h, w = frame.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Cannot open writer: {args.output}")

    tracker = None
    box = fallback_box(frame)
    tracked = False
    det_runs = 0
    count = 0
    t0 = time.perf_counter()
    try:
        while ok:
            frame = resize_frame(frame, args.resize_width)
            if tracker is not None:
                tracked, box = tracker.update(frame)
            should_detect = (
                tracker is None
                or not tracked
                or (args.reacquire_interval > 0 and count % args.reacquire_interval == 0)
            )
            if should_detect:
                det_runs += 1
                prior = box if tracker is not None and tracked else None
                new_box, source = detect_box(
                    model,
                    frame,
                    box,
                    args,
                    prior_box=prior,
                    periodic=prior is not None,
                    initial=tracker is None,
                )
                if source.startswith("detector"):
                    box = new_box
                    tracker = reset_tracker(args.tracker, frame, box)
                    tracked = True
            writer.write(draw(frame.copy(), box, tracked, count + 1, args.tracker, args.source.stem))
            count += 1
            if args.max_frames and count >= args.max_frames:
                break
            ok, frame = cap.read()
    finally:
        writer.release()
        cap.release()
    elapsed = time.perf_counter() - t0
    print(f"output={args.output} frames={count} det_runs={det_runs} elapsed_s={elapsed:.2f} fps={count / elapsed:.1f}")
    return 0


def raw_sequence(args) -> int:
    require_cv2()
    frames = sorted(args.sequence_dir.glob("*.jpg"))[: args.max_frames]
    if not frames:
        raise SystemExit(f"No jpg frames found in {args.sequence_dir}")
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise SystemExit(f"Cannot read {frames[0]}")
    first = resize_frame(first, args.resize_width)
    h, w = first.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Cannot open writer {args.output}")
    count = 0
    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            writer.write(resize_frame(frame, args.resize_width))
            count += 1
    finally:
        writer.release()
    print(f"raw_video={args.output} frames={count} fps={args.fps}")
    return 0


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    return cap


def resize_to_height(frame, height: int):
    if frame.shape[0] == height:
        return frame
    width = int(round(frame.shape[1] * height / frame.shape[0]))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def draw_label(frame, text: str):
    pad = 8
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (0, 0), (tw + pad * 2, th + pad * 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (pad, th + pad), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def compare_videos(args) -> int:
    require_cv2()
    require_numpy()
    raw_cap = open_video(args.raw)
    tracked_cap = open_video(args.tracked)
    raw_fps = raw_cap.get(cv2.CAP_PROP_FPS) or 0.0
    tracked_fps = tracked_cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = args.fps or raw_fps or tracked_fps or 25.0

    ok_raw, raw = raw_cap.read()
    ok_tracked, tracked = tracked_cap.read()
    if not ok_raw or not ok_tracked:
        raise SystemExit("Input videos have no paired frames")

    target_h = min(raw.shape[0], tracked.shape[0])
    raw = draw_label(resize_to_height(raw, target_h), args.left_label)
    tracked = draw_label(resize_to_height(tracked, target_h), args.right_label)
    combined = np.hstack([raw, tracked])
    h, w = combined.shape[:2]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Cannot open writer: {args.output}")

    count = 0
    try:
        while ok_raw and ok_tracked:
            if args.max_frames and count >= args.max_frames:
                break
            if count > 0:
                raw = draw_label(resize_to_height(raw, target_h), args.left_label)
                tracked = draw_label(resize_to_height(tracked, target_h), args.right_label)
                combined = np.hstack([raw, tracked])
            writer.write(combined)
            count += 1
            ok_raw, raw = raw_cap.read()
            ok_tracked, tracked = tracked_cap.read()
    finally:
        writer.release()
        raw_cap.release()
        tracked_cap.release()

    print(f"comparison_video={args.output} frames={count} fps={fps:.2f} size_mb={args.output.stat().st_size/1024**2:.1f}")
    return 0


def evaluate_tracking(args) -> int:
    require_cv2()
    require_yolo()
    seq_dir = args.img_root / args.sequence
    gt_file = args.gt_root / f"{args.sequence}_gt.txt"
    frames = sorted(seq_dir.glob("*.jpg"))
    boxes = read_boxes(gt_file)
    start, box = first_valid(boxes)
    frame_paths = frames[start : start + args.max_frames]
    gt_boxes = boxes[start : start + args.max_frames]
    if not frame_paths:
        raise SystemExit(f"No frames for {args.sequence}")

    detector = YOLO(args.detector_weights)
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise SystemExit(f"Cannot read {frame_paths[0]}")
    first, scale = resize_frame_with_scale(first, args.resize_width)
    box = sanitize_box(scale_box(box, scale), first.shape)
    box, source = detect_box(detector, first, box, args, initial=True)
    tracker = reset_tracker(args.tracker, first, box)

    ious = []
    bad = 0
    det_runs = 1
    detector_accepts = 1 if source.startswith("detector") else 0
    t0 = time.perf_counter()

    for offset, frame_path in enumerate(frame_paths):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        frame, scale = resize_frame_with_scale(frame, args.resize_width)
        if offset > 0:
            ok, box = tracker.update(frame)
            box = sanitize_box(box, frame.shape)
            should_detect = not ok or (args.reacquire_interval > 0 and offset % args.reacquire_interval == 0)
            if should_detect:
                det_runs += 1
                prior = box if ok else None
                new_box, source = detect_box(detector, frame, box, args, prior_box=prior, periodic=bool(ok))
                if source.startswith("detector"):
                    detector_accepts += 1
                    box = sanitize_box(new_box, frame.shape)
                    tracker = reset_tracker(args.tracker, frame, box)

        gt = sanitize_box(scale_box(gt_boxes[offset], scale), frame.shape)
        iou = box_iou(box, gt)
        ious.append(iou)
        if iou < args.bad_iou:
            bad += 1

    elapsed = time.perf_counter() - t0
    mean_iou = sum(ious) / len(ious) if ious else 0.0
    sorted_ious = sorted(ious)
    p10 = sorted_ious[max(0, int(len(sorted_ious) * 0.10) - 1)] if sorted_ious else 0.0
    row = {
        "sequence": args.sequence,
        "frames": len(ious),
        "detector_runs": det_runs,
        "detector_accepts": detector_accepts,
        "elapsed_s": elapsed,
        "fps": len(ious) / elapsed if elapsed > 0 else 0.0,
        "mean_iou": mean_iou,
        "p10_iou": p10,
        "bad_iou_threshold": args.bad_iou,
        "bad_iou_frames": bad,
        "bad_rate": bad / len(ious) if ious else 0.0,
        "weights": args.detector_weights,
        "tracker": args.tracker,
        "det_imgsz": args.det_imgsz,
    }
    print(f"sequence={args.sequence}")
    print(
        f"frames={row['frames']} det_runs={det_runs} detector_accepts={detector_accepts} "
        f"elapsed_s={elapsed:.2f} fps={row['fps']:.1f}"
    )
    print(
        f"mean_iou={mean_iou:.3f} p10_iou={p10:.3f} "
        f"bad_iou_lt_{args.bad_iou:.2f}={bad} bad_rate={row['bad_rate']:.3f}"
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")
    return 0


def load_dut_video_defaults() -> dict:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    pre.add_argument("--no-config", action="store_true")
    pre_args, _ = pre.parse_known_args()
    return {} if pre_args.no_config else load_yaml_config(pre_args.config)


def build_parser() -> argparse.ArgumentParser:
    config = load_dut_video_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("dut-videos", help="Create final DUT tracking videos from image sequences.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--no-config", action="store_true")
    p.add_argument("--img-root", type=Path, default=config_default(config, "img_root", Path("data/dut/tracking/Anti-UAV-Tracking-V0"), PATH_DEFAULT_KEYS))
    p.add_argument("--gt-root", type=Path, default=config_default(config, "gt_root", Path("data/dut/tracking/Anti-UAV-Tracking-V0GT"), PATH_DEFAULT_KEYS))
    p.add_argument("--output-dir", type=Path, default=config_default(config, "output_dir", Path("outputs/final/videos"), PATH_DEFAULT_KEYS))
    p.add_argument("--num-videos", type=int, default=config_default(config, "num_videos", 3))
    p.add_argument("--sequences", nargs="*", default=config_default(config, "sequences", None))
    p.add_argument("--max-frames", type=int, default=config_default(config, "max_frames", 1500))
    p.add_argument("--fps", type=float, default=config_default(config, "fps", 25.0))
    p.add_argument("--resize-width", type=int, default=config_default(config, "resize_width", 960))
    add_detector_tracking_args(p)
    for action in p._actions:
        if action.dest in config:
            action.default = config_default(config, action.dest, action.default, PATH_DEFAULT_KEYS)
    p.set_defaults(func=dut_videos)

    p = sub.add_parser("single-video", help="Track a drone in a normal video.")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resize-width", type=int, default=960)
    p.add_argument("--max-frames", type=int, default=0)
    add_detector_tracking_args(p)
    p.set_defaults(func=single_video)

    p = sub.add_parser("raw-sequence", help="Create a raw video from an image sequence.")
    p.add_argument("--sequence-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=1500)
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--resize-width", type=int, default=960)
    p.set_defaults(func=raw_sequence)

    p = sub.add_parser("compare", help="Create a side-by-side raw-vs-tracked comparison video.")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--tracked", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--fps", type=float, default=0.0)
    p.add_argument("--left-label", default="raw reference")
    p.add_argument("--right-label", default="detector + tracker")
    p.set_defaults(func=compare_videos)

    p = sub.add_parser("evaluate", help="Evaluate detector-assisted tracking against DUT GT.")
    p.add_argument("--sequence", default="video08")
    p.add_argument("--img-root", type=Path, default=Path("data/dut/tracking/Anti-UAV-Tracking-V0"))
    p.add_argument("--gt-root", type=Path, default=Path("data/dut/tracking/Anti-UAV-Tracking-V0GT"))
    p.add_argument("--max-frames", type=int, default=1500)
    p.add_argument("--resize-width", type=int, default=960)
    p.add_argument("--bad-iou", type=float, default=0.20)
    p.add_argument("--json-out", type=Path, default=None)
    add_detector_tracking_args(p)
    p.set_defaults(func=evaluate_tracking)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
