"""Unified command line interface for Anti-UAV research workflows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, validate_detection_config, validate_tracking_config
from .detection import CANDIDATES, evaluate_detector, export_detector, train_detector
from .manifest import build_manifest, inventory_original_datasets
from .reporting import aggregate_benchmarks
from .search import run_tracking_grid
from .tracking import MOT_ALGORITHMS, evaluate_tracking, track_video
from .verification import verify_delivery


ROOT = Path(__file__).resolve().parents[2]


def _print(value) -> int:
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


def data_inventory(args) -> int:
    return _print(inventory_original_datasets(args.root))


def data_build(args) -> int:
    if args.seed is not None:
        raise ValueError("--seed is no longer supported: detection datasets must use predefined train/val splits")
    return _print(
        build_manifest(
            args.root,
            args.output,
            config_path=args.config,
            workers=args.workers,
        )
    )


def train_command(args) -> int:
    config = validate_detection_config(load_config(args.config))
    if args.candidate not in config["models"]:
        raise ValueError(f"candidate {args.candidate!r} is not enabled in detection.yaml models")

    def value(name):
        override = getattr(args, name)
        return override if override is not None else config[name]

    return _print(
        train_detector(
            args.root,
            candidate=args.candidate,
            data_yaml=args.data,
            dataset_manifest=args.manifest,
            seed=int(value("seed")),
            epochs=int(value("epochs")),
            imgsz=int(value("imgsz")),
            batch=int(value("batch")),
            patience=int(value("patience")),
            device=str(value("device")),
            optimizer=str(config.get("optimizer", "auto")),
            amp=bool(config.get("amp", True)),
            deterministic=bool(config.get("deterministic", True)),
            close_mosaic=int(config.get("close_mosaic", 3)),
        )
    )


def detection_eval_command(args) -> int:
    config = validate_detection_config(load_config(args.config))
    evaluation = config["evaluation"]

    def value(name):
        override = getattr(args, name)
        if override is not None:
            return override
        return evaluation[name] if name in evaluation else config[name]

    return _print(
        evaluate_detector(
            args.root,
            name=args.name,
            weights=args.weights,
            data_yaml=args.data,
            val_images=args.val_images,
            output=args.output,
            imgsz=int(value("imgsz")),
            device=str(value("device")),
            samples=int(value("samples")),
            warmup=int(value("warmup")),
            size_samples=int(value("size_samples")),
        )
    )


def tracking_eval_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    if args.algorithm not in config["trackers"]:
        raise ValueError(f"algorithm {args.algorithm!r} is not enabled in tracking.yaml trackers")
    runtime = config["runtime"]
    mot_output_mode = args.mot_output_mode or runtime.get("mot_output_mode", "baseline")
    if mot_output_mode == "single_target" and "single_target" not in config:
        raise ValueError("single_target mode requires a single_target config section")
    sequence_group = getattr(args, "sequence_group", "evaluation_sequences")
    if sequence_group == "evaluation_sequences" and sequence_group not in config:
        sequence_group = "test_sequences"
    sequences = args.sequences if args.sequences is not None else list(config[sequence_group])
    output = args.output
    if output is None:
        if sequence_group == "showcase_sequences":
            version = getattr(args, "version", "baseline")
            output = args.root / "outputs/intermediate/showcase" / args.algorithm / version / "metrics.json"
        else:
            output = args.root / "outputs/results/benchmark/tracking" / f"{args.weights.stem}-{args.algorithm}-test.json"

    parameter_names = (
        ("reacquire_interval", "lost_min_conf", "max_center_shift_ratio")
        if args.algorithm == "kcf"
        else ("track_high_thresh", "new_track_thresh", "track_buffer")
    )
    frozen = config["frozen_parameters"].get(args.algorithm, {})
    if not isinstance(frozen, dict):
        raise ValueError(f"frozen_parameters.{args.algorithm} must be a mapping")
    resolved = {}
    missing = []
    for name in parameter_names:
        override = getattr(args, name)
        config_name = {"track_high_thresh": "high_thresh", "new_track_thresh": "new_thresh", "track_buffer": "buffer"}.get(
            name, name
        )
        if override is not None:
            resolved[config_name] = override
        elif config_name in frozen:
            resolved[config_name] = frozen[config_name]
        else:
            missing.append(config_name)
    if missing:
        raise ValueError(
            f"No complete frozen parameters for {args.algorithm}; missing {missing}. "
            "Run validation search, write the selected parameters to tracking.yaml, or provide explicit CLI overrides."
        )

    return _print(
        evaluate_tracking(
            args.root,
            weights=args.weights,
            algorithm=args.algorithm,
            manifest_path=args.manifest,
            sequences=sequences,
            output=output,
            video_dir=args.video_dir,
            max_frames=int(args.max_frames if args.max_frames is not None else runtime["max_frames"]),
            imgsz=int(args.imgsz if args.imgsz is not None else runtime["imgsz"]),
            device=str(args.device if args.device is not None else runtime["device"]),
            single_target=config.get("single_target") if mot_output_mode == "single_target" else None,
            protocol=config.get("protocol"),
            experiment_config=args.config,
            **resolved,
        )
    )


def tracking_grid_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    runtime = config["runtime"]
    result = run_tracking_grid(
        args.root,
        weights=args.weights,
        manifest=args.manifest,
        config_path=args.config,
        output_dir=args.output_dir,
        max_frames=int(args.max_frames if args.max_frames is not None else runtime["max_frames"]),
        imgsz=int(args.imgsz if args.imgsz is not None else runtime["imgsz"]),
        device=str(args.device if args.device is not None else runtime["device"]),
    )
    return _print({"weights": result["weights"], "best_by_algorithm": result["best_by_algorithm"]})


def export_command(args) -> int:
    return _print(export_detector(args.weights, args.output_dir, imgsz=args.imgsz, device=args.device))


def report_command(args) -> int:
    result = aggregate_benchmarks(args.benchmark_dir, args.output_json, args.output_markdown)
    return _print({"detection_runs": len(result["detection"]), "tracking_runs": len(result["tracking"])})


def verify_command(args) -> int:
    return _print(verify_delivery(args.root))


def showcase_command(args) -> int:
    if args.output_dir is None:
        args.output_dir = args.root / "outputs/intermediate/showcase" / args.algorithm / args.version / "raw"
    args.video_dir = args.output_dir
    return tracking_eval_command(args)


def video_tracking_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    runtime = config["runtime"]
    frozen = config["frozen_parameters"]["ocsort"]
    return _print(
        track_video(
            args.root,
            source=args.source,
            output=args.output,
            weights=args.weights,
            imgsz=int(runtime["imgsz"]),
            device=str(runtime["device"]),
            high_thresh=float(frozen["high_thresh"]),
            new_thresh=float(frozen["new_thresh"]),
            buffer=int(frozen["buffer"]),
            single_target=None,
        )
    )


def benchmark_command(args) -> int:
    return detection_eval_command(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(root=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    p = data_sub.add_parser("inventory")
    p.add_argument("--root", type=Path, default=ROOT)
    p.set_defaults(func=data_inventory)
    p = data_sub.add_parser("build-manifest")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/dataset")
    p.add_argument("--config", type=Path, default=ROOT / "config/datasets/detection.yaml")
    p.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=data_build)

    train = sub.add_parser("train")
    train_sub = train.add_subparsers(dest="train_command", required=True)
    p = train_sub.add_parser("detector")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/detection.yaml")
    p.add_argument("--candidate", choices=sorted(CANDIDATES), required=True)
    p.add_argument("--data", type=Path, default=ROOT / "outputs/dataset/detection_datasets.yaml")
    p.add_argument("--manifest", type=Path, default=ROOT / "outputs/dataset/data_manifest.jsonl")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(func=train_command)

    evaluate = sub.add_parser("eval")
    eval_sub = evaluate.add_subparsers(dest="eval_command", required=True)
    p = eval_sub.add_parser("detection")
    _add_detection_eval_args(p)
    p.set_defaults(func=detection_eval_command)
    p = eval_sub.add_parser("tracking")
    _add_tracking_args(p)
    p.set_defaults(sequence_group="evaluation_sequences")
    p.set_defaults(func=tracking_eval_command)
    p = eval_sub.add_parser("tracking-grid")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "outputs/dataset/data_manifest.jsonl")
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(func=tracking_grid_command)

    p = sub.add_parser("benchmark")
    _add_detection_eval_args(p)
    p.set_defaults(func=benchmark_command)

    p = sub.add_parser("export")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/exports")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.set_defaults(func=export_command)

    p = sub.add_parser("showcase")
    _add_tracking_args(p)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--version", default="baseline")
    p.set_defaults(sequence_group="showcase_sequences")
    p.set_defaults(func=showcase_command)

    p = sub.add_parser("track-video")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=video_tracking_command)

    p = sub.add_parser("report")
    p.add_argument("--benchmark-dir", type=Path, default=ROOT / "outputs/results/benchmark")
    p.add_argument("--output-json", type=Path, default=ROOT / "outputs/results/benchmark/summary.json")
    p.add_argument("--output-markdown", type=Path, default=ROOT / "outputs/reports/benchmark.md")
    p.set_defaults(func=report_command)

    p = sub.add_parser("verify")
    p.add_argument("--root", type=Path, default=ROOT)
    p.set_defaults(func=verify_command)
    return parser


def _add_detection_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiments/detection.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "outputs/dataset/detection_datasets.yaml")
    parser.add_argument("--val-images", type=Path, default=ROOT / "outputs/dataset/val_images.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--size-samples", type=int, default=None)


def _add_tracking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--algorithm", choices=["kcf", *sorted(MOT_ALGORITHMS)], required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/dataset/data_manifest.jsonl")
    parser.add_argument("--sequences", nargs="+", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--track-high-thresh", type=float, default=None)
    parser.add_argument("--new-track-thresh", type=float, default=None)
    parser.add_argument("--track-buffer", type=int, default=None)
    parser.add_argument("--reacquire-interval", type=int, default=None)
    parser.add_argument("--lost-min-conf", type=float, default=None)
    parser.add_argument("--max-center-shift-ratio", type=float, default=None)
    parser.add_argument("--mot-output-mode", choices=["baseline", "single_target"], default=None)


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)
