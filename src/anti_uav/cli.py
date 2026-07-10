"""Unified command line interface for Anti-UAV research workflows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, validate_experiment
from .detection import CANDIDATES, evaluate_detector, export_detector, train_detector
from .manifest import build_manifest, inventory_original_datasets
from .reporting import aggregate_benchmarks
from .search import run_tracking_grid
from .tracking import MOT_ALGORITHMS, evaluate_tracking
from .verification import verify_delivery


ROOT = Path(__file__).resolve().parents[2]


def _print(value) -> int:
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


def data_inventory(args) -> int:
    return _print(inventory_original_datasets(args.root))


def data_build(args) -> int:
    config = load_config(args.config)
    external = config.get("sources", {}).get("external_uav", {})
    seed = args.seed if args.seed is not None else int(external.get("split_seed", 42))
    train_ratio = float(external.get("train_ratio", 0.8))
    return _print(
        build_manifest(
            args.root,
            args.output,
            seed=seed,
            external_train_ratio=train_ratio,
            workers=args.workers,
        )
    )


def train_command(args) -> int:
    config = validate_experiment(load_config(args.config))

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
    return _print(
        evaluate_detector(
            args.root,
            name=args.name,
            weights=args.weights,
            data_yaml=args.data,
            val_images=args.val_images,
            output=args.output,
            imgsz=args.imgsz,
            device=args.device,
            samples=args.samples,
            warmup=args.warmup,
            size_samples=args.size_samples,
        )
    )


def tracking_eval_command(args) -> int:
    return _print(
        evaluate_tracking(
            args.root,
            weights=args.weights,
            algorithm=args.algorithm,
            manifest_path=args.manifest,
            sequences=args.sequences,
            output=args.output,
            video_dir=args.video_dir,
            max_frames=args.max_frames,
            imgsz=args.imgsz,
            device=args.device,
            high_thresh=args.track_high_thresh,
            new_thresh=args.new_track_thresh,
            buffer=args.track_buffer,
            reacquire_interval=args.reacquire_interval,
            lost_min_conf=args.lost_min_conf,
            max_center_shift_ratio=args.max_center_shift_ratio,
        )
    )


def tracking_grid_command(args) -> int:
    result = run_tracking_grid(
        args.root,
        weights=args.weights,
        manifest=args.manifest,
        config_path=args.config,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
        imgsz=args.imgsz,
        device=args.device,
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
    args.video_dir = args.output_dir
    return tracking_eval_command(args)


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
    p.add_argument("--config", type=Path, default=ROOT / "config/datasets/original_two.yaml")
    p.add_argument("--seed", type=int, default=None, help="Override external UAV split seed from config")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=data_build)

    train = sub.add_parser("train")
    train_sub = train.add_subparsers(dest="train_command", required=True)
    p = train_sub.add_parser("detector")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/lightweight_detection.yaml")
    p.add_argument("--candidate", choices=sorted(CANDIDATES), required=True)
    p.add_argument("--data", type=Path, default=ROOT / "outputs/dataset/original_two_datasets.yaml")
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
    p.set_defaults(func=tracking_eval_command)
    p = eval_sub.add_parser("tracking-grid")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "outputs/dataset/data_manifest.jsonl")
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/lightweight_tracking.yaml")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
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
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/showcase")
    p.set_defaults(func=showcase_command)

    p = sub.add_parser("report")
    p.add_argument("--benchmark-dir", type=Path, default=ROOT / "benchmarks/latest")
    p.add_argument("--output-json", type=Path, default=ROOT / "benchmarks/latest/summary.json")
    p.add_argument("--output-markdown", type=Path, default=ROOT / "outputs/benchmark_report.md")
    p.set_defaults(func=report_command)

    p = sub.add_parser("verify")
    p.add_argument("--root", type=Path, default=ROOT)
    p.set_defaults(func=verify_command)
    return parser


def _add_detection_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "outputs/dataset/original_two_datasets.yaml")
    parser.add_argument("--val-images", type=Path, default=ROOT / "outputs/dataset/val_images.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--size-samples", type=int, default=1000)


def _add_tracking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--algorithm", choices=["kcf", *sorted(MOT_ALGORITHMS)], required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/dataset/data_manifest.jsonl")
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--track-high-thresh", type=float, default=0.25)
    parser.add_argument("--new-track-thresh", type=float, default=0.25)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--reacquire-interval", type=int, default=30)
    parser.add_argument("--lost-min-conf", type=float, default=0.35)
    parser.add_argument("--max-center-shift-ratio", type=float, default=0.28)


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)
