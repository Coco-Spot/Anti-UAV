"""Unified command line interface for Anti-UAV research workflows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, validate_detection_config, validate_tracking_config
from .detection import CANDIDATES, evaluate_detector, export_detector, train_detector
from .manifest import build_manifest, inventory_original_datasets
from .reporting import (
    aggregate_benchmarks,
    select_algorithm_showcase_sequences,
    select_showcase_sequences,
)
from .runtime import ExperimentRunner, sha256_file
from .tracking import (
    BASELINE_ALGORITHMS,
    MOT_ALGORITHMS,
    evaluate_tracking,
    render_saved_tracking_videos,
    track_video,
)
from .verification import verify_delivery


ROOT = Path(__file__).resolve().parents[2]


def _print(value) -> int:
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


def _explicit_overrides(args, names: tuple[str, ...]) -> dict[str, object]:
    return {name: getattr(args, name) for name in names if getattr(args, name, None) is not None}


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

    resolved = {
        **config,
        "candidate": args.candidate,
        "seed": int(value("seed")),
        "epochs": int(value("epochs")),
        "imgsz": int(value("imgsz")),
        "batch": int(value("batch")),
        "patience": int(value("patience")),
        "device": str(value("device")),
    }
    legacy_run_id = f"{args.candidate}-seed{resolved['seed']}"
    runner = ExperimentRunner(
        args.root,
        stage="detection_train",
        resolved_config=resolved,
        config_path=args.config,
        overrides={
            "candidate": args.candidate,
            **_explicit_overrides(args, ("seed", "epochs", "imgsz", "batch", "patience", "device")),
        },
        inputs={"data_yaml": args.data, "dataset_manifest": args.manifest},
        artifacts={
            "weights": args.root / "outputs/models/candidates" / f"{legacy_run_id}.pt",
            "training_directory": args.root / "outputs/runs/detection" / legacy_run_id,
            "training_manifest": args.root / "outputs/manifests" / f"{legacy_run_id}.json",
        },
    )
    result = runner.run(
        lambda: train_detector(
            args.root,
            candidate=args.candidate,
            data_yaml=args.data,
            dataset_manifest=args.manifest,
            seed=resolved["seed"],
            epochs=resolved["epochs"],
            imgsz=resolved["imgsz"],
            batch=resolved["batch"],
            patience=resolved["patience"],
            device=resolved["device"],
            optimizer=str(config.get("optimizer", "auto")),
            amp=bool(config.get("amp", True)),
            deterministic=bool(config.get("deterministic", True)),
            close_mosaic=int(config.get("close_mosaic", 3)),
        )
    )
    return _print(result)


def detection_eval_command(args) -> int:
    config = validate_detection_config(load_config(args.config))
    evaluation = config["evaluation"]

    def value(name):
        override = getattr(args, name)
        if override is not None:
            return override
        return evaluation[name] if name in evaluation else config[name]

    resolved_run = {
        "name": args.name,
        "imgsz": int(value("imgsz")),
        "device": str(value("device")),
        "samples": int(value("samples")),
        "warmup": int(value("warmup")),
        "size_samples": int(value("size_samples")),
    }
    runner = ExperimentRunner(
        args.root,
        stage="detection_eval",
        resolved_config={**config, "run": resolved_run},
        config_path=args.config,
        overrides=_explicit_overrides(args, ("imgsz", "device", "samples", "warmup", "size_samples")),
        inputs={"weights": args.weights, "data_yaml": args.data, "validation_images": args.val_images},
        artifacts={"result": args.output},
    )
    result = runner.run(
        lambda: evaluate_detector(
            args.root,
            name=args.name,
            weights=args.weights,
            data_yaml=args.data,
            val_images=args.val_images,
            output=args.output,
            imgsz=resolved_run["imgsz"],
            device=resolved_run["device"],
            samples=resolved_run["samples"],
            warmup=resolved_run["warmup"],
            size_samples=resolved_run["size_samples"],
        )
    )
    return _print(result)


def tracking_eval_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    configured_weights = (args.root / config["detector"]["weights"]).resolve()
    provided_weights = args.weights
    if not provided_weights.is_absolute():
        provided_weights = args.root / provided_weights
    if provided_weights.resolve() != configured_weights:
        raise ValueError(f"tracking experiment must use the fixed detector weights: {configured_weights}")
    if sha256_file(configured_weights) != config["detector"]["weights_sha256"]:
        raise RuntimeError("Fixed YOLO26s weight hash does not match tracking.yaml")
    args.weights = configured_weights
    enabled_methods = set(config["trackers"]) | set(config.get("baselines", {}))
    if args.algorithm not in enabled_methods:
        raise ValueError(f"algorithm {args.algorithm!r} is not enabled in tracking.yaml")
    runtime = config["runtime"]
    sequence_group = getattr(args, "sequence_group", "evaluation_sequences")
    if sequence_group == "showcase_selection":
        sequences = list(args.sequences)
    else:
        sequences = list(config["evaluation_sequences"])
    output = args.output
    if output is None:
        protocol_version = config["protocol"]["version"]
        if sequence_group == "showcase_selection":
            output = (
                args.root
                / "outputs/intermediate/showcase"
                / args.algorithm
                / protocol_version
                / "metrics.json"
            )
        else:
            output = (
                args.root
                / "outputs/results/benchmark/tracking"
                / args.algorithm
                / protocol_version
                / "metrics.json"
            )

    official_defaults = config["implementation_defaults"].get(args.algorithm)

    resolved_run = {
        "algorithm": args.algorithm,
        "sequence_group": sequence_group,
        "sequences": sequences,
        "mot_output_mode": runtime["mot_output_mode"],
        "imgsz": int(runtime["imgsz"]),
        "device": str(runtime["device"]),
        "max_frames": int(runtime["max_frames"]),
        "detection_confidence": float(runtime["detection_confidence"]),
        "algorithm_defaults": official_defaults or config.get("baselines", {}).get(args.algorithm),
    }
    artifacts = {"result": output}
    if args.video_dir is not None:
        artifacts["videos"] = args.video_dir
    runner = ExperimentRunner(
        args.root,
        stage="tracking_showcase" if sequence_group == "showcase_selection" else "tracking_eval",
        resolved_config={**config, "run": resolved_run},
        config_path=args.config,
        overrides={},
        inputs={"weights": args.weights, "dataset_manifest": args.manifest},
        artifacts=artifacts,
    )
    result = runner.run(
        lambda: evaluate_tracking(
            args.root,
            weights=args.weights,
            algorithm=args.algorithm,
            manifest_path=args.manifest,
            sequences=sequences,
            output=output,
            video_dir=args.video_dir,
            max_frames=resolved_run["max_frames"],
            imgsz=resolved_run["imgsz"],
            device=resolved_run["device"],
            detection_confidence=float(runtime["detection_confidence"]),
            official_defaults=official_defaults,
            baseline=config.get("baselines", {}).get(args.algorithm),
            protocol=config.get("protocol"),
            experiment_config=args.config,
        )
    )
    return _print(result)


def export_command(args) -> int:
    return _print(export_detector(args.weights, args.output_dir, imgsz=args.imgsz, device=args.device))


def report_command(args) -> int:
    tracking_config = validate_tracking_config(load_config(args.config))
    detection_config = validate_detection_config(load_config(args.detection_config))
    result = aggregate_benchmarks(
        args.benchmark_dir,
        args.output_json,
        args.output_markdown,
        tracking_config,
        float(detection_config["limits"]["pipeline_fps"]),
    )
    return _print({"detection_runs": len(result["detection"]), "tracking_runs": len(result["tracking"])})


def verify_command(args) -> int:
    return _print(verify_delivery(args.root))


def showcase_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    detection_config = validate_detection_config(load_config(args.detection_config))
    selection = select_showcase_sequences(
        args.root / "outputs/results/benchmark",
        list(config["trackers"]),
        [*config["trackers"], *config.get("baselines", {})],
        config["showcase_selection"],
        list(config["evaluation_sequences"]),
        float(detection_config["limits"]["pipeline_fps"]),
    )
    args.algorithm = selection["algorithm"]
    selected_weights = selection.get("weights")
    if not isinstance(selected_weights, str) or not selected_weights:
        raise RuntimeError("Best tracker result does not contain a weight path")
    args.weights = Path(selected_weights)
    if not args.weights.is_absolute():
        args.weights = args.root / args.weights
    expected_hash = selection.get("weights_sha256")
    if expected_hash is not None and sha256_file(args.weights) != expected_hash:
        raise RuntimeError("Best tracker weight file has changed since the full evaluation")
    args.sequences = selection["sequences"]
    if args.output_dir is None:
        args.output_dir = (
            args.root
            / "outputs/intermediate/showcase"
            / args.algorithm
            / config["protocol"]["version"]
            / "raw"
        )
    args.video_dir = args.output_dir
    return tracking_eval_command(args)


def guarded_yolo_showcase_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    guarded = (config.get("deployment") or {}).get("yolo_guarded")
    if not isinstance(guarded, dict):
        raise ValueError("tracking.yaml does not define deployment.yolo_guarded")
    selection = select_algorithm_showcase_sequences(
        args.root / "outputs/results/benchmark",
        "yolo_per_frame",
        config["yolo_version_showcase_selection"],
        list(config["evaluation_sequences"]),
    )
    weights = (args.root / config["detector"]["weights"]).resolve()
    if sha256_file(weights) != config["detector"]["weights_sha256"]:
        raise RuntimeError("Fixed YOLO26s weight hash does not match tracking.yaml")
    version = guarded["version"]
    output_dir = args.output_dir or args.root / "outputs/intermediate/showcase/yolo_per_frame" / version
    video_dir = output_dir / "raw"
    output = args.output or output_dir / "metrics.json"
    resolved = {
        "algorithm": "yolo_guarded",
        "sequences": selection["sequences"],
        "deployment": guarded,
        "runtime": config["runtime"],
    }
    runner = ExperimentRunner(
        args.root,
        stage="yolo_guarded_showcase",
        resolved_config=resolved,
        config_path=args.config,
        inputs={"weights": weights, "dataset_manifest": args.manifest},
        artifacts={"result": output, "videos": video_dir},
    )
    result = runner.run(
        lambda: evaluate_tracking(
            args.root,
            weights=weights,
            algorithm="yolo_guarded",
            manifest_path=args.manifest,
            sequences=selection["sequences"],
            output=output,
            video_dir=video_dir,
            max_frames=0,
            imgsz=int(config["runtime"]["imgsz"]),
            device=str(config["runtime"]["device"]),
            detection_confidence=float(config["runtime"]["detection_confidence"]),
            baseline=guarded,
            protocol={
                "version": f"yolo-guarded-{version}",
                "evaluation_scope": "four_representative_sequences",
                "result_status": "engineering_prototype",
                "parameter_provenance": "fixed_guard_rules",
            },
            experiment_config=args.config,
        )
    )
    return _print(result)


def baseline_yolo_showcase_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    selection = select_algorithm_showcase_sequences(
        args.root / "outputs/results/benchmark",
        "yolo_per_frame",
        config["yolo_version_showcase_selection"],
        list(config["evaluation_sequences"]),
    )
    source_result = selection.get("source_result")
    if not isinstance(source_result, str) or not source_result:
        raise RuntimeError("YOLO baseline showcase selection does not contain a source result")
    result_path = args.root / "outputs/results/benchmark/tracking" / source_result
    output_dir = args.output_dir or (
        args.root / "outputs/intermediate/showcase/yolo_per_frame/baseline/raw"
    )
    videos = render_saved_tracking_videos(
        args.root,
        result_path=result_path,
        sequences=selection["sequences"],
        output_dir=output_dir,
    )
    return _print({"selection": selection, "videos": videos})


def guarded_yolo_eval_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    guarded = (config.get("deployment") or {}).get("yolo_guarded")
    if not isinstance(guarded, dict):
        raise ValueError("tracking.yaml does not define deployment.yolo_guarded")
    weights = (args.root / config["detector"]["weights"]).resolve()
    if sha256_file(weights) != config["detector"]["weights_sha256"]:
        raise RuntimeError("Fixed YOLO26s weight hash does not match tracking.yaml")
    version = guarded["version"]
    output = args.output or (
        args.root
        / "outputs/results/engineering/tracking/yolo_per_frame"
        / version
        / "metrics.json"
    )
    sequences = list(config["evaluation_sequences"])
    protocol = {
        "version": f"yolo-guarded-{version}",
        "evaluation_scope": "full_tracking_dataset",
        "result_status": "engineering_prototype_full_evaluation",
        "parameter_provenance": "test_diagnostics_informed_fixed_guard_rules",
        "tuning_on_evaluation_sequences": True,
    }
    resolved = {
        "algorithm": "yolo_guarded",
        "sequences": sequences,
        "deployment": guarded,
        "runtime": config["runtime"],
        "protocol": protocol,
    }
    runner = ExperimentRunner(
        args.root,
        stage="yolo_guarded_eval",
        resolved_config=resolved,
        config_path=args.config,
        inputs={"weights": weights, "dataset_manifest": args.manifest},
        artifacts={"result": output},
    )
    result = runner.run(
        lambda: evaluate_tracking(
            args.root,
            weights=weights,
            algorithm="yolo_guarded",
            manifest_path=args.manifest,
            sequences=sequences,
            output=output,
            video_dir=None,
            max_frames=0,
            imgsz=int(config["runtime"]["imgsz"]),
            device=str(config["runtime"]["device"]),
            detection_confidence=float(config["runtime"]["detection_confidence"]),
            baseline=guarded,
            protocol=protocol,
            experiment_config=args.config,
        )
    )
    return _print(result)


def video_tracking_command(args) -> int:
    config = validate_tracking_config(load_config(args.config))
    runtime = config["runtime"]
    return _print(
        track_video(
            args.root,
            source=args.source,
            output=args.output,
            weights=args.weights,
            imgsz=int(runtime["imgsz"]),
            device=str(runtime["device"]),
            detection_confidence=float(runtime["detection_confidence"]),
            official_defaults=config["implementation_defaults"]["ocsort"],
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
    p.add_argument(
        "--output", type=Path, default=ROOT / "outputs/dataset/official-defaults-v1"
    )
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
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/detection_datasets.yaml",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/data_manifest.jsonl",
    )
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
    p = eval_sub.add_parser("yolo-guarded")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/data_manifest.jsonl",
    )
    p.add_argument("--output", type=Path, default=None)
    p.set_defaults(func=guarded_yolo_eval_command)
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
    _add_tracking_args(
        p, include_algorithm=False, include_weights=False, include_video_dir=False
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument(
        "--detection-config", type=Path, default=ROOT / "config/experiments/detection.yaml"
    )
    p.set_defaults(sequence_group="showcase_selection")
    p.set_defaults(func=showcase_command)

    p = sub.add_parser("track-video")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=video_tracking_command)

    p = sub.add_parser("showcase-yolo-guarded")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument(
        "--detection-config", type=Path, default=ROOT / "config/experiments/detection.yaml"
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/data_manifest.jsonl",
    )
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.set_defaults(func=guarded_yolo_showcase_command)

    p = sub.add_parser("showcase-yolo-baseline")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument("--output-dir", type=Path, default=None)
    p.set_defaults(func=baseline_yolo_showcase_command)

    p = sub.add_parser("report")
    p.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    p.add_argument(
        "--detection-config", type=Path, default=ROOT / "config/experiments/detection.yaml"
    )
    p.add_argument("--benchmark-dir", type=Path, default=ROOT / "outputs/results/benchmark")
    p.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "outputs/results/benchmark/official-defaults-v1/summary.json",
    )
    p.add_argument(
        "--output-markdown",
        type=Path,
        default=ROOT / "outputs/reports/official-defaults-v1/benchmark.md",
    )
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
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/detection_datasets.yaml",
    )
    parser.add_argument(
        "--val-images",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/val_images.txt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--size-samples", type=int, default=None)


def _add_tracking_args(
    parser: argparse.ArgumentParser,
    *,
    include_algorithm: bool = True,
    include_weights: bool = True,
    include_video_dir: bool = True,
) -> None:
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiments/tracking.yaml")
    if include_weights:
        parser.add_argument("--weights", type=Path, required=True)
    else:
        parser.set_defaults(weights=None)
    if include_algorithm:
        parser.add_argument(
            "--algorithm", choices=[*sorted(BASELINE_ALGORITHMS), "kcf", *sorted(MOT_ALGORITHMS)], required=True
        )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "outputs/dataset/official-defaults-v1/data_manifest.jsonl",
    )
    parser.add_argument("--output", type=Path, default=None)
    if include_video_dir:
        parser.add_argument("--video-dir", type=Path, default=None)
    else:
        parser.set_defaults(video_dir=None)
    parser.set_defaults(sequences=None)


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)
