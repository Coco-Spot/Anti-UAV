#!/usr/bin/env python3
"""Model training, evaluation, benchmarking, and export commands."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import time
from pathlib import Path

DEFAULT_EXTERNAL_WEIGHTS = [
    ("v2_yolo26n_lite", "models/drone_v2.pt"),
    ("v3_tracking_light", "models/drone_v3.pt"),
    ("v5_external_uav", "models/drone_v5.pt"),
    ("v6_high_accuracy_reference", "models/drone_v6.pt"),
]


def apply_train_profile(args):
    if args.profile == "edge":
        args.imgsz = min(args.imgsz, 512)
        args.close_mosaic = max(args.close_mosaic, 3)
    elif args.profile == "accuracy":
        args.imgsz = max(args.imgsz, 768)
        args.patience = max(args.patience, 8)
        args.close_mosaic = max(args.close_mosaic, 5)
    return args


def next_version(project: Path, run_base: str, model_dir: Path, model_base: str) -> int:
    versions: set[int] = set()
    pattern = re.compile(r"_v(\d+)$")
    if project.exists():
        for path in project.iterdir():
            if not path.is_dir() or not path.name.startswith(f"{run_base}_v"):
                continue
            match = pattern.search(path.name)
            if match:
                versions.add(int(match.group(1)))
    if model_dir.exists():
        for path in model_dir.glob(f"{model_base}_v*.pt"):
            match = pattern.search(path.stem)
            if match:
                versions.add(int(match.group(1)))
    return max(versions, default=0) + 1


def prepare_versioned_training(args) -> None:
    if not args.versioned:
        return
    model_base = args.model_output_name or args.name
    version = next_version(args.project, args.name, args.model_output_dir, model_base)
    args.version = version
    args.name = f"{args.name}_v{version}"
    args.model_output_name = f"{model_base}_v{version}"
    args.exist_ok = False


def copy_best_weight(save_dir: Path, args) -> None:
    if not args.copy_best:
        return
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        print(f"best.pt not found under {save_dir}")
        return
    args.model_output_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.model_output_name or args.name
    out_path = args.model_output_dir / f"{out_name}.pt"
    shutil.copy2(best, out_path)
    print(f"copied_best={out_path}")


def train(args) -> int:
    from ultralytics import YOLO

    args = apply_train_profile(args)
    prepare_versioned_training(args)
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "patience": args.patience,
        "cache": False if args.cache == "none" else args.cache,
        "close_mosaic": args.close_mosaic,
        "amp": not args.no_amp,
        "seed": 42,
        "verbose": True,
    }
    for key in ["lr0", "lrf", "optimizer", "weight_decay", "cos_lr"]:
        value = getattr(args, key)
        if value is not None:
            train_kwargs[key] = value
    model.train(**train_kwargs)
    save_dir = Path(model.trainer.save_dir) if getattr(model, "trainer", None) else args.project / args.name
    print(f"run_dir={save_dir}")
    if getattr(args, "version", None):
        print(f"version=v{args.version}")
    copy_best_weight(save_dir, args)
    return 0


def predict_kwargs(args, imgsz: int | None = None) -> dict:
    kwargs = {
        "imgsz": imgsz or args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "batch": args.batch,
        "max_det": args.max_det,
        "verbose": False,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    if args.half:
        kwargs["half"] = True
    return kwargs


def test_images(args) -> int:
    import cv2
    from ultralytics import YOLO

    images = sorted(args.source.glob("*.jpg"))[: args.num_images]
    if not images:
        raise SystemExit(f"No images found in {args.source}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    start = time.perf_counter()
    results = model.predict([str(image) for image in images], **predict_kwargs(args))
    elapsed = time.perf_counter() - start
    counts = []
    for image, result in zip(images, results):
        out = args.output_dir / image.name
        cv2.imwrite(str(out), result.plot())
        counts.append(len(result.boxes))
        print(f"{out} boxes={len(result.boxes)}")
    print(
        f"images={len(images)} total_boxes={sum(counts)} "
        f"elapsed_s={elapsed:.3f} ms_per_image={elapsed * 1000 / len(images):.1f}"
    )
    return 0


def latency_ms(model: YOLO, images: list[Path], args, imgsz: int) -> dict[str, float]:
    warmup = images[: min(args.warmup, len(images))]
    if warmup:
        model.predict([str(p) for p in warmup], **predict_kwargs(args, imgsz))
    timed = images[: min(args.samples, len(images))]
    batches = [timed[i : i + args.batch] for i in range(0, len(timed), args.batch)]
    batch_times = []
    total_images = 0
    for batch in batches:
        start = time.perf_counter()
        model.predict([str(p) for p in batch], **predict_kwargs(args, imgsz))
        batch_times.append(time.perf_counter() - start)
        total_images += len(batch)
    total = sum(batch_times)
    per_image = [sec * 1000 / len(batch) for sec, batch in zip(batch_times, batches)]
    return {
        "images": total_images,
        "elapsed_s": total,
        "fps": total_images / total if total > 0 else 0.0,
        "ms_per_image": total * 1000 / total_images if total_images else 0.0,
        "p50_ms_per_image": statistics.median(per_image) if per_image else 0.0,
    }


def val_metrics(model: YOLO, args, imgsz: int) -> dict[str, float]:
    kwargs = predict_kwargs(args, imgsz)
    val_kwargs = {
        "data": str(args.data),
        "imgsz": imgsz,
        "batch": args.batch,
        "conf": args.val_conf,
        "iou": kwargs["iou"],
        "max_det": args.max_det,
        "plots": False,
        "save_json": False,
        "verbose": False,
    }
    if "device" in kwargs:
        val_kwargs["device"] = kwargs["device"]
    if "half" in kwargs:
        val_kwargs["half"] = kwargs["half"]
    metrics = model.val(**val_kwargs)
    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
        "map75": float(metrics.box.map75),
    }


def write_speed_plot(rows: list[dict[str, float]], path: Path) -> None:
    import matplotlib.pyplot as plt

    if not rows or "map50" not in rows[0]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = [row["fps"] for row in rows]
    y_map50 = [row["map50"] for row in rows]
    y_map = [row["map50_95"] for row in rows]
    labels = [str(row["imgsz"]) for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    ax.plot(xs, y_map50, marker="o", linewidth=2, label="mAP50")
    ax.plot(xs, y_map, marker="s", linewidth=2, label="mAP50-95")
    for x, y, label in zip(xs, y_map50, labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("FPS (higher is faster)")
    ax.set_ylabel("Validation mAP (higher is better)")
    ax.set_title("Counter-UAV Speed / Accuracy Curve")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_benchmark_markdown(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    has_val = rows and "map50" in rows[0]
    headers = ["imgsz", "fps", "ms/img"]
    if has_val:
        headers.extend(["Precision", "Recall", "mAP50", "mAP50-95", "mAP75"])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        vals = [f"{int(row['imgsz'])}", f"{row['fps']:.1f}", f"{row['ms_per_image']:.1f}"]
        if has_val:
            vals.extend(
                [
                    f"{row.get('precision', 0.0):.3f}",
                    f"{row.get('recall', 0.0):.3f}",
                    f"{row['map50']:.3f}",
                    f"{row['map50_95']:.3f}",
                    f"{row['map75']:.3f}",
                ]
            )
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def benchmark(args) -> int:
    from ultralytics import YOLO

    images = sorted(args.source.glob("*.jpg"))[: args.samples]
    if not images:
        raise SystemExit(f"No images found in {args.source}")
    model = YOLO(args.weights)
    rows = []
    for imgsz in args.imgsz:
        row = {"imgsz": imgsz}
        row.update(latency_ms(model, images, args, imgsz))
        if args.with_val:
            row.update(val_metrics(model, args, imgsz))
        rows.append(row)
        acc = ""
        if args.with_val:
            acc = f" mAP50={row['map50']:.3f} mAP50-95={row['map50_95']:.3f}"
        print(f"imgsz={imgsz} fps={row['fps']:.1f} ms/img={row['ms_per_image']:.1f}{acc}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")
    if args.plot_out:
        write_speed_plot(rows, args.plot_out)
        print(f"Wrote {args.plot_out}")
    if args.md_out:
        write_benchmark_markdown(rows, args.md_out)
        print(f"Wrote {args.md_out}")
    return 0


def export(args) -> int:
    from ultralytics import YOLO

    model = YOLO(args.weights)
    kwargs = {"format": args.format, "imgsz": args.imgsz, "batch": args.batch}
    for key in ["half", "int8", "dynamic", "simplify"]:
        if getattr(args, key):
            kwargs[key] = True
    if args.device is not None:
        kwargs["device"] = args.device
    if args.opset is not None:
        kwargs["opset"] = args.opset
    if args.int8:
        kwargs["data"] = str(args.data)
    exported = model.export(**kwargs)
    print(f"exported={exported}")
    return 0


def parse_external_weights(entries: list[str] | None) -> list[tuple[str, str]]:
    if not entries:
        return DEFAULT_EXTERNAL_WEIGHTS
    weights_list = []
    for entry in entries:
        if "=" not in entry:
            raise SystemExit(f"Expected --weights model_name=path, got: {entry}")
        model_name, weights = entry.split("=", 1)
        weights_list.append((model_name, weights))
    return weights_list


def write_external_markdown(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| Model | imgsz | Precision | Recall | mAP50 | mAP50-95 | mAP75 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {model} | {imgsz} | {precision:.3f} | {recall:.3f} | {map50:.3f} | {map50_95:.3f} | {map75:.3f} |".format(
                **row
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def external_eval(args) -> int:
    from ultralytics import YOLO

    rows = []
    for model_name, weights in parse_external_weights(args.weights):
        model = YOLO(weights)
        for imgsz in args.imgsz:
            metrics = model.val(
                data=str(args.data),
                imgsz=imgsz,
                batch=args.batch,
                device=args.device,
                plots=False,
                save_json=False,
                verbose=False,
                project=args.project,
                name=f"{args.name}_{model_name}_{imgsz}",
                exist_ok=True,
            )
            row = {
                "model": model_name,
                "weights": weights,
                "data": str(args.data),
                "imgsz": imgsz,
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
                "map75": float(metrics.box.map75),
            }
            rows.append(row)
            print(
                f"{model_name} imgsz={imgsz} "
                f"P={row['precision']:.3f} R={row['recall']:.3f} "
                f"mAP50={row['map50']:.3f} mAP50-95={row['map50_95']:.3f}"
            )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_external_markdown(rows, args.md_out)
    print(f"Wrote {args.json_out}")
    print(f"Wrote {args.md_out}")
    return 0


def add_predict_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--max-det", type=int, default=10)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Fine-tune a YOLO detector.")
    p.add_argument("--data", type=Path, default=Path("data/yolo26_counter_uav_all.yaml"))
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--profile", choices=["edge", "balanced", "accuracy"], default="balanced")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    p.add_argument("--close-mosaic", type=int, default=3)
    p.add_argument("--lr0", type=float, default=None, help="Initial learning rate; set lower for fine-tuning existing weights.")
    p.add_argument("--lrf", type=float, default=None, help="Final LR fraction used by Ultralytics schedulers.")
    p.add_argument("--optimizer", default=None, help="Ultralytics optimizer name, e.g. auto, SGD, AdamW.")
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--project", type=Path, default=Path("runs/counter_uav"))
    p.add_argument("--name", default="yolo26n-counter-uav")
    p.add_argument("--versioned", action="store_true", help="Append the next vN suffix to the run and copied model names.")
    p.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True, help="Allow reusing an existing run directory.")
    p.add_argument("--copy-best", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--model-output-dir", type=Path, default=Path("models"))
    p.add_argument("--model-output-name", default=None, help="Base filename for copied best.pt; defaults to --name.")
    p.add_argument("--no-amp", action="store_true")
    p.set_defaults(func=train)

    p = sub.add_parser("test-images", help="Run detector on validation images and save annotated examples.")
    p.add_argument("--weights", default="models/drone_v3.pt")
    p.add_argument("--source", type=Path, default=Path("data/dut/detection/val/img"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/detection"))
    p.add_argument("--num-images", type=int, default=24)
    add_predict_args(p)
    p.set_defaults(func=test_images)

    p = sub.add_parser("benchmark", help="Measure latency and optional validation accuracy.")
    p.add_argument("--weights", default="models/drone_v3.pt")
    p.add_argument("--data", type=Path, default=Path("data/yolo26_counter_uav_all.yaml"))
    p.add_argument("--source", type=Path, default=Path("data/dut/detection/val/img"))
    p.add_argument("--imgsz", type=int, nargs="+", default=[416, 512, 640])
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--val-conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--half", action="store_true")
    p.add_argument("--with-val", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--plot-out", type=Path, default=None)
    p.add_argument("--md-out", type=Path, default=None)
    p.set_defaults(func=benchmark)

    p = sub.add_parser("export", help="Export a trained detector.")
    p.add_argument("--weights", default="models/drone_v3.pt")
    p.add_argument("--format", default="onnx", choices=["onnx", "openvino", "ncnn", "torchscript", "tflite"])
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--half", action="store_true")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--simplify", action="store_true")
    p.add_argument("--opset", type=int, default=None)
    p.add_argument("--data", type=Path, default=Path("data/yolo26_counter_uav_all.yaml"))
    p.set_defaults(func=export)

    p = sub.add_parser("external-eval", help="Evaluate models on an external YOLO dataset.")
    p.add_argument("--data", type=Path, default=Path("data/drone_dataset_uav_all.yaml"))
    p.add_argument("--imgsz", type=int, nargs="+", default=[640])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--project", default="runs/external_eval")
    p.add_argument("--name", default="drone_dataset_uav")
    p.add_argument("--weights", action="append", default=None)
    p.add_argument("--json-out", type=Path, default=Path("outputs/final/metrics/external_evaluation.json"))
    p.add_argument("--md-out", type=Path, default=Path("outputs/final/metrics/external_evaluation.md"))
    p.set_defaults(func=external_eval)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
