#!/usr/bin/env python3
"""Reporting, plotting, and delivery verification commands."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

from common import load_yaml_config


DEFAULT_CONFIG = Path("config/tracking_best_model.yaml")


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_float(row: dict[str, str], key: str) -> float:
    return float(row[key].strip())


def plot_loss(args) -> int:
    import matplotlib.pyplot as plt

    rows = []
    with args.csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epoch = int(float(row["epoch"]))
            train_loss = row_float(row, "train/box_loss") + row_float(row, "train/cls_loss") + row_float(row, "train/dfl_loss")
            val_loss = row_float(row, "val/box_loss") + row_float(row, "val/cls_loss") + row_float(row, "val/dfl_loss")
            rows.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "map50": row_float(row, "metrics/mAP50(B)"),
                    "map50_95": row_float(row, "metrics/mAP50-95(B)"),
                }
            )

    if not rows:
        raise SystemExit(f"No rows found in {args.csv}")

    args.plot_out.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in rows]
    train_losses = [row["train_loss"] for row in rows]
    val_losses = [row["val_loss"] for row in rows]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    ax.plot(epochs, train_losses, marker="o", linewidth=2, label="train loss")
    ax.plot(epochs, val_losses, marker="s", linewidth=2, label="validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Box + cls + dfl loss")
    ax.set_title("Training vs Validation Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.plot_out)
    plt.close(fig)

    if args.table_out:
        lines = [
            "| epoch | train loss | val loss | val-train gap | mAP50 | mAP50-95 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in rows:
            gap = row["val_loss"] - row["train_loss"]
            lines.append(
                f"| {row['epoch']} | {row['train_loss']:.4f} | {row['val_loss']:.4f} | "
                f"{gap:.4f} | {row['map50']:.4f} | {row['map50_95']:.4f} |"
            )
        args.table_out.parent.mkdir(parents=True, exist_ok=True)
        args.table_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {args.table_out}")
    print(f"Wrote {args.plot_out}")
    return 0


def final_readme(args) -> int:
    final_dir = args.final_dir
    metrics_dir = final_dir / "metrics"
    artifacts_dir = final_dir / "artifacts"
    videos_dir = final_dir / "videos"

    detection_rows = read_json(metrics_dir / "yolo26_v31_detection_benchmark.json", [])
    if not detection_rows:
        detection_rows = read_json(metrics_dir / "yolo26_detection_benchmark.json", [])
    if not detection_rows:
        detection_rows = read_json(metrics_dir / "dut_validation_benchmark.json", [])
    detection = next((row for row in detection_rows if int(row.get("imgsz", 0)) == 640), detection_rows[0] if detection_rows else {})
    matched_v3_rows = read_json(metrics_dir / "yolo26_v3_matched_detection_benchmark.json", [])
    fast_v31_rows = read_json(metrics_dir / "yolo26_v31_fast_detection_benchmark.json", [])
    training_rows = read_csv_rows(artifacts_dir / "training_results.csv")
    train_last = training_rows[-1] if training_rows else {}
    external_split = read_json(metrics_dir / "external_split_val_comparison.json", [])
    external_all = read_json(metrics_dir / "external_all_eval.json", [])
    tracking_eval = []
    tracking_paths = sorted(metrics_dir.glob("tracking_eval_v31_config_*.json"))
    if not tracking_paths:
        tracking_paths = sorted(metrics_dir.glob("tracking_eval_*.json"))
    for path in tracking_paths:
        row = read_json(path, {})
        if row:
            tracking_eval.append(row)
    videos = sorted(videos_dir.glob("*.mp4"))

    precision = float(detection.get("precision", train_last.get("metrics/precision(B)", 0.0)) or 0.0)
    recall = float(detection.get("recall", train_last.get("metrics/recall(B)", 0.0)) or 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    lines = [
        "# YOLO26n 轻量反无人机检测与追踪交付",
        "",
        "主线改为 `models/drone_v3.pt -> models/drone_v3.1.pt` 的轻量 YOLO26n 检测器，并使用检测辅助 KCF 做长序列追踪。DUT、DUT tracking 转换样本和外部 Drone Dataset (UAV) 已统一到一个可复现数据入口。",
        "",
        "所有 CUDA 评估均使用现成 conda 环境 `uav-sot`：`torch 2.12.1+cu130`，GPU 为 RTX 4060 Laptop GPU。",
        "",
        "## 数据入口",
        "",
        "| 数据 | 用途 |",
        "| --- | --- |",
        "| `data/dut/detection` | DUT 检测训练和验证 |",
        "| `data/tracking_yolo26` | DUT tracking GT 抽帧后转 YOLO 检测样本 |",
        "| `data/external/drone_dataset_uav` | 外部 Drone Dataset (UAV) 泛化训练/验证 |",
        "| `data/yolo26_counter_uav_all.yaml` | 当前 YOLO26n 主训练入口 |",
        "",
        "## 关键交付物",
        "",
        "| 类型 | 路径 | 说明 |",
        "| --- | --- | --- |",
        "| 主模型 | `models/drone_v3.1.pt` | YOLO26n v3.1，约 5.2 MB，CUDA FP16 轻量实时主线 |",
        "| 上一版基线 | `models/drone_v3.pt` | v3 tracking-light，用作速度/精度对照 |",
        "| 高精度参考 | `models/drone_v6.pt` | DUT 高精度对照，不作为轻量默认路径 |",
        "| 外部适配参考 | `models/drone_v5.pt` | Drone Dataset (UAV) 域适配参考 |",
        "| 视频配置 | `config/tracking_best_model.yaml` | 生成两段长跟踪视频 |",
        "| 最终视频 | `outputs/final/videos/` | 两段 1500 帧长序列结果 |",
        "",
        "## 检测阶段评估",
        "",
        "| 模型 | imgsz | FPS | ms/img | Precision | Recall | F1 | mAP50 | mAP75 | mAP50-95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if detection:
        lines.append(
            f"| YOLO26n v3.1 | {int(detection.get('imgsz', 0))} | {float(detection.get('fps', 0.0)):.1f} | "
            f"{float(detection.get('ms_per_image', 0.0)):.1f} | {precision:.3f} | {recall:.3f} | {f1:.3f} | "
            f"{float(detection.get('map50', 0.0)):.3f} | {float(detection.get('map75', 0.0)):.3f} | {float(detection.get('map50_95', 0.0)):.3f} |"
        )
    else:
        lines.append("| YOLO26n light | - | - | - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "### v3.1 与 v3 同条件对照",
            "",
            "| 模型 | imgsz | FPS | ms/img | Precision | Recall | mAP50 | mAP50-95 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in matched_v3_rows:
        lines.append(
            f"| v3 matched | {int(row.get('imgsz', 0))} | {float(row.get('fps', 0.0)):.1f} | "
            f"{float(row.get('ms_per_image', 0.0)):.1f} | {float(row.get('precision', 0.0)):.3f} | "
            f"{float(row.get('recall', 0.0)):.3f} | {float(row.get('map50', 0.0)):.3f} | {float(row.get('map50_95', 0.0)):.3f} |"
        )
    for row in detection_rows:
        lines.append(
            f"| v3.1 matched | {int(row.get('imgsz', 0))} | {float(row.get('fps', 0.0)):.1f} | "
            f"{float(row.get('ms_per_image', 0.0)):.1f} | {float(row.get('precision', 0.0)):.3f} | "
            f"{float(row.get('recall', 0.0)):.3f} | {float(row.get('map50', 0.0)):.3f} | {float(row.get('map50_95', 0.0)):.3f} |"
        )
    for row in fast_v31_rows:
        lines.append(
            f"| v3.1 fast sweep | {int(row.get('imgsz', 0))} | {float(row.get('fps', 0.0)):.1f} | "
            f"{float(row.get('ms_per_image', 0.0)):.1f} | {float(row.get('precision', 0.0)):.3f} | "
            f"{float(row.get('recall', 0.0)):.3f} | {float(row.get('map50', 0.0)):.3f} | {float(row.get('map50_95', 0.0)):.3f} |"
        )

    lines.extend(
        [
            "",
            "## 当前算法",
            "",
            "- 检测阶段：单类别 YOLO26n / YOLO26 v3.1，无人机目标框检测；训练从 v3 低学习率联合微调而来，使用 DUT detection、DUT tracking 抽帧样本和外部 Drone Dataset (UAV)。",
            "- 追踪阶段：YOLO26n 检测器初始化目标框，OpenCV KCF 负责帧间高速单目标跟踪；当 KCF 丢失或达到周期重捕获间隔时，YOLO 重新检测并根据置信度、IoU、中心位移、框面积和宽高比过滤候选框，再重置 KCF。",
            "- 部署策略：默认 `imgsz=640`、CUDA `device=0`、FP16 推理；检测并非每帧运行，默认每 30 帧或追踪失败时运行一次，因此保持轻量实时。",
            "",
            "## 追踪阶段评估",
            "",
            "| 序列 | 帧数 | FPS | mean IoU | p10 IoU | bad rate | detector runs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in tracking_eval:
        lines.append(
            f"| {row.get('sequence', '-')} | {int(row.get('frames', 0))} | {float(row.get('fps', 0.0)):.1f} | "
            f"{float(row.get('mean_iou', 0.0)):.3f} | {float(row.get('p10_iou', 0.0)):.3f} | "
            f"{float(row.get('bad_rate', 0.0)):.3f} | {int(row.get('detector_runs', 0))} |"
        )
    if not tracking_eval:
        lines.append("| - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## 外部 Drone Dataset (UAV) 补测",
            "",
            "外部数据集用于检查跨数据分布表现；严格泛化指标优先看固定 validation split。",
            "",
            "| 评估 | 模型 | Precision | Recall | mAP50 | mAP50-95 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in external_split:
        lines.append(
            f"| split val | {row.get('model', '-')} | {float(row.get('precision', 0.0)):.3f} | "
            f"{float(row.get('recall', 0.0)):.3f} | {float(row.get('map50', 0.0)):.3f} | {float(row.get('map50_95', 0.0)):.3f} |"
        )
    for row in external_all:
        lines.append(
            f"| all reference | {row.get('model', '-')} | {float(row.get('precision', 0.0)):.3f} | "
            f"{float(row.get('recall', 0.0)):.3f} | {float(row.get('map50', 0.0)):.3f} | {float(row.get('map50_95', 0.0)):.3f} |"
        )

    lines.extend(
        [
            "",
            "## 最终视频",
            "",
            "| 文件 | 大小 MB |",
            "| --- | ---: |",
        ]
    )
    for video in videos:
        lines.append(f"| `videos/{video.name}` | {video.stat().st_size / 1024 ** 2:.1f} |")

    lines.extend(
        [
            "",
            "## 常用复现命令",
            "",
            "```bash",
            "/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/dataset_tools.py combined-yolo26",
            "```",
            "",
            "```bash",
            "/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/tracking_tools.py dut-videos --config config/tracking_best_model.yaml",
            "```",
            "",
            "```bash",
            "/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/model_tools.py benchmark \\",
            "  --weights models/drone_v3.1.pt \\",
            "  --data data/yolo26_counter_uav_all.yaml \\",
            "  --source data/combined_yolo26/images/val \\",
            "  --imgsz 640 --samples 256 --warmup 16 --batch 16 \\",
            "  --device 0 --half --with-val \\",
            "  --json-out outputs/final/metrics/yolo26_v31_detection_benchmark.json",
            "```",
            "",
            "```bash",
            "/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/tracking_tools.py evaluate --sequence video08 --detector-weights models/drone_v3.1.pt --det-device 0 --det-half --json-out outputs/final/metrics/tracking_eval_v31_video08.json",
            "/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/tracking_tools.py evaluate --sequence video09 --detector-weights models/drone_v3.1.pt --det-device 0 --det-half --json-out outputs/final/metrics/tracking_eval_v31_video09.json",
            "```",
            "",
            "## 后续追踪算法计划",
            "",
            "- ByteTrack / BoT-SORT：把 YOLO 检测框做多目标关联，适合复杂背景、误检较多或多无人机扩展场景。",
            "- OC-SORT / HybridSORT：强化运动一致性，对短时漏检、快速机动和尺度变化更稳。",
            "- SiamRPN++ / SiamMask / LightTrack：作为单目标跟踪替代 KCF，提升遮挡和小目标漂移时的鲁棒性；代价是模型和算力更重。",
            "- OSTrack / MixFormer 等 Transformer SOT：作为高精度研究分支，优先离线评估，不直接作为轻量默认方案。",
            "- KLT/光流短时补偿：在 YOLO 未触发或检测失败的短窗口内补偿 KCF 漂移，成本低，适合嵌入式部署探索。",
            "- 评估方式：按检测阶段和追踪阶段分开比较；检测看 Precision、Recall、mAP50、mAP50-95、FPS，追踪看 mean IoU、success AUC、precision、坏帧率、detector 调用次数和整段视频 FPS。",
            "",
            "## 是否需要重头训练",
            "",
            "不建议从随机初始化重头训练。v3.1 已从 v3 继续微调，保持 5.2 MB 级 YOLO26n 体量，同时吸收 DUT 检测、DUT tracking 抽帧和外部 UAV 数据；继续迁移训练比随机初始化更稳、更快。只有在补齐 MAV-VID、Drone-vs-Bird、完整 Drone-detection-dataset 等更大外部源并完成类别/标注统一后，才值得做一次更长周期的联合训练。",
        ]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


def size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_symlink():
            total += p.lstat().st_size
        elif p.is_file():
            total += p.stat().st_size
    return total


def frames(path: Path) -> int:
    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return 0
        try:
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "json",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return -1
    if result.returncode != 0:
        return 0
    data = json.loads(result.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        return 0
    value = streams[0].get("nb_frames")
    return int(value) if value and value != "N/A" else 0


def require_file(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"Missing required file: {path}")
    if path.stat().st_size <= 0:
        raise SystemExit(f"Empty required file: {path}")


def verify_video(path: Path) -> int:
    require_file(path)
    n = frames(path)
    label = "unknown" if n < 0 else str(n)
    print(f"{path} frames={label} size_mb={path.stat().st_size / 1024 ** 2:.1f}")
    if n == 0:
        raise SystemExit(f"Unreadable video: {path}")
    return n


def verify(args) -> int:
    video_config = {} if args.no_config else load_yaml_config(args.config)
    data_gb = size_bytes(args.data_root) / 1024**3
    print(f"data_size_gb={data_gb:.2f}")
    if data_gb > args.max_gb:
        raise SystemExit(f"Data exceeds budget: {data_gb:.2f} GB > {args.max_gb:.2f} GB")

    final_dir = args.final_dir
    metrics_dir = final_dir / "metrics"
    artifacts_dir = final_dir / "artifacts"
    videos_dir = final_dir / "videos"

    for path in [
        final_dir / "README.md",
        metrics_dir / "yolo26_v31_detection_benchmark.json",
        Path("models/drone_v3.1.pt"),
        Path("data/yolo26_counter_uav_all.yaml"),
    ]:
        require_file(path)

    expected_videos = args.expected_videos or int(video_config.get("num_videos", 3))
    min_frames = int(video_config.get("max_frames", 1))
    tracking_videos = sorted(videos_dir.glob("counter_uav_tracking_*.mp4"))
    print(f"videos={len(tracking_videos)} expected={expected_videos}")
    if len(tracking_videos) != expected_videos:
        raise SystemExit(f"Need exactly {expected_videos} tracking videos in {videos_dir}")
    for video in tracking_videos:
        frame_count = verify_video(video)
        if 0 <= frame_count < min_frames:
            raise SystemExit(f"Video is shorter than config max_frames={min_frames}: {video}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plot-loss", help="Plot train/validation loss from YOLO results.csv.")
    p.add_argument("--csv", type=Path, default=Path("outputs/final/artifacts/training_results.csv"))
    p.add_argument("--plot-out", type=Path, default=Path("outputs/final/artifacts/loss_curve_train_val.png"))
    p.add_argument("--table-out", type=Path, default=None)
    p.set_defaults(func=plot_loss)

    p = sub.add_parser("final-readme", help="生成合并后的最终输出 README。")
    p.add_argument("--final-dir", type=Path, default=Path("outputs/final"))
    p.add_argument("--output", type=Path, default=Path("outputs/final/README.md"))
    p.set_defaults(func=final_readme)

    p = sub.add_parser("verify", help="Verify final delivery artifacts.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--no-config", action="store_true")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--max-gb", type=float, default=6.0)
    p.add_argument("--final-dir", type=Path, default=Path("outputs/final"))
    p.add_argument("--expected-videos", type=int, default=None)
    p.set_defaults(func=verify)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
