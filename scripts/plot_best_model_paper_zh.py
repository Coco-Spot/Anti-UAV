from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/detect/runs/counter_uav_gpu/dut-yolo26n-best-gpu-lowlr-896"
OUT = ROOT / "outputs/final/artifacts/current_best_model_paper_zh.png"


def load_benchmark(path: str) -> dict:
    data = json.loads((ROOT / path).read_text())
    return data[0] if isinstance(data, list) else data


def load_training_rows() -> list[dict]:
    with (RUN_DIR / "results.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def pick_font() -> FontProperties:
    candidates = [
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for path in candidates:
        if path.exists():
            return FontProperties(fname=str(path))
    return FontProperties()


def pct(v: float) -> float:
    return v * 100.0


def main() -> None:
    font = pick_font()
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "figure.dpi": 160,
        "savefig.dpi": 320,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    train_rows = load_training_rows()
    epochs = np.array([int(r["epoch"]) for r in train_rows])
    map50 = np.array([float(r["metrics/mAP50(B)"]) for r in train_rows])
    map5095 = np.array([float(r["metrics/mAP50-95(B)"]) for r in train_rows])
    best_idx = int(np.argmax(map5095))

    lite = load_benchmark("outputs/archive/legacy_final_20260707/yolo26n_lite_640_benchmark.json")
    tracking = load_benchmark("outputs/archive/legacy_final_20260707/yolo26n_tracking_light_640_benchmark.json")
    old_best = load_benchmark("outputs/final/metrics/dut_validation_benchmark.json")
    new_best = load_benchmark("outputs/final/metrics/dut_validation_benchmark_gpu_lowlr.json")

    candidates = [
        ("轻量版\n640", lite),
        ("跟踪增强\n640", tracking),
        ("旧最佳\n896", old_best),
        ("当前最优\n896", new_best),
    ]

    fig = plt.figure(figsize=(11.8, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_curve = fig.add_subplot(gs[0, 1])
    ax_scatter = fig.add_subplot(gs[1, 0])
    ax_delta = fig.add_subplot(gs[1, 1])

    fig.suptitle("v6模型的性能图", fontproperties=font, fontsize=19, fontweight="bold")

    colors = ["#7f8c8d", "#4c78a8", "#f58518", "#2f855a"]
    x = np.arange(len(candidates))
    vals = [pct(c[1]["map50_95"]) for c in candidates]
    bars = ax_bar.bar(x, vals, color=colors, width=0.62)
    ax_bar.set_title("A  验证集 mAP50-95 对比", fontproperties=font, loc="left", fontweight="bold")
    ax_bar.set_ylabel("mAP50-95（%）", fontproperties=font)
    ax_bar.set_xticks(x, [c[0] for c in candidates], fontproperties=font)
    ax_bar.set_ylim(0, max(vals) + 9)
    ax_bar.grid(axis="y", color="#d8dee4", linewidth=0.8)
    ax_bar.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, vals):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontproperties=font,
            fontsize=9,
            fontweight="bold" if value == max(vals) else "normal",
        )

    ax_curve.plot(epochs, pct(map50), marker="o", color="#4c78a8", linewidth=2.2, label="mAP50")
    ax_curve.plot(epochs, pct(map5095), marker="o", color="#2f855a", linewidth=2.2, label="mAP50-95")
    ax_curve.scatter([epochs[best_idx]], [pct(map5095[best_idx])], s=150, color="#c53030", zorder=4)
    ax_curve.annotate(
        f"最佳第 {epochs[best_idx]} 轮\n{pct(map5095[best_idx]):.2f}%",
        xy=(epochs[best_idx], pct(map5095[best_idx])),
        xytext=(epochs[best_idx] + 0.8, pct(map5095[best_idx]) + 1.8),
        arrowprops={"arrowstyle": "->", "color": "#c53030", "lw": 1.2},
        fontproperties=font,
        fontsize=9,
        ha="left",
        va="bottom",
    )
    ax_curve.set_title("B  低学习率微调曲线", fontproperties=font, loc="left", fontweight="bold")
    ax_curve.set_xlabel("训练轮次", fontproperties=font)
    ax_curve.set_ylabel("验证指标（%）", fontproperties=font)
    ax_curve.set_xticks(epochs)
    ax_curve.grid(color="#d8dee4", linewidth=0.8)
    ax_curve.legend(prop=font, frameon=False, loc="center right")
    ax_curve.spines[["top", "right"]].set_visible(False)

    label_offsets = {
        "轻量版 640": (0.7, 0.2),
        "跟踪增强 640": (-5.0, -0.15),
        "旧最佳 896": (0.7, 0.25),
        "当前最优 896": (0.7, -0.45),
    }
    for name, bench, color in zip([c[0].replace("\n", " ") for c in candidates], [c[1] for c in candidates], colors):
        size = 95 if name.startswith("当前") else 65
        ax_scatter.scatter(bench["fps"], pct(bench["map50_95"]), s=size, color=color, edgecolor="#222", linewidth=0.7)
        dx, dy = label_offsets[name]
        ax_scatter.text(bench["fps"] + dx, pct(bench["map50_95"]) + dy, name, fontproperties=font, fontsize=9)
    ax_scatter.axhline(pct(old_best["map50_95"]), color="#f58518", linestyle="--", linewidth=1.1)
    ax_scatter.set_title("C  准确率-速度权衡", fontproperties=font, loc="left", fontweight="bold")
    ax_scatter.set_xlabel("推理速度（FPS）", fontproperties=font)
    ax_scatter.set_ylabel("mAP50-95（%）", fontproperties=font)
    ax_scatter.grid(color="#d8dee4", linewidth=0.8)
    ax_scatter.spines[["top", "right"]].set_visible(False)

    metric_names = ["mAP50", "mAP75", "mAP50-95", "FPS"]
    old_values = [pct(old_best["map50"]), pct(old_best["map75"]), pct(old_best["map50_95"]), old_best["fps"]]
    new_values = [pct(new_best["map50"]), pct(new_best["map75"]), pct(new_best["map50_95"]), new_best["fps"]]
    y = np.arange(len(metric_names))
    ax_delta.barh(y + 0.18, old_values, height=0.32, color="#f6ad55", label="旧最佳")
    ax_delta.barh(y - 0.18, new_values, height=0.32, color="#68d391", label="当前最优")
    ax_delta.set_yticks(y, metric_names, fontproperties=font)
    ax_delta.set_title("D  旧最佳与当前最优", fontproperties=font, loc="left", fontweight="bold")
    ax_delta.set_xlabel("数值（前三项为 %）", fontproperties=font)
    ax_delta.grid(axis="x", color="#d8dee4", linewidth=0.8)
    ax_delta.spines[["top", "right"]].set_visible(False)
    ax_delta.legend(prop=font, frameon=False, loc="upper center", bbox_to_anchor=(0.76, 1.03), ncol=2)
    for yi, old, new in zip(y, old_values, new_values):
        delta = new - old
        label = f"{delta:+.2f}"
        ax_delta.text(max(old, new) + 1.0, yi, label, va="center", fontproperties=font, fontsize=9, color="#2f855a" if delta >= 0 else "#c53030")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
