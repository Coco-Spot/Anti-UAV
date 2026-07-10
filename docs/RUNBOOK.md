# Anti-UAV 快速实验运行手册

本手册对应 `research/lightweight-benchmark-v2`。正式候选仅为 YOLO11n、YOLO26n、YOLO26s；每个模型默认训练 10 epochs。所有命令在项目根目录 `/home/jiabao/develop/UAV` 执行。

## 1. 安装与自检

```bash
conda activate uav-sot
pip install -e ".[dev]"
pytest
ruff check src tests
```

确认 CUDA：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 盘点原始数据并生成清单

```bash
anti-uav data inventory
anti-uav data build-manifest --seed 42 --workers 8
```

生成内容位于 `outputs/dataset/`：

- `data_manifest.jsonl`：原图、标签、split 和 SHA-256；
- `original_two_datasets.yaml`：Ultralytics 数据入口；
- `train_images.txt` / `val_images.txt`：原图路径列表；
- `data_summary.json`：数据量和重复检查摘要。

正式训练清单应显示约 6277 张 train、2882 张 val。`data/tracking_yolo26` 和 `data/combined_yolo26` 不得出现在训练记录中。

## 3. 训练三个候选模型

```bash
anti-uav train detector --candidate yolo11n --seed 42 --epochs 10
```

```bash
anti-uav train detector --candidate yolo26n --seed 42 --epochs 10
```

```bash
anti-uav train detector --candidate yolo26s --seed 42 --epochs 10
```

权重输出：

```text
outputs/models/candidates/yolo11n-seed42.pt
outputs/models/candidates/yolo26n-seed42.pt
outputs/models/candidates/yolo26s-seed42.pt
```

训练完整目录位于 `outputs/runs/detection/`；运行清单位于 `outputs/manifests/`。中断后不要覆盖原目录，可将未完成目录移到 `outputs/runs/interrupted/` 再重跑。

## 4. 检测精度和 batch-1 延迟

先建立结果目录：

```bash
mkdir -p benchmarks/latest/detection
```

```bash
anti-uav benchmark \
  --name yolo11n-seed42 \
  --weights outputs/models/candidates/yolo11n-seed42.pt \
  --output benchmarks/latest/detection/yolo11n-seed42.json
```

```bash
anti-uav benchmark \
  --name yolo26n-seed42 \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --output benchmarks/latest/detection/yolo26n-seed42.json
```

```bash
anti-uav benchmark \
  --name yolo26s-seed42 \
  --weights outputs/models/candidates/yolo26s-seed42.pt \
  --output benchmarks/latest/detection/yolo26s-seed42.json
```

每条结果包含 Precision、Recall、F1、mAP、tiny/small/medium Recall、参数量、FLOPs、权重大小、显存、batch-1 FPS、P50/P95 延迟。

聚合表格：

```bash
anti-uav report
```

查看本地 `outputs/benchmark_report.md`，在满足参数、文件、显存和速度门槛的模型中选出速度—精度 Pareto 前两名。不要使用综合分数。

## 5. 导出候选模型

```bash
anti-uav export \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --output-dir outputs/exports/yolo26n-seed42
```

将命令中的权重替换为实际候选。导出 TorchScript 和 ONNX FP16 后，使用相同数据再次运行 `benchmark`，比较 mAP50-95 降幅。

## 6. 跟踪验证网格

只对检测 Pareto 前两名运行：

```bash
anti-uav eval tracking-grid \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --output-dir outputs/tracking-grid/yolo26n-seed42
```

该命令在 `video04, video11, video14, video17` 上自动搜索 KCF、ByteTrack、BoT-SORT、OC-SORT、TrackTrack 的配置，并生成 `grid_summary.json`。选择规则是 Success AUC 优先，其次 FPS，再其次 bad rate；没有综合分数。

快速检查代码链路时可限制帧数：

```bash
anti-uav eval tracking-grid \
  --weights models/drone_v3.1.pt \
  --output-dir outputs/tracking-grid/smoke \
  --max-frames 20
```

smoke 结果只验证代码，不可作为正式性能结论。

## 7. 冻结配置后的 16 序列测试

从 `grid_summary.json` 读取某算法的最佳参数，然后运行：

```bash
anti-uav eval tracking \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --algorithm tracktrack \
  --sequences video01 video02 video03 video05 video06 video07 video08 video09 video10 video12 video13 video15 video16 video18 video19 video20 \
  --track-high-thresh 0.25 \
  --new-track-thresh 0.25 \
  --track-buffer 30 \
  --output benchmarks/latest/tracking/yolo26n-tracktrack-test.json
```

KCF 使用以下替代参数：

```bash
--reacquire-interval 30 --lost-min-conf 0.35 --max-center-shift-ratio 0.28
```

测试序列不可用于再次调整阈值。

## 8. 四段展示视频

```bash
anti-uav showcase \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --algorithm tracktrack \
  --sequences video01 video07 video13 video18 \
  --max-frames 1500 \
  --output outputs/showcase_metrics.json \
  --output-dir outputs/showcase
```

正式推送前将视频转为 H.264，并控制每段不超过 25 MB：

```bash
ffmpeg -i outputs/showcase/tracktrack_video01.mp4 -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p -movflags +faststart media/showcase/video01.mp4
```

其他三个序列同理。

## 9. 提升最佳权重与验收

```bash
mkdir -p artifacts/models media/showcase
cp outputs/models/candidates/yolo26n-seed42.pt artifacts/models/best_detector.pt
anti-uav report
anti-uav verify
```

只有正式训练、检测评估、16 序列跟踪、四段视频和 `verify` 全部通过后，才能把权重或视频视为最终交付。
