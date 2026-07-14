# Anti-UAV 快速实验运行手册

正式候选仅为 YOLO11n、YOLO26n、YOLO26s；每个模型默认训练 10 epochs。所有命令在项目根目录 `/home/jiabao/develop/UAV` 执行。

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
anti-uav data build-manifest --workers 8
```

生成内容位于 `outputs/dataset/`：

- `data_manifest.jsonl`：原图、标签、split 和 SHA-256；
- `detection_datasets.yaml`：Ultralytics 数据入口；
- `train_images.txt` / `val_images.txt`：原图路径列表；
- `data_summary.json`：数据量和重复检查摘要。

当前只启用 DUT detection，清单应显示 5200 张 train、2600 张 val。新增数据集后，数量必须等于各来源官方 train/val 之和；tracking 帧不得出现在检测训练记录中。

## 3. 训练三个候选模型

```bash
anti-uav train detector --candidate yolo11n
```

```bash
anti-uav train detector --candidate yolo26n
```

```bash
anti-uav train detector --candidate yolo26s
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
mkdir -p outputs/results/benchmark/detection
```

```bash
anti-uav benchmark \
  --name yolo11n-seed42 \
  --weights outputs/models/candidates/yolo11n-seed42.pt \
  --output outputs/results/benchmark/detection/yolo11n-seed42.json
```

```bash
anti-uav benchmark \
  --name yolo26n-seed42 \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --output outputs/results/benchmark/detection/yolo26n-seed42.json
```

```bash
anti-uav benchmark \
  --name yolo26s-seed42 \
  --weights outputs/models/candidates/yolo26s-seed42.pt \
  --output outputs/results/benchmark/detection/yolo26s-seed42.json
```

每条结果包含 Precision、Recall、F1、mAP、tiny/small/medium Recall、参数量、FLOPs、权重大小、显存、batch-1 FPS、P50/P95 延迟。

聚合表格：

```bash
anti-uav report
```

查看本地 `outputs/reports/benchmark.md`，在满足参数、文件、显存和速度门槛的模型中选出速度—精度 Pareto 前两名。不要使用综合分数。

## 5. 导出候选模型

```bash
anti-uav export \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --output-dir outputs/exports/yolo26n-seed42
```

将命令中的权重替换为实际候选。导出 TorchScript 和 ONNX FP16 后，使用相同数据再次运行 `benchmark`，比较 mAP50-95 降幅。

## 6. 冻结配置后的 20 序列评估

`config/experiments/tracking.yaml` 已记录冻结参数。运行过程中不得依据 20 序列结果修改参数。

配置冻结后，正式测试命令只需要指定本轮权重和算法：

```bash
anti-uav eval tracking \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --algorithm tracktrack
```

命令自动读取 `evaluation_sequences`、`runtime` 和该算法的冻结参数，覆盖 `video01` 至 `video20`，并写入 `outputs/results/benchmark/tracking/`。冻结参数为空或不完整时会失败。

## 7. 四段展示视频

```bash
anti-uav showcase \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --algorithm ocsort \
  --version baseline
```

命令自动读取 `showcase_sequences`、`runtime` 和 OC-SORT 冻结参数，原始视频写入 `outputs/intermediate/showcase/ocsort/baseline/raw/`。这 4 个序列仍包含在 20 序列指标中。若要限制正式视频帧数，只修改 `tracking.yaml` 中的 `runtime.max_frames`；CLI 覆盖仅用于临时检查。

完成重大优化并通过全部 20 个序列评估后，将 `--version` 依次改为 `v1`、`v2`。smoke test、阈值微调或失败运行不得使用新的正式版本名。

正式推送前将视频转为 H.264，并控制每段不超过 25 MB：

```bash
ffmpeg -i outputs/intermediate/showcase/ocsort/baseline/raw/ocsort_video01.mp4 -c:v libx264 -crf 28 -preset medium -pix_fmt yuv420p -movflags +faststart outputs/videos/ocsort/baseline/yolo26s_ocsort_video01.mp4
```

其他三个序列同理。

## 8. 提升最佳权重与验收

```bash
mkdir -p artifacts/models outputs/videos/ocsort/baseline
cp outputs/models/candidates/yolo26n-seed42.pt artifacts/models/best_detector.pt
anti-uav report
anti-uav verify
```

正式视频转码并验证帧数、编码和可播放性后，删除 `outputs/intermediate/`。失败运行的日志、完整配置和必要现场保留在 `outputs/failures/`。smoke test 只写入独立的 `outputs/**/smoke/` 或 `outputs/smoke-*` 路径；检查通过后立即删除整个 smoke 结果目录，失败时保留用于排错。

只有正式训练、检测评估、全 20 序列跟踪、四段视频和 `verify` 全部通过后，才能把权重或视频视为最终交付。
