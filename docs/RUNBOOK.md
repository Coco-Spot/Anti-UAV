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
anti-uav data build-manifest \
  --output outputs/dataset/official-defaults-v1 \
  --workers 8
```

生成内容位于 `outputs/dataset/official-defaults-v1/`：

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

查看本地 `outputs/reports/official-defaults-v1/benchmark.md`，在满足参数、文件、显存和速度门槛的模型中选出速度—精度 Pareto 前两名。不要使用综合分数。

## 5. 导出候选模型

```bash
anti-uav export \
  --weights outputs/models/candidates/yolo26n-seed42.pt \
  --output-dir outputs/exports/yolo26n-seed42
```

将命令中的权重替换为实际候选。导出 TorchScript 和 ONNX FP16 后，使用相同数据再次运行 `benchmark`，比较 mAP50-95 降幅。

## 6. 官方默认参数的 20 序列测试

`config/experiments/tracking.yaml` 固定使用检测精度最高的 `yolo26s-seed42.pt`，并完整记录 OpenCV 4.13.0 和 Ultralytics 8.4.86 的官方默认参数。运行时会读取安装包内的官方配置并逐字段核对；版本或默认参数不一致会立即失败。

正式测试固定使用 YOLO26s 权重，只切换追踪算法：

```bash
anti-uav eval tracking \
  --weights outputs/models/candidates/yolo26s-seed42.pt \
  --manifest outputs/dataset/official-defaults-v1/data_manifest.jsonl \
  --algorithm tracktrack
```

命令自动读取 `evaluation_sequences`、`runtime` 和该算法的 `implementation_defaults`，覆盖 `video01` 至 `video20`，并写入 `outputs/results/benchmark/tracking/<algorithm>/official-defaults-v1/metrics.json`。依次运行 KCF、ByteTrack、BoT-SORT、OC-SORT、TrackTrack 和逐帧 YOLO。

逐帧 YOLO 无追踪基线使用相同权重、序列、输入尺寸和检测置信度，只取每帧最高置信框，不使用任何跨帧状态：

```bash
anti-uav eval tracking \
  --weights outputs/models/candidates/yolo26s-seed42.pt \
  --manifest outputs/dataset/official-defaults-v1/data_manifest.jsonl \
  --algorithm yolo_per_frame
anti-uav report
```

原始逐帧结果写入 `outputs/results/benchmark/tracking/yolo_per_frame/official-defaults-v1/metrics.json`，并由 `anti-uav report` 合并到 `outputs/results/benchmark/official-defaults-v1/summary.json` 和 `outputs/reports/official-defaults-v1/benchmark.md`。正式测试不传 `--video-dir`，避免视频编码影响 FPS。

KCF只在尚未初始化时调用YOLO寻找首个目标框；一旦初始化便只运行OpenCV默认KCF，失败后持续输出 `LOST`，不重新检测。GT只参与测试后的指标计算。

### 6.1 防误检逐帧 YOLO 工程评估

工程原型参数位于 `config/experiments/tracking.yaml` 的 `deployment.yolo_guarded`。它与官方默认算法排名分开运行和保存：

```bash
anti-uav eval yolo-guarded \
  --manifest outputs/dataset/official-defaults-v1/data_manifest.jsonl
```

命令固定使用配置中的 YOLO26s 权重，覆盖 `video01` 至 `video20`，默认写入：

```text
outputs/results/engineering/tracking/yolo_per_frame/v1/metrics.json
```

结果协议必须保留 `engineering_prototype_full_evaluation` 和 `tuning_on_evaluation_sequences=true`，不得交给 `anti-uav report` 混入官方默认排名。

## 7. 自动选择四段展示视频

先确认固定 YOLO26s 权重下的五个追踪器和逐帧基线均已完成全部20序列，再生成报告：

```bash
anti-uav report
```

报告先按全20序列汇总选择最佳追踪器，再把该追踪器的20个序列按 Success AUC、mean IoU、bad rate和序列名排序，固定选择第1、7、14、20名，分别标为 `best`、`middle_high`、`middle_low`、`worst`。

```bash
anti-uav showcase \
  --manifest outputs/dataset/official-defaults-v1/data_manifest.jsonl
```

命令从最佳完整结果自动读取同一权重（并校验已记录的 SHA-256）、确定算法和序列，原始视频写入 `outputs/intermediate/showcase/<best_tracker>/official-defaults-v1/raw/`。展示选择不参与算法排名，也不得反馈修改参数。

正式推送前将视频转为 H.264，并控制每段不超过 25 MB：

```bash
ffmpeg -i outputs/intermediate/showcase/<best_tracker>/official-defaults-v1/raw/<best_tracker>_<sequence>.mp4 -c:v libx264 -crf 28 -preset medium -pix_fmt yuv420p -movflags +faststart outputs/videos/<best_tracker>/official-defaults-v1/<best_tracker>_<sequence>.mp4
```

其他三个序列同理。

先从原始逐帧 YOLO 完整评估结果直接重建 baseline 四段视频，不重新执行 YOLO 推理：

```bash
anti-uav showcase-yolo-baseline
```

原始视频位于 `outputs/intermediate/showcase/yolo_per_frame/baseline/raw/`。转码后的 H.264 成品放入 `outputs/videos/yolo_per_frame/baseline/`。

防误检逐帧 YOLO 从 baseline 的完整20序列排名读取固定参考序列 `video09`、`video07`、`video15`、`video16`，不根据原型结果重新挑选：

```bash
anti-uav showcase-yolo-guarded \
  --manifest outputs/dataset/official-defaults-v1/data_manifest.jsonl
```

原始视频位于 `outputs/intermediate/showcase/yolo_per_frame/v1/raw/`；最终 H.264 视频位于 `outputs/videos/yolo_per_frame/v1/`。评估摘要与说明位于 `outputs/results/engineering/tracking/yolo_per_frame/v1/`。将配置版本更新为 `v2`、`v3` 等后，命令自动写入对应版本目录，但展示序列始终由 `yolo_version_showcase_selection` 从 baseline 结果确定。展示视频的选择不反馈修改原型参数。

整理成品时，每个 `outputs/videos/<algorithm>/<version>/` 目录只保留四段 MP4 和一个汇总20序列整体表现的 `README.md`。不要把 `metrics.json`、`performance.json`、逐帧预测、resolved config 或 provenance 复制到视频目录；这些数据保留在对应 `outputs/results/` 目录及其说明文档中。

## 8. 提升最佳权重与验收

```bash
mkdir -p artifacts/models
cp outputs/models/candidates/yolo26n-seed42.pt artifacts/models/best_detector.pt
anti-uav report
anti-uav verify
```

正式视频转码并验证帧数、编码和可播放性后，删除 `outputs/intermediate/`。失败运行的日志、完整配置和必要现场保留在 `outputs/failures/`。smoke test 只写入独立的 `outputs/**/smoke/` 或 `outputs/smoke-*` 路径；检查通过后立即删除整个 smoke 结果目录，失败时保留用于排错。

只有正式训练、检测评估、全 20 序列跟踪、四段视频和 `verify` 全部通过后，才能把权重或视频视为最终交付。
