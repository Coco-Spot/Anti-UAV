# 配置修改说明

## 检测训练

默认配置：`config/experiments/lightweight_detection.yaml`

| 字段 | 默认值 | 修改影响 |
| --- | ---: | --- |
| `epochs` | 10 | 快速结果预算；提高后训练时间近似线性增加 |
| `imgsz` | 640 | 提高有利于微小目标，但显存和延迟增加 |
| `batch` | 8 | 只影响训练；YOLO26s OOM 时先降到 4 |
| `patience` | 8 | 连续无提升的早停等待 epoch 数 |
| `seed` | 42 | 三模型公平比较必须保持一致 |
| `close_mosaic` | 3 | 10-epoch 训练最后 3 轮关闭 Mosaic |
| `standard_online_augmentation` | true | 保留官方在线增强，不产生本地增强数据集 |

CLI 参数优先于 YAML 中的实验预算。例如：

```bash
anti-uav train detector --candidate yolo26s --epochs 10 --batch 4
```

模型名称仅允许 `yolo11n`、`yolo26n`、`yolo26s`。

## 数据

默认配置：`config/datasets/original_two.yaml`

- DUT 使用原始 `train`/`val`；
- external UAV 使用原始 `images/all` 与 `labels/all`，按 SHA-256 和 seed 42 固定 80/20；
- 修改 `split_seed` 会改变 external UAV 的划分，已有候选将不再能直接横向比较；
- 不要把 `tracking_yolo26` 或 `combined_yolo26` 加回 sources。

修改数据配置后必须重新运行：

```bash
anti-uav data build-manifest
```

并确认所有候选使用相同的 `data_manifest.jsonl` 哈希。

## 跟踪

默认配置：`config/experiments/lightweight_tracking.yaml`

- `validation_sequences` 仅用于参数搜索；
- 其余 16 个序列固定为测试集；
- `mot_grid` 控制 ByteTrack、BoT-SORT、OC-SORT、TrackTrack；
- `kcf_grid` 控制 detector-first KCF；
- BoT-SORT 和 TrackTrack 的 ReID 在代码中强制关闭，以保持轻量化。

缩小网格可加快初测，但正式对比必须给两个检测器使用同一网格。

## 轻量门槛

默认门槛位于 `lightweight_detection.yaml` 的 `limits`：

- 参数量 ≤ 10.1M；
- 权重/导出文件 ≤ 25 MB；
- batch-1 检测 ≥ 30 FPS；
- 完整跟踪 ≥ 25 FPS；
- 峰值显存 ≤ 4 GB。

门槛用于筛选，不会被合成为单一分数。
