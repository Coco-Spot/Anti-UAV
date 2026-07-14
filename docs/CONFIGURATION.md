# 配置修改说明

## 检测训练

默认配置：`config/experiments/detection.yaml`

| 字段 | 默认值 | 修改影响 |
| --- | ---: | --- |
| `epochs` | 10 | 快速结果预算；提高后训练时间近似线性增加 |
| `imgsz` | 640 | 提高有利于微小目标，但显存和延迟增加 |
| `batch` | 8 | 只影响训练；YOLO26s OOM 时先降到 4 |
| `patience` | 8 | 连续无提升的早停等待 epoch 数 |
| `seed` | 42 | 三模型公平比较必须保持一致 |
| `close_mosaic` | 3 | 10-epoch 训练最后 3 轮关闭 Mosaic |
| `standard_online_augmentation` | true | 保留官方在线增强，不产生本地增强数据集 |
| `evaluation.samples` | 500 | batch-1 性能正式采样数 |
| `evaluation.warmup` | 50 | 性能测量前的预热次数 |
| `evaluation.size_samples` | 1000 | 尺寸分组指标的最大采样数 |

CLI 参数仅用于临时调试并优先于 YAML。例如：

```bash
anti-uav train detector --candidate yolo26s --epochs 10 --batch 4
```

模型名称仅允许 `yolo11n`、`yolo26n`、`yolo26s`。
正式运行应直接使用 YAML 值，并将解析后的完整配置写入运行清单。

## 数据

默认配置：`config/datasets/detection.yaml`

- 只有 `enabled: true` 的数据源参与检测训练和验证；
- 每个数据源必须显式提供不同的 train/val 目录，训练时合并各 train，验证时合并各 val；
- DUT 的 XML→YOLO 标签和兼容视图生成在 `outputs/dataset/`，不会写回 `data/`；
- external UAV 当前禁用；以后只有取得来源方提供的标准 train/val 后才能启用，禁止随机重划分 `images/all`；
- tracking 原始帧只用于追踪评估，不加入检测 sources。

修改数据配置后必须重新运行：

```bash
anti-uav data build-manifest
```

并确认所有候选使用相同的 `data_manifest.jsonl` 哈希。

## 跟踪

默认配置：`config/experiments/tracking.yaml`

- `runtime` 统一管理 `imgsz`、`device` 和 `max_frames`；
- `selection_rule` 固定为 Success AUC、FPS、bad rate 的顺序；
- `protocol.version` 标识当前 benchmark；
- `evaluation_sequences` 固定为全部 20 个 DUT Tracking 序列；
- `showcase_sequences` 只控制代表性视频，不控制指标范围；
- `frozen_parameters` 保存运行前固定的参数，`protocol.parameter_provenance` 记录参数来源；
- `runtime.mot_output_mode` 正式固定为 `baseline`，OC-SORT 与其他 MOT 使用相同输出选择逻辑；
- BoT-SORT 和 TrackTrack 的 ReID 在代码中强制关闭，以保持轻量化。

正式运行不得依据 20 序列汇总结果继续调整参数。冻结参数统一写入同一份配置，例如：

```yaml
frozen_parameters:
  tracktrack:
    high_thresh: 0.25
    new_thresh: 0.25
    buffer: 30
  kcf:
    reacquire_interval: 30
    lost_min_conf: 0.35
    max_center_shift_ratio: 0.28
```

冻结参数映射为空或字段不完整时，正式测试和展示命令会快速失败。CLI 阈值参数仅用于 smoke test，不能代替正式冻结记录。

OC-SORT 工程线使用 `baseline`、`v1`、`v2` 递增命名。只有重大逻辑变化并完成全部 20 个序列真实评估后才能新增版本；普通参数试验仍属于当前开发过程，不创建正式版本。

## 轻量门槛

默认门槛位于 `detection.yaml` 的 `limits`：

- 参数量 ≤ 10.1M；
- 权重/导出文件 ≤ 25 MB；
- batch-1 检测 ≥ 30 FPS；
- 完整跟踪 ≥ 25 FPS；
- 峰值显存 ≤ 4 GB。

门槛用于筛选，不会被合成为单一分数。
