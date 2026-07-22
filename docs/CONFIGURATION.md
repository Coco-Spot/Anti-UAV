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

正式输出固定采用 `outputs/results/benchmark/tracking/<algorithm>/<protocol>/metrics.json`；工程版本采用 `outputs/results/engineering/tracking/<algorithm>/<version>/`。旧扁平结果只能位于根目录 `legacy/`，不得重新写回当前结果目录。

成品视频目录 `outputs/videos/<algorithm>/<version>/` 只保存 MP4 和一个汇总20序列整体表现的 `README.md`。机器指标、逐帧结果、配置与 provenance 只能放在对应结果目录，且结果目录必须包含整体说明文档。

- `runtime` 统一管理 `imgsz`、`device`、`max_frames` 和六种方法共用的 `detection_confidence=0.10`；
- `baselines.yolo_per_frame` 固定无时序关联、每帧最高置信框和参数来源；
- `selection_rule` 固定为 Success AUC、FPS、bad rate 的顺序；
- `protocol.version=official-defaults-v1` 标识当前正式协议；
- `evaluation_sequences` 固定为全部 20 个 DUT Tracking 序列；
- `implementation_defaults` 完整记录 OpenCV 4.13.0 与 Ultralytics 8.4.86 的默认参数；
- MOT 官方输出含多个轨迹时，单目标评估适配器只取当帧最高置信轨迹，不加入跨帧连续性评分、锁定、平滑或项目自定义重捕获；
- 运行时直接读取第三方官方配置并逐字段校验，版本或参数不一致即失败；
- `showcase_selection` 固定从最佳追踪器选择第 1、7、14、20 名序列；
- `yolo_version_showcase_selection` 固定从原始 `yolo_per_frame` baseline 选择第 1、7、14、20 名，所有优化版本沿用；
- ReID、GMC、阈值和关联权重保持各官方 YAML 默认值，项目代码不得覆盖。

正式追踪固定使用配置中记录并校验哈希的 YOLO26s 权重。CLI 只接受该权重、算法和产物路径，序列、输入尺寸、检测阈值、设备及完整帧数均从 `tracking.yaml` 解析。MOT 追踪器直接使用官方 YAML，例如 ByteTrack：

```yaml
implementation_defaults:
  bytetrack:
    library: ultralytics
    version: 8.4.86
    config: bytetrack.yaml
    parameters:
      track_high_thresh: 0.25
      track_low_thresh: 0.1
      new_track_thresh: 0.25
      track_buffer: 30
```

KCF 使用 OpenCV `TrackerKCF_Params()` 默认值。YOLO 只负责首次发现并初始化目标；初始化后只调用 KCF `update()`，失败后输出 `LOST`，不周期检测、不重捕获。无追踪基线定义为：

```yaml
baselines:
  yolo_per_frame:
    temporal_association: false
    selection: highest_confidence
    parameter_provenance: fixed_common_detection_protocol
```

历史 `validation_sequences`、`mot_grid`、`kcf_grid`、`frozen_parameters` 和固定 `showcase_sequences` 字段均被正式配置校验拒绝。

## 轻量门槛

默认门槛位于 `detection.yaml` 的 `limits`：

- 参数量 ≤ 10.1M；
- 权重/导出文件 ≤ 25 MB；
- batch-1 检测 ≥ 30 FPS；
- 完整跟踪 ≥ 25 FPS；
- 峰值显存 ≤ 4 GB。

门槛用于筛选，不会被合成为单一分数。
