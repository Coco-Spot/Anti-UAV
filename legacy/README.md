# 旧架构归档

本目录集中保存旧架构、旧输出结构和已被正式版本替代的实验产物，仅用于历史追溯，不是当前实验入口。当前新架构产物只保留在 `outputs/`。

## 保留内容

- `scripts/`：旧数据处理、训练、评估、追踪和报告脚本的源码快照；
- `config/`：旧追踪配置，其中 `tracking_best_model.yaml` 对应最终归档模型；
- `models/drone_v3.1.pt`：旧流程最终采用的 YOLO26n 权重；
- `results/MODEL_EVALUATION.md`：旧模型与追踪方案的指标汇总；
- `results/raw_metrics/`：支撑汇总表的原始 JSON/CSV；
- `results/benchmark/tracking/`：旧协议或早期 `*-test.json` 结果；
- `results/ocsort/`：早期 OC-SORT 独立工程线；
- `dataset/`：旧版数据清单和派生数据视图；
- `videos/`：早期 OC-SORT 和逐帧 YOLO 展示视频；
- `tracker_configs/`：不再作为正式入口的历史 tracker 配置；
- `OUTPUTS.md`：从旧输出目录迁入的产物说明。

## 使用限制

旧流程使用过当前正式协议明确排除的本地派生数据，数据划分、候选模型和评估口径也与当前流程不同。因此，这些权重和指标不能进入新架构的模型排名、最佳方案选择或最终交付结论。

旧脚本按仓库根目录的历史路径编写，其中部分默认路径所指向的数据、中间模型和输出已经清理。若需复验，应先依据源码和配置重建隔离环境，不应把旧参数写入 `config/experiments/detection.yaml` 或 `config/experiments/tracking.yaml`。

当前报告、展示选择和交付验证只读取 `outputs/` 下的新架构目录，不扫描本目录。Legacy 内容不能与当前结果混合排名。
