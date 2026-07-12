# 旧架构归档

本目录保存统一 `anti-uav` CLI 之前的关键实现与结果，仅用于历史追溯，不是当前实验入口。

## 保留内容

- `scripts/`：旧数据处理、训练、评估、追踪和报告脚本的源码快照；
- `config/`：旧追踪配置，其中 `tracking_best_model.yaml` 对应最终归档模型；
- `models/drone_v3.1.pt`：旧流程最终采用的 YOLO26n 权重；
- `results/MODEL_EVALUATION.md`：旧模型与追踪方案的指标汇总；
- `results/raw_metrics/`：支撑汇总表的原始 JSON/CSV。

## 使用限制

旧流程使用过当前正式协议明确排除的本地派生数据，数据划分、候选模型和评估口径也与当前流程不同。因此，这些权重和指标不能进入新架构的模型排名、最佳方案选择或最终交付结论。

旧脚本按仓库根目录的历史路径编写，其中部分默认路径所指向的数据、中间模型和输出已经清理。若需复验，应先依据源码和配置重建隔离环境，不应把旧参数写入 `config/experiments/detection.yaml` 或 `config/experiments/tracking.yaml`。
