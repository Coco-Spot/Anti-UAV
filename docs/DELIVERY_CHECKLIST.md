# Anti-UAV 交付验收清单

## 开发任务完成

- 改动职责清楚，没有重复配置、业务硬编码或无关重构。
- 相关 `pytest` 和 `ruff check src tests` 通过，或明确记录未验证范围。
- 错误、缺失和部分失败不会返回伪成功或默认零指标。
- 差异中没有用户改动回退、数据、密钥、缓存、大文件或机器专属路径。

## 正式实验完成

- 运行仅依赖两份正式配置和固定命令，完整配置随结果保存。
- 检测与追踪使用公平、冻结且无泄漏的数据协议。
- 原始指标来自真实完整运行，失败和缺失清晰可见。
- 每次运行可追溯到数据清单、权重、代码、环境、硬件和种子。
- 检测和全部 20 个追踪序列的结果统一写入 `outputs/results/benchmark/`。
- 每个追踪器均完整覆盖 20 个序列，结果明确记录参数来源和描述性评估状态。
- `latest` 只在用户审核新协议结果并明确同意后更新。

## 最终项目交付完成

- `outputs/reports/benchmark.md` 包含实验与数据说明、检测比较、追踪比较。
- 数据来源、版本、许可、划分、数量、预处理和排除项完整。
- 指标完整，缺失项可见，最佳方案遵循冻结的明确规则。
- 最佳检测权重位于 `artifacts/models/best_detector.pt`。
- OC-SORT baseline 的代表性 H.264/yuv420p 视频位于 `outputs/videos/ocsort/baseline/`，可播放并可追溯。
- `anti-uav verify` 通过。

## 路径边界

| 路径 | 用途 | 正式输入或交付 |
| --- | --- | --- |
| `config/experiments/` | 两份正式实验配置 | 是 |
| `outputs/dataset/` | 数据清单和入口 | 输入，可重建 |
| `outputs/runs/` | 训练与调试中间结果 | 否 |
| `outputs/models/candidates/` | 候选权重 | 中间产物 |
| `outputs/results/benchmark/` | 五种追踪器的原始指标、紧凑汇总和结论 | 是 |
| `outputs/results/ocsort/<version>/` | OC-SORT baseline、v1、v2 等工程版本的原始结果 | 是 |
| `outputs/reports/benchmark.md` | 人类可读报告 | 是 |
| `artifacts/models/best_detector.pt` | 验收后的最佳权重 | 是 |
| `outputs/intermediate/` | 成功运行后删除的可再生中间产物 | 否 |
| `outputs/failures/` | 失败运行的日志、配置与必要现场 | 否，保留排错 |
| `outputs/videos/ocsort/<version>/` | OC-SORT 各正式版本的代表性视频 | 是 |
| `outputs/videos/external/` | 用户视频最终推理结果 | 是 |
