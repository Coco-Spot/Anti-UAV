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
- 机器结果写入 `benchmarks/latest/detection/`、`benchmarks/latest/tracking/` 和 `benchmarks/latest/summary.json`。
- `latest` 只在这一轮所有必要结果完整且验证通过后更新。

## 最终项目交付完成

- `outputs/benchmark_report.md` 包含实验与数据说明、检测比较、追踪比较。
- 数据来源、版本、许可、划分、数量、预处理和排除项完整。
- 指标完整，缺失项可见，最佳方案遵循冻结的明确规则。
- 最佳检测权重位于 `artifacts/models/best_detector.pt`。
- 代表性 H.264/yuv420p 视频位于 `outputs/final/videos/benchmark/`，可播放并可追溯。
- `anti-uav verify` 通过。

## 路径边界

| 路径 | 用途 | 正式输入或交付 |
| --- | --- | --- |
| `config/experiments/` | 两份正式实验配置 | 是 |
| `outputs/dataset/` | 数据清单和入口 | 输入，可重建 |
| `outputs/runs/` | 训练与调试中间结果 | 否 |
| `outputs/models/candidates/` | 候选权重 | 中间产物 |
| `benchmarks/latest/` | 原始指标和汇总 | 是 |
| `outputs/benchmark_report.md` | 人类可读报告 | 是 |
| `artifacts/models/best_detector.pt` | 验收后的最佳权重 | 是 |
| `outputs/intermediate/showcase/` | 展示视频的可删除中间产物 | 否 |
| `outputs/final/videos/benchmark/<version>/` | 各逻辑版本验收后的四段代表性视频 | 是 |
| `outputs/final/videos/external/<version>/` | 各逻辑版本的用户视频最终推理结果 | 是 |
