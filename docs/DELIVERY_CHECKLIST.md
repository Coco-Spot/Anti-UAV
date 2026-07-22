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
- `yolo_per_frame` 无追踪基线和五种追踪器均完整覆盖 20 个序列，结果明确记录第三方实现版本、官方配置哈希和完整默认参数。
- 六种方法使用同一个 YOLO26s 权重、相同输入尺寸、检测阈值和20个序列。
- `latest` 只在用户审核新协议结果并明确同意后更新。

## 最终项目交付完成

- `outputs/reports/official-defaults-v1/benchmark.md` 包含实验与数据说明、检测比较、追踪比较。
- 数据来源、版本、许可、划分、数量、预处理和排除项完整。
- 指标完整，缺失项可见，最佳方案遵循冻结的明确规则。
- 工程主方案同时报告质量、稳定性、最差序列表现、速度、延迟和实现复杂度，并与速度优先备选分开说明。
- 最佳检测权重位于 `artifacts/models/best_detector.pt`。
- 最佳追踪器第1、7、14、20名序列的 H.264/yuv420p 视频位于 `outputs/videos/<best_tracker>/official-defaults-v1/`，可播放并可追溯。
- 原始逐帧 YOLO baseline 与每个优化版本均输出 baseline 排名固定的同四个序列，分别位于 `outputs/videos/yolo_per_frame/<version>/`。
- 每个成品视频版本目录恰好包含四段 MP4 和一个汇总20序列整体表现的 `README.md`，不包含实验 JSON、配置或 provenance。
- 每个视频版本对应的 `outputs/results/` 目录包含完整机器结果和整体说明文档。
- `anti-uav verify` 通过。

## 路径边界

| 路径 | 用途 | 正式输入或交付 |
| --- | --- | --- |
| `config/experiments/` | 两份正式实验配置 | 是 |
| `outputs/dataset/` | 数据清单和入口 | 输入，可重建 |
| `outputs/runs/` | 训练与调试中间结果 | 否 |
| `outputs/models/candidates/` | 候选权重 | 中间产物 |
| `outputs/results/benchmark/` | 逐帧 YOLO 基线与五种追踪器的原始指标、紧凑汇总和结论 | 是 |
| `outputs/reports/official-defaults-v1/benchmark.md` | 人类可读报告 | 是 |
| `artifacts/models/best_detector.pt` | 验收后的最佳权重 | 是 |
| `outputs/intermediate/` | 成功运行后删除的可再生中间产物 | 否 |
| `outputs/failures/` | 失败运行的日志、配置与必要现场 | 否，保留排错 |
| `outputs/videos/<best_tracker>/official-defaults-v1/` | 最佳追踪器按固定排名选出的四段视频 | 是 |
| `outputs/videos/yolo_per_frame/<version>/` | 原始 baseline 与优化版本的同序列对比视频 | 是 |
| `outputs/videos/external/` | 用户视频最终推理结果 | 是 |
