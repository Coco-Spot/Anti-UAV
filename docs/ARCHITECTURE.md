# Anti-UAV 架构与模块边界

## 架构原则

项目采用模块化单体和扁平 Python 包，遵循数据、模型运行、指标计算、报告与交付分离。当前规模不引入注册器、插件系统、复杂继承树或多层目录；只有模块明显过大或包含多个独立职责时才升级为子包。

## 模块职责

| 模块 | 核心职责 | 不应承担 |
| --- | --- | --- |
| `anti_uav.cli` | 参数解析、命令编排 | 训练、指标或追踪算法实现 |
| `anti_uav.config` | 加载并校验两份正式配置 | 保存结果、业务算法 |
| `anti_uav.manifest` | 数据盘点、去重、划分、清单和标签校验 | 训练、排名 |
| `anti_uav.detection` | 检测适配、训练、推理、测速和导出 | 追踪调参、报告排版 |
| `anti_uav.tracking` | 追踪适配、状态更新、序列运行、逐帧结果 | 检测训练、最终排名 |
| `anti_uav.search` | 历史搜索入口的显式禁用保护 | 运行搜索、正式评估、最终结论 |
| `anti_uav.evaluation` | 目标模块：指标、协议校验和聚合 | 运行模型、生成报告 |
| `anti_uav.reporting` | 读取标准结果并生成固定报告 | 推理、篡改或补算原始指标 |
| `anti_uav.showcase` | 目标模块：用冻结结果叠加并编码视频 | 调参、选择最佳算法 |
| `anti_uav.verification` | 校验权重、报告、视频和交付边界 | 生成实验结论 |
| `anti_uav.runtime` / `types` | 轻量 Runner 生命周期、哈希、序列化、运行信息和共享类型 | 具体检测或追踪业务 |

`evaluation.py` 和 `showcase.py` 是目标边界，不要求仅为改名立即迁移。修改相关功能时逐步抽取、迁移测试并保持现有入口兼容；不要创建只有一层转发的新文件。

## 正式数据流

1. `config` 读取配置；
2. `manifest` 生成可追溯清单；
3. `detection` 训练并输出原始预测；
4. `evaluation` 计算检测指标并筛选门槛内候选；
5. `tracking` 校验当前 OpenCV/Ultralytics 版本及官方默认参数，在全部 20 个 Tracking 序列输出逐帧结果；
6. `evaluation` 汇总全部 20 个序列并选出最佳追踪器；
7. `reporting` 生成数据说明和两块结果表；
8. `showcase` 为最佳追踪器生成最终展示视频；逐帧 YOLO 版本对比则从原始 baseline 排名固定第 1、7、14、20 名，所有后续版本复用；
9. `verification` 校验完整交付。

追踪实验固定使用检测精度最高的 YOLO26s；逐帧 YOLO 基线和五种官方默认追踪器统一评估全部 20 个序列。历史结果保留为独立产物，不进入新协议报告。

## 输出目录边界

当前结果按“任务/算法/版本/文件”组织：

- 检测：`outputs/results/benchmark/detection/<model>/<run>/metrics.json`；
- 正式追踪：`outputs/results/benchmark/tracking/<algorithm>/<protocol>/metrics.json`；
- 工程追踪：`outputs/results/engineering/tracking/<algorithm>/<version>/`；
- 视频：`outputs/videos/<algorithm>/<version>/`；
- 全局报告：`outputs/results/benchmark/<protocol>/summary.json` 和 `outputs/reports/<protocol>/benchmark.md`；
- 旧协议和已替代产物：根目录 `legacy/`。

当前报告、展示选择和交付验证不读取根目录 `legacy/`。共享权重、数据清单、训练目录和运行清单不属于算法结果，继续分别保存在 `models/`、`dataset/`、`runs/` 和 `manifests/`。

报告和视频只能消费冻结后的标准结果，不能反向改变配置、候选或评价规则。

`outputs/videos/yolo_per_frame/baseline/` 保存优化前的原始逐帧 YOLO 四段参考视频，`v1/`、`v2/` 等后续目录必须输出相同序列。baseline 视频可直接由正式 `metrics.json` 中保存的逐帧预测重建，无需重新推理。

每个成品视频版本目录只允许保存成品 MP4 和一个 `README.md`。README 汇总当前算法在完整20序列上的整体表现并指向对应 `outputs/results/` 目录；指标 JSON、逐帧预测、运行清单和参数文件不得复制进视频目录。对应结果目录必须提供自己的整体说明文档。

## 实现约束

- 依赖方向为 `cli -> 业务模块 -> runtime/types`，不得循环导入或依赖可变全局状态。
- 第三方框架调用集中在对应适配模块，Ultralytics API 不散落到 CLI、报告或验证模块。
- 算法运行和指标计算分离；指标函数尽量是纯函数。
- 模块通过明确参数、共享类型和稳定 JSON 结构传递数据。
- CLI 只负责编排，业务逻辑下沉；新增算法使用统一适配接口。
- 轻量 Runner 只统一运行状态、配置、输入指纹和产物引用，不复制数据、权重、逐帧结果或视频。
- 每个模块有单元测试，跨模块流程有少量集成测试，不以端到端测试替代单元测试。
