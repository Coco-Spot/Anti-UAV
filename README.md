# Anti-UAV 轻量无人机检测与追踪

本项目面向单无人机场景，建立轻量、可复现的检测与追踪实验流程。当前 v2 已完成三种 YOLO 检测器和五种跟踪器的快速对比，重点正在转向模糊、低对比度、复杂建筑背景和遮挡后的稳定跟踪。

## 当前面对的问题

无人机在天空等简单背景中较容易被检测，但进入建筑群、屋顶或玻璃幕墙附近后，目标颜色可能与背景接近；同时，快速运动会带来运动模糊、目标特征弱化和局部对比度下降。当前主要失效表现为：

- YOLO 对模糊、小尺寸或同色目标漏检；
- 直接降低全局置信度会召回更多弱目标，也会显著增加建筑边缘、窗户、树枝等背景误检；
- KCF、CSRT 一类局部外观跟踪器在短时漏检时可以补位，但容易把相似背景更新进模板，产生漂移或突然跳框；
- 目标完全遮挡或越过掩体后，现有轻量方案只能依赖检测器重新捕获，不具备可靠的长时身份再识别能力；
- 镜头剧烈晃动时，目标运动和相机全局运动混合，单纯依赖中心位置或局部纹理不够稳定。

因此，当前方向不是继续无条件降低检测阈值，而是同时改进困难样本训练、检测与运动联合门控，以及丢失后的保守重捕获。详细分析见 [`docs/DIFFICULT_SCENES.md`](docs/DIFFICULT_SCENES.md)。

## 当前 v2 方案

检测部分比较 YOLO11n、YOLO26n 和 YOLO26s，统一使用相同数据划分、输入尺寸、训练预算和评价脚本。追踪部分采用 detector-first 设计，比较：

- KCF：检测器初始化并周期性重捕获，相关滤波负责帧间补位；
- ByteTrack、BoT-SORT、OC-SORT、TrackTrack：由 YOLO 提供逐帧候选，再进行运动关联；
- SingleTargetManager：将多目标候选约束为至多一个输出框，并检查 track ID、中心位移、面积、宽高比和连续帧确认。

当前任意视频入口实现为 YOLO + OC-SORT + SingleTargetManager。它是现阶段的工程基线，不代表已经解决长遮挡再识别，也不等同于最终冻结的最佳组合。

正式实验参数只维护在：

- [`config/experiments/detection.yaml`](config/experiments/detection.yaml)
- [`config/experiments/tracking.yaml`](config/experiments/tracking.yaml)

## 已完成的实验

### 检测器快速评估

三个候选均使用 DUT Anti-UAV detection 的来源方 train/val，完成 seed 42、10 epoch、输入尺寸 640 的同条件快速评估。

| 检测器 | Precision | Recall | F1 | mAP50 | mAP50-95 | batch-1 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 0.9308 | 0.7431 | 0.8264 | 0.8121 | 0.4721 | 94.89 |
| YOLO26n | 0.9004 | 0.7731 | 0.8319 | 0.8416 | 0.4971 | 64.24 |
| YOLO26s | 0.9254 | **0.8283** | **0.8741** | **0.8901** | **0.5422** | 56.59 |

本轮快速实验中，YOLO26s 的 Recall 和 mAP 最高，YOLO11n 的推理速度最高。以上是单种子、短训练预算结果，用于当前候选比较，不作为多种子最终结论。

### 跟踪器快速评估

追踪实验使用 YOLO26s seed 42 权重，在 `video04`、`video11`、`video14`、`video17` 上搜索并冻结参数，再在其余 16 个 DUT tracking 序列上测试。

| 跟踪器 | Success AUC | mean IoU | bad rate@IoU 0.2 | FPS |
| --- | ---: | ---: | ---: | ---: |
| BoT-SORT | **0.6831** | **0.6899** | 0.0961 | 41.84 |
| OC-SORT | 0.6801 | 0.6870 | **0.0889** | 83.30 |
| TrackTrack | 0.6782 | 0.6846 | 0.1024 | 41.15 |
| ByteTrack | 0.6749 | 0.6812 | 0.0977 | 81.60 |
| KCF | 0.5948 | 0.5951 | 0.1777 | **141.31** |

结果表明，传统 KCF 虽然速度最高、检测调用率较低，但成功率和严重失败率明显弱于 detector-first MOT 方案。BoT-SORT 在当前测试中取得最高 Success AUC，OC-SORT 的 bad rate 更低且速度更高。最终选择仍严格遵循正式配置中的 Success AUC、FPS、bad rate 优先级，不能通过主观视频观感替代指标。

### 尚未完成的正式对比

以下方向目前只有问题分析或实现建议，尚未形成同协议正式结论：

- CLAHE、反锐化掩膜及组合预处理的消融实验；
- CSRT 与五种现有跟踪器的同条件比较；
- 建筑背景 hard negatives 和模糊正样本微调；
- 带深度外观特征的 ReID 跟踪；
- 多随机种子训练和最终冻结方案的代表性视频交付。

## 数据与评估边界

- 检测训练：当前仅使用 DUT detection 原始 train；
- 检测验证：当前仅使用 DUT detection 原始 val；
- 跟踪调参：`video04`、`video11`、`video14`、`video17`；
- 跟踪测试：其余 16 个 DUT 原始 tracking 序列；
- 跟踪测试帧不得加入检测训练；
- GT 只用于评价，禁止用于 tracker 初始化、重捕获或推理回退；
- 验证集只用于选择和调参，测试集只用于冻结后的最终评价；
- smoke test、主观视频观察和不兼容历史结果不得写成正式结论。

## 快速使用

```bash
pip install -e ".[dev]"

anti-uav data inventory
anti-uav data build-manifest

anti-uav train detector --candidate yolo26s --seed 42
anti-uav benchmark --name yolo26s-seed42 \
  --weights outputs/models/candidates/yolo26s-seed42.pt \
  --output benchmarks/latest/detection/yolo26s-seed42.json
```

统一命令还包括 `eval detection`、`eval tracking`、`export`、`showcase`、`report` 和 `verify`。完整运行顺序见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)，配置字段见 [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)。

## 代码结构

| 模块 | 职责 |
| --- | --- |
| `anti_uav.manifest` | 原始数据盘点、去重、划分、清单和标签校验 |
| `anti_uav.detection` | 检测训练、验证、推理、测速和导出 |
| `anti_uav.tracking` | 跟踪适配、单目标状态管理、序列运行和逐帧结果 |
| `anti_uav.search` | 仅在验证序列搜索参数并冻结候选 |
| `anti_uav.reporting` | 聚合真实结果并生成固定报告 |
| `anti_uav.verification` | 校验权重、视频、数据策略和交付边界 |

架构与模块边界见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，评价口径见 [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md)，最终验收项见 [`docs/DELIVERY_CHECKLIST.md`](docs/DELIVERY_CHECKLIST.md)。

## Legacy

旧流程的关键源码、配置和结果摘要保存在 [`legacy/`](legacy/README.md)，仅用于历史追溯，不参与 v2 排名或最终方案选择。
