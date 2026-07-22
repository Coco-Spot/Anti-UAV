# Anti-UAV 轻量无人机检测与追踪

本项目研究单无人机的检测与追踪。当前重点问题是：无人机快速运动时容易产生模糊；进入建筑群、屋顶等复杂背景后，目标与背景颜色接近、对比度下降，YOLO 容易漏检。直接降低置信度又会增加窗户、建筑边缘和树枝等背景误检，局部外观跟踪也容易吸附到相似纹理并发生漂移。当前正式实验固定检测精度最高的 YOLO26s，统一比较逐帧 YOLO 基线与五种追踪器的官方默认算法和参数。

## 数据集与来源

当前实验只使用 **DUT Anti-UAV（Dalian University of Technology Anti-UAV）**。该数据集由大连理工大学团队发布，作者为 Jie Zhao、Jingshu Zhang、Dongdong Li 和 Dong Wang，对应论文为 *Vision-Based Anti-UAV Detection and Tracking*，发表于 IEEE Transactions on Intelligent Transportation Systems（2022）。

- 官方仓库：[wangdongdut/DUT-Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV)
- 论文：[DOI 10.1109/TITS.2022.3177627](https://doi.org/10.1109/TITS.2022.3177627)
- 官方仓库许可证：Apache-2.0

DUT Anti-UAV 是可见光数据集，包含相互独立的检测和跟踪两部分：

| 子集 | 数据集包含的内容 | 本实验实际使用的内容 |
| --- | --- | --- |
| Detection | 共 10,000 张可见光图像，官方提供 train、val、test；每张图像使用人工目标框标注无人机 | 使用来源方原始 train 的 5,200 张图训练，使用原始 val 的 2,600 张图验证；未使用官方 test |
| Tracking | 20 个 RGB 视频序列，包含短时和长时跟踪场景；每帧提供单无人机位置标注 | 使用全部 20 个序列、24,804 帧统一评估；评测后再从中选择 4 个代表性序列生成视频 |

本地文件与用途如下：

- `data/dut/detection/train/img/`：5,200 张检测训练图像；
- `data/dut/detection/train/xml/`：对应的 VOC XML 无人机框标注；
- `data/dut/detection/val/img/`：2,600 张检测验证图像；
- `data/dut/detection/val/xml/`：对应的 VOC XML 无人机框标注；
- `data/dut/tracking/Anti-UAV-Tracking-V0/`：20 个跟踪序列，共 24,804 张 RGB 帧；
- `data/dut/tracking/Anti-UAV-Tracking-V0GT/`：20 个逐帧 GT 文件，标注格式为 `x y width height`。

跟踪指标统一覆盖 `video01` 至 `video20`。完整评测结束后，最佳追踪器按自己的逐序列排名选择第1、7、14、20名生成最终方案展示视频。逐帧 YOLO 版本对比使用独立规则：只根据原始 baseline 的完整20序列结果确定第1、7、14、20名，v1及后续版本固定输出同一组序列。展示选择不参与参数选择，所有追踪参数在评估前冻结并随结果保存。

检测训练只读取 Detection 子集的原始 train，验证只读取原始 val。Tracking 子集不加入检测训练，GT 只用于评价，不用于初始化、重捕获或推理回退。

仓库本地还存在 `data/external/drone_dataset_uav/`，但其可靠来源、许可证和来源方标准划分尚未确认，因此在 [`config/datasets/detection.yaml`](config/datasets/detection.yaml) 中保持禁用，不参与当前训练、验证或测试。

## 已完成的实验

### 检测实验

在相同数据划分、输入尺寸 640、10 epoch 和 seed 42 条件下，对 YOLO11n、YOLO26n、YOLO26s 进行快速比较。

| 检测器 | Precision | Recall | F1 | mAP50 | mAP50-95 | batch-1 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 0.9308 | 0.7431 | 0.8264 | 0.8121 | 0.4721 | **94.89** |
| YOLO26n | 0.9004 | 0.7731 | 0.8319 | 0.8416 | 0.4971 | 64.24 |
| YOLO26s | 0.9254 | **0.8283** | **0.8741** | **0.8901** | **0.5422** | 56.59 |

本轮快速实验中，YOLO26s 的召回率和 mAP 最高，YOLO11n 的推理速度最高。以上为单种子、短训练预算结果，不作为多种子最终结论。

### 跟踪实验

固定检测精度最高的 YOLO26s，在相同输入和20个完整序列上比较五个官方默认追踪器与逐帧 YOLO：

| 方法 | Success AUC | mean IoU | bad rate@IoU 0.2 | FPS |
| --- | ---: | ---: | ---: | ---: |
| TrackTrack | **0.6871** | **0.6948** | **0.0745** | 44.51 |
| BoT-SORT | 0.6869 | 0.6941 | 0.0764 | 44.35 |
| 逐帧 YOLO（无追踪） | 0.6851 | 0.6928 | 0.0756 | 91.77 |
| ByteTrack | 0.6771 | 0.6842 | 0.0766 | 84.82 |
| OC-SORT | 0.6770 | 0.6840 | 0.0766 | 85.38 |
| KCF | 0.1194 | 0.0793 | 0.8818 | 3507.12* |

`official-defaults-v1` 使用 OpenCV 4.13.0 默认 KCF、Ultralytics 8.4.86 官方 YAML 和统一 `detection_confidence=0.10`。KCF 丢失后直接返回 `LOST`，因此其高 FPS 主要反映低计算覆盖，必须与 AUC 和 bad rate 一起解读。旧协议结果统一保留在根目录 `legacy/`，不进入当前报告。

综合 bad rate、AUC、ID 切换、最差序列表现、FPS、P95 延迟和实现复杂度后，工程主方案仍推荐 TrackTrack：平均 44.51 FPS、最慢序列 37.45 FPS、P95 26.49 ms，满足25 FPS门槛；总 ID 切换685次，少于 BoT-SORT 的1088次和 ByteTrack/OC-SORT的1197次。若产品只需要逐帧目标框、不需要轨迹 ID，则速度优先备选是逐帧 YOLO（91.77 FPS、P95 14.01 ms）。

TrackTrack 的逐序列第1、7、14、20名分别是 `video09`、`video07`、`video15`、`video16`。

### 逐帧 YOLO 防误检工程原型

针对目标与背景颜色接近、目标消失后仍锁定背景的问题，`deployment.yolo_guarded` 在逐帧 YOLO 上增加了连续确认、边缘候选抑制、位置/尺度连续性检查和高置信重新捕获。该方案仍然每帧调用 YOLO，不提供轨迹 ID，且不会覆盖上述官方默认基线。

| 指标（20序列、24,804帧） | 原始逐帧 YOLO | yolo_per_frame v1 |
| --- | ---: | ---: |
| Success AUC | **0.6851** | 0.6520 |
| bad rate@IoU 0.2 | **0.0756** | 0.1257 |
| 序列平均 absent false-positive rate | 0.2421 | **0.1094** |
| 无目标帧误检数 / 2,586 | 879 | **99** |
| 有目标帧错误框数 | 1,232 | **33** |
| 有目标帧漏检数 | **691** | 2,881 |
| FPS | **91.77** | 91.52 |

该模式将无目标帧误检降低 88.7%，将有目标帧错误框降低 97.3%，但会更频繁地输出 `LOST`，因此 AUC 下降 0.0331。它适用于“宁可暂时报丢失，也不锁错背景”的精度优先场景，不替代 TrackTrack 主方案。结果按outputs分类为 `yolo_per_frame/v1`，简要说明见 `outputs/results/engineering/tracking/yolo_per_frame/v1/README.md`。参数参考了当前20序列的错误诊断，本轮全量结果只能标记为工程原型；严格的正式结论仍需在独立开发/验证集定参后冻结，再对未参与定参的测试集运行。

原始逐帧 YOLO baseline 的完整评估及说明位于 `outputs/results/benchmark/tracking/yolo_per_frame/official-defaults-v1/`，四段视频位于 `outputs/videos/yolo_per_frame/baseline/`。baseline 排名固定得到 `video09`、`video07`、`video15`、`video16`；v1 和后续版本均沿用这四段视频进行同场景对比。

CLAHE、反锐化、困难背景样本微调和深度 ReID 尚未完成相同协议下的正式对比，因此不写入当前性能结论。

## 使用入口

正式参数只维护在：

- [`config/experiments/detection.yaml`](config/experiments/detection.yaml)
- [`config/experiments/tracking.yaml`](config/experiments/tracking.yaml)

```bash
pip install -e ".[dev]"
anti-uav data inventory
anti-uav data build-manifest
anti-uav train detector --candidate yolo26s --seed 42
```

完整运行顺序见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)，评价口径见 [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md)，困难场景说明见 [`docs/DIFFICULT_SCENES.md`](docs/DIFFICULT_SCENES.md)。
当前结果与输出路径见 [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md)。
