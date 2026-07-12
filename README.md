# Anti-UAV 轻量无人机检测与追踪

本项目研究单无人机的检测与追踪。当前重点问题是：无人机快速运动时容易产生模糊；进入建筑群、屋顶等复杂背景后，目标与背景颜色接近、对比度下降，YOLO 容易漏检。直接降低置信度又会增加窗户、建筑边缘和树枝等背景误检，传统相关滤波跟踪器也可能吸附到相似纹理并发生漂移。

## 数据集与来源

当前实验只使用 **DUT Anti-UAV（Dalian University of Technology Anti-UAV）**。该数据集由大连理工大学团队发布，作者为 Jie Zhao、Jingshu Zhang、Dongdong Li 和 Dong Wang，对应论文为 *Vision-Based Anti-UAV Detection and Tracking*，发表于 IEEE Transactions on Intelligent Transportation Systems（2022）。

- 官方仓库：[wangdongdut/DUT-Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV)
- 论文：[DOI 10.1109/TITS.2022.3177627](https://doi.org/10.1109/TITS.2022.3177627)
- 官方仓库许可证：Apache-2.0

DUT Anti-UAV 是可见光数据集，包含相互独立的检测和跟踪两部分：

| 子集 | 数据集包含的内容 | 本实验实际使用的内容 |
| --- | --- | --- |
| Detection | 共 10,000 张可见光图像，官方提供 train、val、test；每张图像使用人工目标框标注无人机 | 使用来源方原始 train 的 5,200 张图训练，使用原始 val 的 2,600 张图验证；未使用官方 test |
| Tracking | 20 个 RGB 视频序列，包含短时和长时跟踪场景；每帧提供单无人机位置标注 | 使用全部 20 个序列、24,804 帧；4 个序列用于参数搜索，另外 16 个序列用于冻结参数后的测试 |

本地文件与用途如下：

- `data/dut/detection/train/img/`：5,200 张检测训练图像；
- `data/dut/detection/train/xml/`：对应的 VOC XML 无人机框标注；
- `data/dut/detection/val/img/`：2,600 张检测验证图像；
- `data/dut/detection/val/xml/`：对应的 VOC XML 无人机框标注；
- `data/dut/tracking/Anti-UAV-Tracking-V0/`：20 个跟踪序列，共 24,804 张 RGB 帧；
- `data/dut/tracking/Anti-UAV-Tracking-V0GT/`：20 个逐帧 GT 文件，标注格式为 `x y width height`。

跟踪序列的实验划分：

- 参数搜索：`video04`、`video11`、`video14`、`video17`；
- 冻结后测试：`video01`、`video02`、`video03`、`video05`、`video06`、`video07`、`video08`、`video09`、`video10`、`video12`、`video13`、`video15`、`video16`、`video18`、`video19`、`video20`。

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

使用 YOLO26s seed 42 权重，在 4 个参数搜索序列上冻结参数，再在 16 个测试序列上比较 KCF、ByteTrack、BoT-SORT、OC-SORT 和 TrackTrack。

| 跟踪器 | Success AUC | mean IoU | bad rate@IoU 0.2 | FPS |
| --- | ---: | ---: | ---: | ---: |
| BoT-SORT | **0.6831** | **0.6899** | 0.0961 | 41.84 |
| OC-SORT | 0.6801 | 0.6870 | **0.0889** | 83.30 |
| TrackTrack | 0.6782 | 0.6846 | 0.1024 | 41.15 |
| ByteTrack | 0.6749 | 0.6812 | 0.0977 | 81.60 |
| KCF | 0.5948 | 0.5951 | 0.1777 | **141.31** |

BoT-SORT 在当前测试中取得最高 Success AUC，OC-SORT 的严重失败率更低且速度更高。KCF 速度最高，但跟踪成功率明显低于 detector-first MOT 方案。

CLAHE、反锐化、CSRT、困难背景样本微调和深度 ReID 尚未完成相同协议下的正式对比，因此不写入当前性能结论。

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

旧流程保存在 [`legacy/`](legacy/README.md)，仅用于历史追溯，不参与 v2 实验排名。
