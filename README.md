# Anti-UAV 轻量检测与追踪研究

当前研究分支使用模块化单体架构，对 YOLO11n、YOLO26n、YOLO26s 和五种跟踪器执行可复现的 10-epoch 快速评估。检测训练只读取两个原始下载数据集：DUT Anti-UAV 与 Drone Dataset (UAV)；`data/tracking_yolo26`、`data/combined_yolo26` 和其他本地派生样本明确排除。

## v2 统一入口

```bash
pip install -e ".[dev]"
anti-uav data inventory
anti-uav data build-manifest
anti-uav train detector --candidate yolo11n --seed 42
anti-uav benchmark --name yolo11n-seed42 \
  --weights outputs/models/candidates/yolo11n-seed42.pt \
  --output benchmarks/latest/detection/yolo11n-seed42.json
```

统一命令还包括 `eval detection`、`eval tracking`、`export`、`showcase`、`report` 和 `verify`。所有训练运行都会保存数据清单哈希、权重哈希、代码提交、硬件、环境、完整配置和原始指标。

## 数据边界

- 检测训练：DUT detection 原始 train；Drone Dataset (UAV) 原始图片按 SHA-256 固定 80/20 划分。
- 检测验证：DUT detection 原始 val 与 external UAV 的固定 val。
- 跟踪调参：`video04`、`video11`、`video14`、`video17`。
- 跟踪测试：其余 16 个 DUT 原始 tracking 序列。
- 跟踪帧不加入检测训练；GT 只用于评价，禁止用于 tracker 初始化或回退。

## 代码结构

| 模块 | 职责 |
| --- | --- |
| `anti_uav.manifest` | 原始数据盘点、哈希去重、split 与 YOLO 图片列表 |
| `anti_uav.detection` | 三模型训练、验证、batch-1 延迟与导出 |
| `anti_uav.tracking` | detector-first KCF 状态机与 Ultralytics MOT 适配 |
| `anti_uav.reporting` | 原始指标聚合和表格生成 |
| `anti_uav.verification` | 权重、视频、Git 数据策略和交付验收 |

下面保留上一版交付结果作为历史参考；其指标使用过本轮排除的派生数据，不参与 v2 正式候选排名。

当前主线是轻量 YOLO26n 检测器 `models/drone_v3.1.pt`，配合检测辅助 KCF 完成无人机长序列追踪。项目不再只使用 DUT：训练/验证入口已合并 DUT detection、DUT tracking 抽帧标注和外部 Drone Dataset (UAV)。

## 当前交付

| 内容 | 路径 |
| --- | --- |
| 主模型 | `models/drone_v3.1.pt` |
| 统一数据入口 | `data/yolo26_counter_uav_all.yaml` |
| 跟踪配置 | `config/tracking_best_model.yaml` |
| 最终报告 | `outputs/final/README.md` |
| 两段长视频 | `outputs/final/videos/` |

## CUDA 环境

使用现成 conda 环境 `uav-sot`：

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

已验证该环境为 `torch 2.12.1+cu130`，CUDA 可用，GPU 为 RTX 4060 Laptop GPU。

## 一条主流程

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/dataset_tools.py combined-yolo26
```

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/model_tools.py benchmark \
  --weights models/drone_v3.1.pt \
  --data data/yolo26_counter_uav_all.yaml \
  --source data/combined_yolo26/images/val \
  --imgsz 640 --samples 256 --warmup 16 --batch 16 \
  --device 0 --half --with-val \
  --json-out outputs/final/metrics/yolo26_v31_detection_benchmark.json \
  --md-out outputs/final/metrics/yolo26_v31_detection_benchmark.md
```

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/tracking_tools.py dut-videos \
  --config config/tracking_best_model.yaml
```

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python scripts/report_tools.py verify \
  --config config/tracking_best_model.yaml
```

## 当前算法

- 检测：YOLO26n / YOLO26 v3.1 单类别无人机检测器，输入默认 `imgsz=640`，CUDA `device=0`，FP16 推理。
- 追踪：YOLO 初始化目标框，OpenCV KCF 做帧间高速单目标跟踪；KCF 丢失或每 30 帧周期校正时触发 YOLO 重检测，并用置信度、IoU、中心位移、框面积和宽高比过滤候选。
- 评估：检测阶段单独看 Precision、Recall、mAP50、mAP50-95 和 FPS；追踪阶段看 mean IoU、p10 IoU、bad rate、detector runs 和整段视频 FPS。

## v3.1 结果摘要

| 模型 | imgsz | FPS | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 matched | 640 | 47.8 | 0.903 | 0.755 | 0.806 | 0.457 |
| v3.1 matched | 640 | 56.9 | 0.923 | 0.795 | 0.860 | 0.509 |

追踪最终配置使用 `models/drone_v3.1.pt`、KCF、CUDA FP16、1500 帧长序列：`video08 mean IoU=0.765 / FPS=49.2`，`video09 mean IoU=0.880 / FPS=67.7`。

## 后续追踪计划

优先探索 ByteTrack / BoT-SORT 做检测框关联，OC-SORT / HybridSORT 做运动一致性增强，SiamRPN++ / SiamMask / LightTrack 做更强单目标跟踪，KLT/光流做短时低成本补偿。Transformer SOT 如 OSTrack / MixFormer 作为离线高精度研究分支，不作为当前轻量默认方案。

## 重训结论

不建议从随机初始化重头训练。v3.1 已在 `models/drone_v3.pt` 上用全部可用数据低学习率联合微调，保持 5.2 MB 级别 YOLO26n 体量，轻量且高效。只有在补齐 MAV-VID、Drone-vs-Bird、完整 Drone-detection-dataset 等外部数据并完成标注统一后，才值得做更长周期的重新联合训练。
