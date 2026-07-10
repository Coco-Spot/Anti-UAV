# YOLO26n 轻量反无人机检测与追踪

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
