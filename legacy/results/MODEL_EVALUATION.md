# 旧架构模型与追踪评估摘要

本文只整理旧流程已经产生的真实指标，不补写缺失项，也不把不同数据划分或测量条件的结果强行合并。原始记录位于 `raw_metrics/`。

## 归档主模型

| 项目 | 内容 |
| --- | --- |
| 模型 | YOLO26n v3.1 |
| 权重 | `legacy/models/drone_v3.1.pt` |
| 文件大小 | 约 5.2 MB |
| 旧流程默认部署 | `imgsz=640`、CUDA、FP16，检测辅助 KCF |

该模型曾使用当前正式协议排除的 DUT tracking 抽帧派生检测数据，因此只能作为旧流程归档，不能参与当前三模型正式比较。

## 检测评估

旧报告记录的 YOLO11n 基线尺寸扫描如下。记录只包含速度和 mAP，未保存 Precision、Recall 等完整字段。

| 模型 | imgsz | FPS | ms/img | mAP50 | mAP75 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n tuned 20ep | 416 | 83.2 | 12.0 | 0.688 | 0.336 | 0.368 |
| YOLO11n tuned 20ep | 512 | 79.5 | 12.6 | 0.790 | 0.440 | 0.447 |
| YOLO11n tuned 20ep | 640 | 67.1 | 14.9 | 0.842 | 0.538 | 0.504 |
| YOLO11n tuned 20ep | 768 | 71.7 | 13.9 | 0.875 | 0.606 | 0.542 |

v3 与 v3.1 在旧流程同条件记录中的结果如下：

| 模型 | imgsz | FPS | ms/img | Precision | Recall | mAP50 | mAP75 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n v3 | 576 | 71.9 | 13.9 | 0.903 | 0.737 | 0.788 | 0.448 | 0.443 |
| YOLO26n v3 | 640 | 47.8 | 20.9 | 0.903 | 0.755 | 0.806 | 0.465 | 0.457 |
| YOLO26n v3.1 | 416 | 76.6 | 13.1 | 0.890 | 0.694 | 0.759 | 0.380 | 0.409 |
| YOLO26n v3.1 | 512 | 55.5 | 18.0 | 0.905 | 0.759 | 0.822 | 0.489 | 0.467 |
| YOLO26n v3.1 | 576 | 73.4 | 13.6 | 0.925 | 0.775 | 0.847 | 0.530 | 0.496 |
| YOLO26n v3.1 | 640 | 56.9 | 17.6 | 0.923 | 0.795 | 0.860 | 0.546 | 0.509 |

## 检测辅助 KCF 追踪评估

以下是旧最终配置在两个 1500 帧序列上的记录。GT 仅用于离线评估；旧协议与当前冻结测试协议不同。

| 序列 | 帧数 | FPS | mean IoU | p10 IoU | bad rate（IoU < 0.2） | detector runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| video08 | 1500 | 49.2 | 0.765 | 0.503 | 0.033 | 343 |
| video09 | 1500 | 67.7 | 0.880 | 0.748 | 0.055 | 879 |

## 外部 Drone Dataset (UAV) 补测

| 评估范围 | 模型 | Precision | Recall | mAP50 | mAP75 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 固定 split val | v4 previous DUT best | 0.624 | 0.479 | 0.448 | 0.048 | 0.134 |
| 固定 split val | v5 external UAV | 0.768 | 0.614 | 0.722 | 0.276 | 0.343 |
| 全量参考，非严格泛化指标 | v5 external UAV | 0.847 | 0.813 | 0.887 | 0.589 | 0.524 |

## 原始记录映射

- `raw_metrics/benchmark_speed_accuracy.json`：YOLO11n 尺寸扫描；
- `raw_metrics/yolo26_v3_matched_detection_benchmark.json`：v3 对照；
- `raw_metrics/yolo26_v31_detection_benchmark.json`：v3.1 的 576/640 评估；
- `raw_metrics/yolo26_v31_fast_detection_benchmark.json`：v3.1 的 416/512 扫描；
- `raw_metrics/tracking_eval_v31_config_video08.json`、`video09.json`：最终旧追踪配置；
- `raw_metrics/external_split_val_comparison.json`、`external_all_eval.json`：外部数据补测；
- `raw_metrics/training_results.csv`：归档训练过程指标。
