# 脚本说明

脚本只保留一条主线：YOLO26n 检测训练/评估，再接检测辅助追踪。

| 文件 | 职责 |
| --- | --- |
| `dataset_tools.py` | 准备 DUT、tracking 抽帧、外部 UAV 数据，并生成统一 YOLO26 数据入口 |
| `model_tools.py` | YOLO26n 训练、检测 benchmark、导出和外部数据评估 |
| `tracking_tools.py` | 长视频生成、单视频追踪和 tracking 指标评估 |
| `report_tools.py` | 最终报告生成、loss 曲线和交付物校验 |
| `common.py` | YAML/config 共享工具 |

## 数据

```bash
python scripts/dataset_tools.py dut-detection
python scripts/dataset_tools.py tracking-yolo
python scripts/dataset_tools.py external-uav
python scripts/dataset_tools.py combined-yolo26
```

## 检测

```bash
python scripts/model_tools.py train \
  --data data/yolo26_counter_uav_all.yaml \
  --model models/drone_v3.pt \
  --profile balanced \
  --epochs 15 \
  --device 0 \
  --lr0 0.0004 \
  --optimizer AdamW \
  --cos-lr \
  --name yolo26n_v3_1_lowlr \
  --model-output-name drone_v3.1
```

```bash
python scripts/model_tools.py benchmark \
  --weights models/drone_v3.1.pt \
  --data data/yolo26_counter_uav_all.yaml \
  --source data/combined_yolo26/images/val \
  --imgsz 640 --device 0 --half --with-val
```

## 追踪

```bash
python scripts/tracking_tools.py evaluate --sequence video08 --detector-weights models/drone_v3.1.pt --det-device 0 --det-half
python scripts/tracking_tools.py evaluate --sequence video09 --detector-weights models/drone_v3.1.pt --det-device 0 --det-half
python scripts/tracking_tools.py dut-videos --config config/tracking_best_model.yaml
```

当前追踪算法是 YOLO26n 检测辅助 KCF：YOLO 负责初始化和周期/失败重捕获，KCF 负责帧间高速跟踪；候选检测框会经过置信度、IoU、中心位移、面积和宽高比过滤。后续可以在 `tracking_tools.py` 旁新增 ByteTrack/BoT-SORT、OC-SORT、Siamese SOT 或光流补偿分支，并沿用 `evaluate` 的 mean IoU、bad rate、detector runs 和 FPS 指标做横向比较。

## 报告

```bash
python scripts/report_tools.py final-readme
python scripts/report_tools.py verify --config config/tracking_best_model.yaml
```
