# 旧输出产物说明

根目录 `legacy/` 保存迁移前的旧输出结构和已被正式版本替代的实验产物，不参与当前报告、展示选择或交付验证。

主要内容：

- `results/benchmark/tracking/`：旧协议或早期 `*-test.json` 结果；
- `results/ocsort/`：早期OC-SORT独立工程线；
- `videos/ocsort/`：早期OC-SORT展示视频；
- `videos/yolo_per_frame/baseline/`：旧逐帧YOLO展示视频；
- `tracker_configs/`：不再作为当前正式入口的历史tracker配置。

当前有效结果使用以下结构：

- `outputs/results/benchmark/tracking/<algorithm>/<version>/metrics.json`；
- `outputs/results/benchmark/detection/<model>/<run>/metrics.json`；
- `outputs/results/engineering/tracking/yolo_per_frame/v1/`；
- `outputs/videos/<algorithm>/<version>/`。

Legacy 内容只用于审计和历史复现，不能与当前结果混合排名。
