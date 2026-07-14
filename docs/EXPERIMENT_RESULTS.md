# Anti-UAV 实验结果与输出结构

## 追踪器 benchmark

使用 YOLO26s seed 42 权重，在 DUT Tracking 的 `video01` 至 `video20` 全部序列上比较五种追踪器。四种 MOT 使用相同 baseline 输出逻辑，KCF 保留 detector-first 对照实现。

| 追踪器 | Success AUC | mean IoU | Coverage@0.5 | bad rate@IoU 0.2 | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| BoT-SORT | **0.6838** | **0.6910** | **0.8673** | 0.0804 | 40.65 |
| TrackTrack | 0.6800 | 0.6870 | 0.8608 | 0.0850 | 39.89 |
| OC-SORT | 0.6779 | 0.6851 | 0.8636 | **0.0748** | 77.49 |
| ByteTrack | 0.6739 | 0.6806 | 0.8578 | 0.0818 | 79.48 |
| KCF | 0.5980 | 0.5991 | 0.7546 | 0.1540 | **105.37** |

BoT-SORT 的 Success AUC 最高。综合精度、严重失败率、速度和部署复杂度，后续工程优化选择 OC-SORT。该选择不改变 benchmark 的原始排名规则。

机器结果位于：

- `outputs/results/benchmark/tracking/`：五种追踪器逐帧结果；
- `outputs/results/benchmark/summary.json`：紧凑的检测与追踪统一汇总，逐帧数据仍保留在各追踪器结果文件中；
- `outputs/reports/benchmark.md`：人类可读报告。

benchmark 保存全部 20 个序列的定量结果与结论，不保存展示视频。

## OC-SORT 工程实现

当前 OC-SORT 结果作为固定 `baseline`：

| 版本 | 状态 | Success AUC | mean IoU | Coverage@0.5 | bad rate@IoU 0.2 | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | complete | 0.6779 | 0.6851 | 0.8636 | 0.0748 | 77.49 |

当前目录：

- `outputs/results/ocsort/baseline/`：OC-SORT 原始指标；
- `outputs/videos/ocsort/baseline/`：四段代表性视频。

OC-SORT 工程优化按重大逻辑变化递增版本：当前原始方案为 `baseline`，第一次重大优化为 `v1`，第二次为 `v2`，依此类推。新版本只有在全部 20 个序列真实运行完成后才能写入结果表和正式输出目录；阈值微调、smoke test 或失败运行不创建正式版本。

当前没有独立的外部追踪验证集，因此 benchmark 定位为 DUT Tracking 全部 20 个序列上的描述性评估。
