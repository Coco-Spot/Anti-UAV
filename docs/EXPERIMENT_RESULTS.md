# Anti-UAV 实验结果与输出结构

## 当前正式协议状态

当前正式追踪协议为 `official-defaults-v1`：

- KCF 使用 OpenCV 4.13.0 默认实现和默认参数；
- ByteTrack、BoT-SORT、OC-SORT、TrackTrack 使用 Ultralytics 8.4.86 官方 YAML；
- 六种方法固定使用检测精度最高的 `outputs/models/candidates/yolo26s-seed42.pt`、输入尺寸 640 和检测置信度 0.10；
- `video01` 至 `video20` 全部进入统一测试和最终汇总。

`official-defaults-v1` 已在 RTX 4060 Laptop GPU 上完成六种方法的全部20序列测试。六份结果均为 `complete`，使用相同权重哈希 `f6e4aa7c...990d1f9` 和清单哈希 `60f14620...6d83cd2`。

| 方法 | Success AUC | mean IoU | bad rate@0.2 | FPS |
| --- | ---: | ---: | ---: | ---: |
| TrackTrack | **0.68713** | **0.69483** | **0.07449** | 44.51 |
| BoT-SORT | 0.68687 | 0.69414 | 0.07636 | 44.35 |
| 逐帧 YOLO | 0.68514 | 0.69280 | 0.07559 | 91.77 |
| ByteTrack | 0.67712 | 0.68415 | 0.07659 | 84.82 |
| OC-SORT | 0.67700 | 0.68400 | 0.07658 | 85.38 |
| KCF | 0.11941 | 0.07927 | 0.88181 | 3507.12* |

KCF 丢失后持续返回 `LOST`，其速度包含大量无追踪计算的帧，不能单独作为效率优势。

## 工程部署结论

工程候选首先要求具备时序关联、完整覆盖20序列且最慢序列不低于25 FPS，再依次比较 bad rate、Success AUC、ID切换、最差序列AUC、平均FPS和P95延迟。按该规则，主方案推荐 TrackTrack：

- bad rate 0.07449，为五个追踪器最低；
- Success AUC 0.68713，最差序列 AUC 0.27160；
- 总 ID 切换685次，低于BoT-SORT的1088次及ByteTrack/OC-SORT的1197次；
- 平均44.51 FPS，最慢序列37.45 FPS，P95延迟26.49 ms；
- 使用 `sparseOptFlow` GMC，ReID关闭，实现复杂度为中等。

若部署只输出逐帧目标框而不需要轨迹ID，逐帧YOLO是速度优先备选：91.77 FPS、最慢序列80.74 FPS、P95延迟14.01 ms，AUC仅比TrackTrack低0.0020，但不提供时序关联。

## 逐帧 YOLO 防误检工程评估

输出分类 `yolo_per_frame v1` 固定使用同一YOLO26s、输入尺寸640和逐帧检测，在输出端增加连续确认、边缘新目标抑制、位置/面积/宽高比连续性和高置信重新捕获。后端仍使用独立的 `yolo_guarded` 工程原型，不改变官方原始 `yolo_per_frame` 基线。完整20序列、24,804帧结果为：

| 指标 | 原始逐帧 YOLO | YOLO guarded | 变化 |
| --- | ---: | ---: | ---: |
| Success AUC | 0.68514 | 0.65203 | -0.03310 |
| mean IoU | 0.69280 | 0.65669 | -0.03611 |
| bad rate@0.2 | 0.07559 | 0.12568 | +0.05009 |
| 序列平均 absent false-positive rate | 0.24206 | 0.10940 | -54.80% |
| 帧加权无目标误检率 | 33.99%（879/2,586） | 3.83%（99/2,586） | -88.74% |
| 有目标帧错误框 | 1,232 | 33 | -97.32% |
| 有目标帧漏检 | 691 | 2,881 | +2,190 |
| FPS | 91.77 | 91.52 | -0.25 |
| P95延迟 | 14.01 ms | 13.68 ms | -0.33 ms |

结果说明该原型显著减少“找不到目标仍输出背景框”和相似背景跳框，但代价是更保守地输出 `LOST`。它是精度优先、防错误锁定的部署候选，不是全指标优于基线的替代品。

本原型参数参考了当前20序列的错误分布，结果文件明确记录 `tuning_on_evaluation_sequences=true` 和 `engineering_prototype_full_evaluation`，因此不得并入 `official-defaults-v1` 正式排名。严格无泄漏评测需先建立独立开发集重新定参。

## 历史结果隔离

6条旧协议结果已迁入 `legacy/results/benchmark/tracking/`。当前报告只扫描新架构中的算法/版本目录，不混入legacy结果。

当前报告只读取新结构中的6条 `official-defaults-v1` 结果；legacy仅供历史审计。

## 新结果与视频路径

- `outputs/results/benchmark/tracking/<algorithm>/official-defaults-v1/metrics.json`：逐帧YOLO与五个官方默认追踪器的逐帧结果；
- `outputs/results/benchmark/tracking/yolo_per_frame/official-defaults-v1/README.md`：优化前逐帧 YOLO baseline 的算法、20序列指标和固定视频排名说明；
- `outputs/results/benchmark/official-defaults-v1/summary.json`：紧凑汇总及展示选择；
- `outputs/reports/official-defaults-v1/benchmark.md`：人类可读报告；
- `outputs/intermediate/showcase/tracktrack/official-defaults-v1/`：本轮可再生原始展示视频；
- `outputs/videos/tracktrack/official-defaults-v1/`：本轮 H.264/yuv420p 成品视频；
- `outputs/videos/yolo_per_frame/baseline/`：原始逐帧 YOLO 的四段 H.264/yuv420p 对比视频；
- `legacy/`：旧协议、早期工程线、旧数据视图和旧展示视频。
- `outputs/results/engineering/tracking/yolo_per_frame/v1/full_evaluation.json`：防误检原型的20序列逐帧结果；
- `outputs/results/engineering/tracking/yolo_per_frame/v1/summary.json`：紧凑对比与源结果哈希；
- `outputs/results/engineering/tracking/yolo_per_frame/v1/README.md`：v1改进与评估说明；
- `outputs/videos/yolo_per_frame/v1/`：沿用基线四个参考序列的防误检 H.264 成品视频。

## 展示选择

TrackTrack 的逐序列结果按 Success AUC降序、mean IoU降序、bad rate升序、序列名升序排列后，选择结果为：第1名 `video09`、第7名 `video07`、第14名 `video15`、第20名 `video16`，分别标记为 `best`、`middle_high`、`middle_low`、`worst`。

原始逐帧 YOLO baseline 按同样规则排序后，第1、7、14、20名也分别为 `video09`、`video07`、`video15`、`video16`。逐帧 YOLO 的 v1 和后续版本固定输出这四段，不根据各版本自己的排名重新选择。
