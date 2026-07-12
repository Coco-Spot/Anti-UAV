# Anti-UAV 轻量检测与追踪研究

当前研究分支使用模块化单体架构，对 YOLO11n、YOLO26n、YOLO26s 和五种跟踪器执行可复现的 10-epoch 快速评估。`data/` 只保存原始下载数据；检测训练只读取数据配置中启用的数据集及其来源方提供的 train/val，不读取本地派生样本。当前仅启用 DUT Anti-UAV detection，external UAV 暂停使用。

当前状态：代码、配置和数据清单已就绪；按要求暂停正式训练，因此仓库暂不提供三模型性能结论、最佳新权重或会议报告。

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

完整操作步骤见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)，参数含义和修改方法见 [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)。架构边界、正式评估协议和交付标准分别见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)、[`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) 和 [`docs/DELIVERY_CHECKLIST.md`](docs/DELIVERY_CHECKLIST.md)。

模糊、低对比度及无人机与建筑背景颜色接近时的失效原因、推理门控、困难样本微调和验证顺序见 [`docs/DIFFICULT_SCENES.md`](docs/DIFFICULT_SCENES.md)。该说明将 CSRT 定位为待独立评测的短时补位候选，不以传统相关滤波替代当前 detector-first 基线。

## 数据边界

- 检测训练：所有启用数据集的原始 train；当前仅 DUT detection train。
- 检测验证：所有启用数据集的原始 val；当前仅 DUT detection val。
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

## CUDA 环境

使用现成 conda 环境 `uav-sot`：

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

已验证该环境为 `torch 2.12.1+cu130`，CUDA 可用，GPU 为 RTX 4060 Laptop GPU。

## 历史归档

旧流程的关键源码、最终权重和真实指标摘要统一保存在 [`legacy/`](legacy/README.md)。旧权重使用过本轮排除的本地派生数据，不能进入当前三模型排名，也不能作为最终推荐权重。新的实验只使用 `anti-uav` CLI 与 `config/experiments/detection.yaml`、`config/experiments/tracking.yaml`。
