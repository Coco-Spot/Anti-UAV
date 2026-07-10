# Anti-UAV 轻量检测与追踪研究

当前研究分支使用模块化单体架构，对 YOLO11n、YOLO26n、YOLO26s 和五种跟踪器执行可复现的 10-epoch 快速评估。检测训练只读取两个原始下载数据集：DUT Anti-UAV 与 Drone Dataset (UAV)；`data/tracking_yolo26`、`data/combined_yolo26` 和其他本地派生样本明确排除。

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

完整操作步骤见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)，参数含义和修改方法见 [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md)。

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

## CUDA 环境

使用现成 conda 环境 `uav-sot`：

```bash
/home/jiabao/anaconda3/envs/uav-sot/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

已验证该环境为 `torch 2.12.1+cu130`，CUDA 可用，GPU 为 RTX 4060 Laptop GPU。

## 历史兼容

`scripts/` 和 `models/drone_v3.1.pt` 仅为旧流程兼容与结果追溯保留。旧权重使用过本轮排除的本地派生数据，不能进入 v2 三模型排名，也不能作为最终推荐权重。新的实验只使用 `anti-uav` CLI 与 `config/experiments/lightweight_*.yaml`。
