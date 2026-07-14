# 单目标风险控制实验归档

本目录保存 OC-SORT 叠加保守单目标管理器的历史结果，不参与当前 baseline 排名。

- `benchmarks/v2-risk-fix/`：历史 16 序列风险修正版结果；
- `benchmarks/full20-v1/`：全 20 序列风险控制结果及当时的配置、报告和源码状态；
- `outputs/logs/`：对应运行日志。

当前正式配置将 `runtime.mot_output_mode` 固定为 `baseline`，OC-SORT 与其他 MOT 使用相同候选选择逻辑。
