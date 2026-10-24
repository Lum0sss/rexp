# {{project}} / {{version}} — Ray Tune 搜索

在选定的 Conda **实验环境**中安装 `rexp-server[tune]`（平台自身环境不需要 Ray）。
登记该环境并在配置中填写 `experiment.environment`，然后：

```sh
lab submit {{project}} {{version}} --config configs/smoke.yaml
lab start
lab tune list
lab tune show run_001
```

提交时从项目目录执行，或为 config 使用绝对路径。
这是 CPU 冒烟示例。双卡各跑一个 trial 时，将父任务 `resources.gpu_count` 设为 2，
`tune.gpus_per_trial` 设为 1、`max_concurrent_trials` 设为 2，并按两个 trial 的总需求分配 CPU/RAM。
每个 trial 只使用 Ray 提供的可见显卡，不应覆盖 `CUDA_VISIBLE_DEVICES` 或写死物理卡号。
GPU 搜索目前仅支持 CUDA；NPU 仍可运行普通平台实验。

`experiment.total_samples` 是每个 trial 的样本计划；父任务进度是已结束 trial 数 / 计划 trial 上限。
参数必须预先声明；支持 random / Optuna TPE，FIFO / ASHA（单目标）。
多目标 Optuna 可以同时声明多个 `metrics`（min/max），面板显示 Pareto 前沿。
ASHA 需要多次 `tune.report`，以 training_iteration 为预算；只在完整实验最后汇报的任务用 FIFO。

收集文件写入 `config['_rexp']['artifact_dir']`；模型恢复状态通过 `tune.report(..., checkpoint=...)` 上报。
搜索状态、Ray trial checkpoint 与运行时位于 run/checkpoints，摘要位于 run/metadata/tune.json。
`lab stop` 合作暂停；`lab start` 按现有恢复策略续跑。已完成 trial 不重跑，未完成 trial 没有计算 checkpoint 时会重头运行。
`lab run clean` 删除 artifacts 和 checkpoints，保留搜索摘要，但清理后无法恢复。
