# {{project}} / {{version}} — Ray Tune 搜索

在选定的 Conda **实验环境**中安装 `rexprun[tune]`（平台自身环境不需要 Ray）。
登记该环境并在配置中填写 `experiment.environment`，然后：

```sh
rexp submit {{project}} {{version}} --config <PLATFORM_ROOT>/research/{{project}}/{{version}}/configs/smoke.yaml
rexp start
rexp tune list
rexp tune show run_001
```

提交时从项目目录执行，或为 config 使用绝对路径。
这是 CPU 冒烟示例。双卡各跑一个 trial 时，将父任务 `resources.gpu_count` 设为 2，
`tune.gpus_per_trial` 设为 1、`max_concurrent_trials` 设为 2，并按两个 trial 的总需求分配 CPU/RAM。
每个 trial 只使用平台分配的可见设备，不应覆盖 `CUDA_VISIBLE_DEVICES` 或写死物理卡号。
支持 CUDA 或昇腾 NPU。NPU 真卡示例使用 `--template ray_tune_npu`；声明 `resources.accelerator_backend: npu`，设备变量为 `ASCEND_RT_VISIBLE_DEVICES`，trainable 使用可见的 `npu:0`，不要覆盖容器的 `ASCEND_VISIBLE_DEVICES`。

`experiment.total_samples` 是每个 trial 的样本计划；父任务进度是已结束 trial 数 / 计划 trial 上限。
参数必须预先声明；支持 random / Optuna TPE，FIFO / ASHA（单目标）。
多目标 Optuna 可以同时声明多个 `metrics`（min/max），面板显示 Pareto 前沿。
ASHA 需要多次 `tune.report`，以 training_iteration 为预算；只在完整实验最后汇报的任务用 FIFO。

收集文件写入 `config['_rexp']['artifact_dir']`；模型恢复状态通过 `tune.report(..., checkpoint=...)` 上报。
搜索状态、Ray trial checkpoint 与运行时位于 run/checkpoints，摘要位于 run/metadata/tune.json。
`rexp stop` 合作暂停；`rexp start` 按现有恢复策略续跑。已完成 trial 不重跑，未完成 trial 没有计算 checkpoint 时会重头运行。
`rexp run clean` 删除 artifacts 和 checkpoints，保留搜索摘要，但清理后无法恢复。

### 尝试时间与样本进度

`rexp tune show --json` 的 trial 返回 `submitted_at`（平台首次记录该尝试的 UTC 时间）、
`execution_started_at`（拿到平台资源后实际开跑）、`finished_at`（结束），三者含义不同。
旧快照的 `started_at` 原本记录首次观察时间，查询时用作 `submitted_at` 的兼容回退，不当作实际开跑。
Web 按提交时间升序/降序排列；正在运行/暂停中的尝试独立展示，其他尝试分页，不重复列出。

trainable 每隔合适批次调用 `tune.report`，携带 `samples_completed`（累计处理样本数）；
旧模板的 `samples` 兼容同一含义。可同时报告 `total_samples` 覆盖本次尝试总数，
否则查询从实验配置快照的 `experiment.total_samples` 读取每次尝试计划。
这些计数作为 `progress` / `total_samples` / `progress_unit=samples` 返回；
未上报计数时为 null，Web 显示 —；不能用 `training_iteration` 或上报次数替代样本进度。
结束或 ASHA 提前停止不强制补到 100%。普通更新仍复用现有快照，不额外扫描大日志。
