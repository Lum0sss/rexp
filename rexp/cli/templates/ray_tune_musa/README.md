# {{project}} / {{version}} — 摩尔线程 MUSA Ray Tune

在已兼容的 torch_musa 实验环境安装 rexprun[tune]，并登记为 musa。平台不替换 PyTorch、驱动或 MUSA SDK。
此示例以 GPU 标量运算和梯度校验搜索 x=2；每个尝试内部使用 musa:0。

默认 resources.gpu_count: 1 表示搜索池最多用一张卡，gpus_per_trial: 1 表示每个尝试申请一张卡。
max_concurrent_trials: 2 允许 Ray 准备两个尝试，但平台只授予一个 GPU 租约，其余等待；多卡节点可按授权范围增大池。

```sh
rexp submit {{project}} {{version}} --config <PLATFORM_ROOT>/research/{{project}}/{{version}}/configs/smoke.yaml
rexp start
rexp tune show run_001
```

不要覆盖 MUSA_VISIBLE_DEVICES / MTHREADS_VISIBLE_DEVICES，也不要用 ray.get_gpu_ids() 分配硬件。
Ray 只管理搜索和 CPU 槽位；平台在导入用户代码前按驱动 UUID 对应的当前编号设置数字可见范围。
开启 yield_to_normal 后，等待中的尝试优先级较低；正在计算的尝试不会被强杀。
暂停/恢复/清理沿用普通搜索接口。示例每 3 步存断点；真实训练应保存模型、优化器和随机数状态。
