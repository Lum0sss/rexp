# {{project}} / {{version}} — 昇腾 Ray Tune

在已配置 TorchNPU/CANN 的实验环境安装 `rexprun[tune]`，用 `rexp node env add` 登记，并将配置的 `environment: ascend` 改成实际环境名。平台不替换驱动、TorchNPU 或 CANN。

此示例执行真实 NPU 标量运算和梯度校验，搜索 x=2。`resources.gpu_count: 2` 是搜索池的两个**逻辑设备**；A3 一张物理卡可能正好暴露这两个设备。`tune.gpus_per_trial: 1` 表示每个尝试使用一个逻辑 NPU，内部使用 `npu:0`。单逻辑设备实例将池、并发都改成 1。

```sh
rexp submit {{project}} {{version}} --config <PLATFORM_ROOT>/research/{{project}}/{{version}}/configs/smoke.yaml
rexp start
rexp tune show run_001
```

不要覆盖 `ASCEND_RT_VISIBLE_DEVICES` / `ASCEND_VISIBLE_DEVICES`，不使用 `ray.get_gpu_ids()` 分配硬件。Ray 只管理搜索算法和 CPU 执行槽位，平台在用户代码导入前发放 NPU 租约。

`yield_to_normal` 开启时普通实验优先；切换 `rexp tune policy` 影响等待中的尝试，不强杀在算的尝试。暂停、恢复、清理与 CPU/CUDA 搜索相同。示例每 3 个小步骤保存一次 checkpoint；实际训练需根据代价选择间隔并保存模型、优化器和随机数状态，只有搜索状态不代表模型可续跑。
