# 昇腾 PyTorch 真卡 smoke

不下载模型或数据。申请一张 NPU，检查可见设备数、矩阵乘法和反向传播，并与 CPU 数值核对。
失败时直接报错，不回退成 CPU 成功。

前置条件：Linux 昇腾整卡节点；驱动与 CANN 已由主机/镜像提供；实验 Conda 环境中的
PyTorch 与 `torch_npu` 按官方兼容表安装。平台自身无需安装它们。

```bash
rexp node env add ascend --conda-env <已有的昇腾实验环境名> --description "昇腾 PyTorch 单卡计算；具体版本见环境探测"
rexp node env show ascend --refresh
rexp project create ascend_check --version v1 --template ascend_smoke
rexp submit ascend_check v1 --config <PLATFORM_ROOT>/research/ascend_check/v1/configs/smoke.yaml
rexp start
```

已运行调度器时无需再次 `rexp start`。用另一终端查询 `rexp runs` 和 `rexp run show <run_id>`。
`artifacts/runtime.json` 记录版本与可见设备，`artifacts/result.json` 记录数值检查结果。
测试结束后可以 `rexp stop` 停止调度器，检查 `rexp status` 确认退出。

双卡分卡验证：在两张空闲整卡上连续提交三次同一配置，确认前两个分到不同
`allocated_gpu_ids`，第三个等待资源后继续。此 smoke 很短，需用调度日志核对分配；
不能只凭三个任务最后都完成就认定并发隔离正确。
