# 摩尔线程 MUSA PyTorch 真卡 smoke

申请一张 GPU，检查设备隔离、矩阵乘法和反向传播，并与 CPU 数值核对；不下载模型，不回退到 CPU。
需使用厂商镜像或已按官方兼容表配置好的 PyTorch / torch_musa。平台运行环境无需安装它们。

```sh
rexp node env add musa --python /path/to/musa/python --description "摩尔线程 MUSA 实验环境；具体版本见环境探测"
rexp node env show musa --refresh
rexp project create musa_check --template musa_smoke
rexp submit musa_check v1 --config <PLATFORM_ROOT>/research/musa_check/v1/configs/smoke.yaml
rexp start
```

配置默认申请一张卡，使用已登记的 musa 环境。实验内部使用 musa:0，即本任务可见的第一张卡。
不要改写 MUSA_VISIBLE_DEVICES 或容器的 MTHREADS_VISIBLE_DEVICES。版本、可见范围和数值核验结果
保存在 artifacts/runtime.json 与 artifacts/result.json；进度为 1/1。
