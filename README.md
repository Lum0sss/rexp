# REXP · Research Experiment Platform

**rexprun 是运行在计算节点上的科研实验调度与管理平台。** 它负责实验排队、资源分配、环境登记、运行记录和断点恢复，让实验脚本专注于科研逻辑。

Python 发行包名为 `rexprun`，终端命令和 Python 模块名为 `rexp`。支持 NVIDIA GPU 与昇腾 NPU；CPU 实验也可使用。每个实例管理一台计算节点，可通过终端、Agent 或独立 Web 控制台操作。

## 主要功能

- **实验队列与资源调度**：按资源需求和优先级派发任务，支持不同卡分别运行不同实验，以及指定卡的任务排队。
- **共享服务器用卡范围**：配置允许平台使用的 NVIDIA GPU，按驱动 UUID 保存授权；卡号变化仍匹配原卡，掉卡后不补用别人的卡。
- **实验环境管理**：登记并复用 uv、Conda 或 venv 环境，记录用途与依赖版本；平台环境和实验环境分开。
- **运行记录与存储管理**：集中保存脚本、配置、中文说明、进度、日志、评测与分析结果；按约定清理大型采集数据和 checkpoint。
- **断点恢复**：实验脚本配合保存 checkpoint、响应暂停请求后，可从有效断点续跑。
- **Ray Tune 参数搜索**：一轮搜索对应一个父 run，支持分页查看尝试、按效果排序，并让低优先级尝试为普通实验让位。
- **CLI 与 MCP 接入**：提供本机命令行和原生 MCP stdio 接口，也可通过 SSH 工具调用同一套命令。

## 安装与初始化

需要 Python 3.10 或以上。平台自身不依赖 PyTorch；训练、推理或参数搜索的科研依赖安装在所选实验环境中。

```bash
python -m pip install rexprun
rexp init --root /绝对路径/平台根目录
rexp doctor
rexp node env list
```

初始化集中配置平台数据根目录、环境管理器及命令入口，并准备独立的平台环境与轻量 `default` 实验环境。已有 uv 和 Conda 时优先 uv；都没有时，可选择安装 uv、安装 Conda，或继续使用现有 Python 的 venv。不会自动安装 Torch、CUDA、CANN 或启动实验调度器。

命令入口仅登记到当前用户：POSIX（包括 root）使用 `~/.local/bin/rexp`，Windows 使用用户 PATH。远端 `~/.rexp/config.yaml` 保存根目录及运行环境，换管理设备连接同一 SSH 用户即可发现并复用；不需要重新安装。新 POSIX 根目录默认私有，已有目录权限保留；多人隔离需独立系统账户。

所有项目、实验记录、结果和环境集中在用户指定的数据根目录。轻量 `default` 适合基础分析；运行具体模型前，先核对并复用兼容环境，必要时创建独立环境：

```bash
rexp node env create baseline --python 3.11 --description "基线实验环境，按项目要求安装依赖"
rexp node env show baseline --refresh
```

升级已有平台时，使用平台运行环境的 Python 执行 `-m pip install --upgrade rexprun`，无需重新初始化。升级前安全暂停运行中的任务并停止调度器，升级后再续跑。

## 提交与查看实验

```bash
rexp project create demo --version v1
rexp submit demo v1 --config /绝对路径/平台根目录/research/demo/v1/configs/smoke.yaml
rexp start
```

`rexp start` 未注册系统服务时在前台运行，需要保持持久会话；Linux 开启 `rexp autostart --enable` 后改为后台服务。`submit` 只负责入队。另开终端查询：

```bash
rexp status
rexp queue
rexp runs
rexp run show run_001
rexp run logs run_001
```

实验应提供简洁的中文描述与预计样本数，并通过平台的 Experiment API 上报进度、保存断点。平台不会自动为任意脚本生成可恢复的模型状态。首次编写实验前可读取安装包内的使用说明：

```bash
rexp skills list
rexp skills show experiment-authoring
rexp skills show platform-operations
```

## 共享服务器的 GPU 范围

先与其他使用者约定可用设备，再为当前平台根目录设置卡池。例如允许当前的卡 0、1：

```bash
rexp node devices --allow 0 --allow 1
rexp node devices
```

卡号只在设置时解析一次，实际保存 NVIDIA 驱动 UUID。普通实验和 Ray Tune 尝试都遵守这一范围。修改只影响后续分配，不会强停正在运行的实验。网页的“可用卡设置”使用同一接口。

不设置范围时沿用全部可见设备；`--none` 停止新的算力卡分配，`--all` 显式恢复全部可见设备。此功能约束当前平台的调度，不替代实验室的使用约定，也不阻止其他用户或平台外的程序使用同一张卡。

## Ray Tune 参数搜索

在**实验环境**中安装 `rexprun[tune]`，通过模板创建搜索项目：

```bash
rexp project create search_demo --template ray_tune
# 昇腾真卡示例使用 --template ray_tune_npu
```

搜索与普通实验一样通过 `rexp submit` 入队。控制器不预占算力卡，每个尝试从平台领取资源租约。启用“让位普通实验”后，新的尝试以较低优先级排队，正在执行的尝试正常完成。

支持 Random/Grid、Optuna TPE、FIFO/ASHA、多目标结果排序，以及 CPU、CUDA、昇腾 NPU 尝试。可用 `rexp tune list`、`rexp tune show run_XXX` 查看搜索，用 `rexp tune trials --help` 查看尝试分页参数。训练状态的恢复还需要 trainable 保存原生 Ray checkpoint。

## GPU 与昇腾 NPU 支持范围

NVIDIA 设备通过 `nvidia-smi` 探测；昇腾设备通过 Linux `npu-smi` 探测，实验环境需具备兼容的 TorchNPU/CANN。平台不转换 CUDA 实验代码，不安装或升级驱动。

昇腾普通实验和 Ray Tune 尝试已在 A3 / TorchNPU 2.10.0 上完成真卡测试。物理卡数与可见逻辑设备数可能不同，平台按运行时允许的逻辑设备分配；具体模型仍须验证兼容性。当前昇腾探针没有提供经验证的稳定 UUID，因此暂不支持与 NVIDIA 相同的单卡 UUID 持久绑定。

## Agent、SSH 与 Web

[Handfree SSH MCP](https://github.com/Ironboxplus/handfree-ssh-mcp) 可作为通信通道：选择 SSH 主机后，通过通用插件接口获取该主机安装版本的 skill，再调用 `rexp` 命令。服务器不需要为此额外开放 HTTP 服务。

每台主机保留独立的 `platformRoot`、`rexpPath` 和实验环境，个人 SSH 配置与凭据保存在控制端用户目录中。REXP 可以独立使用，不依赖 Handfree，也不需要额外安装 REXP 客户端包。

Web 控制台是独立组件，负责多节点资源展示、实验与参数搜索可视化、通知及管理操作；`pip install rexprun` 安装的是节点端平台。其他 Agent 也可以通过 CLI 或 `rexp mcp` 接入。

## 从旧测试包迁移

旧 `rexp-server` 与 `rexprun` 提供相同的 `rexp` 模块，不应同时安装在同一环境中。迁移前安全停止实验和调度器，准备好正式 PyPI 的 `rexprun` 安装包，再卸载旧包并安装新版。保留已有平台根目录、实验环境和记录，不重新初始化。


Linux systemd 节点可用 `rexp autostart --enable` 开启调度器开机自启动，
`rexp autostart --disable` 关闭；关闭不影响当前实验。自动服务仅从有效断点恢复被中断的任务，
保留用户主动暂停状态。注册后 `rexp start` / `rexp stop` 可手动启停后台服务。


## 摩尔线程 MUSA 节点

整卡 Linux 节点通过 `mthreads-gmi -q --json` 探测，`accelerator_backend: musa`；设备继续显示为 GPU。平台不导入 torch_musa 进行硬件监测，不安装或替换驱动、SDK、PyTorch。实验环境须有兼容的 torch 与 torch_musa，可复用镜像自带解释器：

```sh
rexp node env add musa --python /path/to/python --description "摩尔线程 MUSA 训练与推理环境；版本见探测信息"
rexp node env show musa --refresh
rexp project create musa_check --template musa_smoke
rexp project create musa_search --template ray_tune_musa
```

实验配置 `resources.accelerator_backend: musa` 与 `gpu_count` 指定后端和卡数。实验内先导入 torch_musa，再用 `torch.musa` / `musa:0`，不得静默回退 CPU。CUDA 生态依赖不会自动转换；按厂商兼容表选择依赖。

平台保存驱动 UUID 作为授权/分配身份，调度时刷新当前编号；MUSA_VISIBLE_DEVICES 只写数字编号，空任务用 -1。当前驱动会忽略无效字符串和 UUID，因此不要自行填写这些值；非法继承掩码按无授权处理。MTHREADS_VISIBLE_DEVICES 属于容器范围，平台不改写。每个 Ray 尝试获得平台租约后才导入用户代码；Ray 不分配 GPU。支持原有让位、暂停/继续、按页查询和清理。缺少环境能力或设备身份时等待并说明原因。当前支持整卡，不自动猜测 MPC 分区或异构混合节点的映射。

## 实验室 HTTP API 规划

新分支 `codex/lab-http-api` 记录 [实验室集中 Web / 节点 API 规划](docs/lab-http-plan.md)。目前尚未实现或启动 HTTP 节点服务，现有 CLI 与 SSH 使用方式保留。

## 实验室集中管理开发分支

`codex/lab-http-api` 增加独立节点 HTTP API 和成员 `rexp lab` 接口，中央 Web 管理账号、归属和优先级，各服务器仍自行调度。多人共享队列需新建 Linux root 管理的节点服务，成员实验降权执行；不直接转换现有私人平台根目录。部署、命令和验证范围见 `docs/lab-http-plan.md`。本分支尚未更新任何实验服务器。
