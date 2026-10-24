# Research Experiment Platform (REXP)

REXP 是单节点、离线优先的实验 worker，负责项目、队列、调度、运行、检查点、评测、分析和结果存储。实验数据集中放在用户明确指定的 `PLATFORM_ROOT`。实验脚本由控制端准备，通过 SSH MCP 上传。

## 本分支：Handfree SSH MCP 控制端

Handfree SSH MCP 选择目标主机，REXP 插件通过同一条 SSH 连接调用该主机的 `lab`，通过 SFTP 上传项目和取回结果。插件中的 `platformRoot` 是固定的数据根目录，`labPath` 是该主机的 `lab` 程序位置；没有独立的 REXP 客户端包或 `lab client` 命令。多台 SSH 主机沿用 Handfree 的 `connectionName`，各主机的路径保存在私人插件 registry 的 `connections.<SSH别名>` 中。

详见 [SSH MCP 接入说明](docs/ssh-mcp-integration.md) 和 [Agent 接入指南](docs/agent-mcp.md)。

## 被控端安装

```bash
pip install rexp-server
lab init --root /绝对路径/平台根目录 --yes
lab node env add py312 --conda-env py312
lab doctor
lab node env list
```

`pip install` 会在所选 Python 环境注册 `lab` 指令。平台运行环境无需 PyTorch；实验使用的 Python、PyTorch 和 CUDA 由 `lab node env` 登记与检测。GPU 实验在配置里写 `environment: py312` 等已登记的环境名。

## 运行实验

```bash
lab project create demo --version v1
lab submit demo v1 --config /绝对路径/平台根目录/research/demo/v1/configs/smoke.yaml
lab start                           # 前台运行调度器
lab status
lab queue
lab runs
lab run show run_001
lab run logs run_001
lab run eval run_001
lab run analyze run_001
```

控制端通过通用 `plugin-list` / `plugin-activate` / `plugin-skill` 发现插件并获取当前版本说明，
然后用 `plugin-run` 执行 lab 命令（args 不含 lab）。上传项目和取回结果使用 SSH MCP 原有
SFTP 工具；传输前先查询平台事实，确认固定根目录。

## 服务端接口

- `lab`：被控端本地命令，Handfree 插件通过 SSH 调用。
- `lab mcp`：服务端本机的原生 MCP stdio 接口。

完整命令见 [使用说明书](docs/使用说明书.md)，配置与数据结构见 [架构](docs/architecture.md) 和 [Schema](docs/schemas.md)。

## 昇腾 NPU（初步适配，待真卡验证）

支持读取 Linux `npu-smi` 整卡拓扑、检查实验环境的 `torch_npu` 能力，并按运行时逻辑卡号分卡。
实验配置增加 `resources.accelerator_backend: npu`；原 `gpu_count` / `min_vram_gb`
字段在 NPU 节点代表 NPU 数量 / 每卡显存，保留名称以兼容已有配置。
平台不自动安装驱动、CANN 或转换 CUDA 实验代码。实验自身需兼容昇腾 PyTorch。

用 `lab project create ascend_check --version v1 --template ascend_smoke` 创建不下载模型的
真卡数值测试；详见生成项目的 README。当前本地测试验证探测解析与调度，不能代替真卡计算验证。

## 可选 Ray Tune 搜索

支持用一个平台 run 管理一轮参数搜索，父任务预留资源，内部 trial 分别运行。
`lab project create search_demo --template ray_tune` 获取 CPU 示例，实验环境需安装 `rexp-server[tune]`。
通过普通 `lab submit` 提交，`lab tune list` / `lab tune show run_XXX` 查看结果。
支持 Random/Grid、Optuna TPE、FIFO/ASHA 与多目标 Pareto；GPU 搜索当前仅 CUDA。
完整预算、显卡分配、暂停恢复与存储约定见 [使用说明书](docs/使用说明书.md) 的 Ray Tune 章节。
