# Research Experiment Platform (REXP)

REXP 是单节点、离线优先的实验 worker，负责项目、队列、调度、运行、检查点、评测、分析和结果存储。实验数据集中放在用户明确指定的 `PLATFORM_ROOT`。实验脚本由控制端准备，通过 SSH MCP 上传。

## 本分支：Handfree SSH MCP 控制端

Handfree SSH MCP 选择目标主机，REXP 插件通过同一条 SSH 连接调用该主机的 `lab`，通过 SFTP 上传项目和取回结果。插件中的 `platformRoot` 是固定的数据根目录，`labPath` 是该主机的 `lab` 程序位置；没有独立的 REXP 客户端包或 `lab client` 命令。多台 SSH 主机沿用 Handfree 的 `connectionName`，路径不同的主机可配置 `pathsByConnection` 覆盖值。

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

控制端通常由 `rexp.upload` 上传项目、`rexp.submit` 提交，再通过 `rexp.queue`、`rexp.runs`、`rexp.logs`、`rexp.collect` 管理与取回结果。项目和所有运行产物位于指定的根目录下；插件上传前会验证远端报告的根目录与配置一致。

## 服务端接口

- `lab`：被控端本地命令，Handfree 插件通过 SSH 调用。
- `lab mcp`：服务端本机的原生 MCP stdio 接口。
- `lab server`：服务端 HTTP API 与调度器，需要 HTTP 接口时才启动；SSH MCP 流程只需 `lab start`。

完整命令见 [使用说明书](docs/使用说明书.md)，配置与数据结构见 [架构](docs/architecture.md) 和 [Schema](docs/schemas.md)。
