# Research Experiment Platform (REXP)

服务于个人科研的、可恢复、可复现、可扩展的实验平台（offline-first，第一版单节点）。
不是 DLM 专用平台：核心抽象是 Research Project → Experiment → Run → Artifact → Evaluation → Analysis。

## 本分支：SSH MCP 接入

本分支使用 Handfree SSH MCP 作为控制端，经 SSH 调用被控端的 `lab`，经 SFTP
上传项目和取回结果；REXP 在被控端负责排队、运行、评测与分析。
接入步骤与边界见 [Handfree SSH MCP 接入](docs/ssh-mcp-integration.md)。
下面的 HTTP 客户端说明保留供原有流程使用；该流程的主线仍在 `master` 分支。

## 安装

```bash
# 完整平台（服务端 + 本地 CLI + 客户端 + MCP）：自动带上 rexp-client
pip install rexp-server

# 仅远程客户端 + MCP（MacBook / Agent，轻量）：
pip install rexp-client
```

所有路径与配置均由用户指定（根目录/服务端端口/客户端地址/实验环境），无写死信息；
详见 [发布与安装](docs/publishing.md)。

## 快速开始

> 通过 pip 安装后，命令是 `lab`；从源码开发运行时才用 `python lab.py`。

```bash
# 0. 安装：pip 会自动装好依赖；源码开发时才对运行解释器执行：
python -m pip install pyyaml pydantic typer rich

# 1. 初始化平台根目录（根目录可随时更换，模型/数据都放这里；--port 顺手指定服务端端口；
#    --repo 指向代码仓库以提供 skills/项目模板，pip 安装且不指定时用包内置版本）
lab init --root D:\ResearchPlatform --port 9000 --repo F:\path\to\rexp

# 2. 配置实验环境（例如把默认实验环境指向 llm-platform）
lab node env add default --conda-env llm-platform
lab node env list
lab node env install-deps default --research   # 给该环境补齐平台/科研依赖

# 3. 创建研究项目（模板自带一个可跑的 toy experiment）
lab project create kv_temporal_locality --version v1 --domain dlm

# 4. 提交实验
lab submit kv_temporal_locality v1 --config D:\ResearchPlatform\research\kv_temporal_locality\v1\configs\smoke.yaml

# 5. 配置并启动服务端（调度器 + HTTP API，前台运行）
lab server set-host 0.0.0.0        # 远程访问必须绑 0.0.0.0
lab server set-port 9000           # 修改端口（可选，默认 8765；写入 ~/.rexp/config.yaml）
lab server config                  # 查看当前 host/port
lab server                         # 启动；Ctrl+C 停止

# 6. 客户端连接（另一台机器 / MacBook / Agent）：
pip install rexp-client
rexp-client config set --url http://<服务器IP或映射地址>:9000
rexp-client ping                    # 验证连通
rexp-client info                    # 拉取平台事实

# 本机查看状态（服务端运行时，另开终端）：
lab status
lab queue
lab runs
lab run show <run_id>
lab run resume <run_id>
lab run retry <run_id>
lab run eval <run_id>
lab run analyze <run_id>
lab stop
```

> 说明：`lab server` 是网络服务（供远程/客户端连接）；`lab start` 只是本机调度器，不带 HTTP API。

## UU 远程（TCP 端口映射）

HTTP API 基于 TCP，UU 只支持 TCP 端口映射也能直接使用：

```bash
# 1. 服务端（宿舍机）：
lab server set-host 0.0.0.0
lab server set-port 9000
lab server

# 2. UU 客户端：添加 TCP 端口映射，映射本地 9000 端口

# 3. 远端（MacBook）：
pip install rexp-client
rexp-client config set --url http://<UU分配的地址>:<映射端口>
rexp-client ping
```

注意：`localhost`/`127.0.0.1` 只在本机有效；远端必须用服务端可达的地址（局域网 IP 或 UU 映射地址）。

## Agent 接入（MCP）

REXP 提供两个 MCP Server，工具名一致：
- **服务端原生 MCP（`lab mcp`）**：服务端机器上本地直连平台（不走 HTTP）；
- **客户端 MCP（`rexp-client mcp`）**：远端（MacBook/Agent）HTTP 远程调用；
- 服务端机器走 HTTP 的等价项：`lab client mcp`。

前置（远端 Agent 机器）：

```bash
pip install rexp-client
rexp-client config set --url http://<服务端地址>:<端口>
rexp-client ping          # 必须 OK
```

通用 stdio 配置：

```text
name    = rexp
command = rexp-client      # 服务端机器（原生 MCP）写 lab
args    = ["mcp"]          # 远端客户端写 ["mcp"]；服务端走 HTTP 时写 ["client", "mcp"]
```

Codex（`~/.codex/config.toml`）：

```toml
[mcp_servers.rexp]
command = "rexp-client"
args = ["mcp"]
```

（Windows 建议用绝对路径，如 `command = "D:\\Python\\Scripts\\lab.exe"`、`args = ["client", "mcp"]`；
也可 `codex mcp add rexp -- rexp-client mcp`。）

Claude Desktop（`~/Library/Application Support/Claude/claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "rexp": { "command": "rexp-client", "args": ["mcp"] }
  }
}
```

验证：重启 Agent 后工具列表出现 `rexp_*` 工具（platform_info、skills、models、datasets、
get_model、add_model、submit、upload_project、metrics 等），让 Agent 调用 `platform_info`
能返回服务端数据即成功。
Cursor/其他 stdio 客户端：同一套字段照抄（`type: "stdio"` + `command` + `args`）；排障先 `rexp-client ping` 确认连通。

## 关键设计

- **PLATFORM_ROOT**：所有数据（research / runs / models_store / datasets_store / cache / tmp）都由根目录派生，
  优先级：CLI `--root` > 环境变量 `PLATFORM_ROOT` > 配置文件。首次 `lab init` 交互式选择。
- **Node 与实验环境**：每个节点可配置多个 Python/conda 环境；实验通过 `environment:` 字段选择，
  缺省使用 `default` 环境（未配置时用平台自身 Python）。provenance 会记录实际使用的解释器。
- **状态机**：平台 OFF / IDLE / RUNNING / STOPPING / SCHEDULE_BLOCKED / ERROR；
  实验 PENDING / WAITING_FOR_NODE / WAITING_FOR_RESOURCE / WAITING_FOR_SCHEDULE / RUNNING /
  PAUSING / PAUSED / RECOVERABLE / COMPLETED / FAILED / CANCELLED。
- **调度**：尊重 `target_node`，默认不迁移；检查资源（GPU/显存/CPU/内存）与环境 CUDA 能力；
  支持 `latest_run_time`（如 23:00）与到点自动优雅暂停。
- **可恢复**：checkpoint 原子写入 + 校验和 + manifest；断电后重启自动标记 RECOVERABLE，可续跑。
- **不污染**：所有运行产物进入 `runs/<project>/<version>/<run_id>/`，禁止写入 research/ 或仓库根目录。

服务端一键部署：`lab server`（调度器 + HTTP API，`/api/v1/*`）；客户端见 `rexp.client`。

文档：[使用说明书](docs/使用说明书.md) · [架构设计](docs/architecture.md) · [Schema 说明](docs/schemas.md) · [开发计划](docs/roadmap.md)

Agent 用：[平台操作 Skill](skills/platform-operations/SKILL.md) · [实验编写 Skill](skills/experiment-authoring/SKILL.md)；MCP 接入见上文“Agent 接入（MCP）”一节
