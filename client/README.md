# rexp-client（独立客户端）

给**不跑实验的机器**（如 MacBook）用的轻量客户端：通过 HTTP 远程控制 REXP 服务端，
也可以作为 MCP Server 供 Agent 自动化使用。依赖只有 `mcp` 和 `pyyaml`，不含服务端代码。

## 安装

正式发布后，从 PyPI 安装（MacBook 等直接可用）：

```bash
pip install rexp-client
```

本地开发 / 从源码安装（在 REXP 仓库目录下）：

```bash
pip install ./client
```

预发布测试（TestPyPI）：

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ rexp-client
```

## 配置

```bash
rexp-client config set --url http://<服务器>:<端口>
rexp-client config show
```

## 常用命令

```bash
rexp-client ping                          # 连通测试
rexp-client info                          # 平台事实（硬件/环境/调度）
rexp-client skills                        # 拉取服务端 Skill（Agent 设计实验用）
rexp-client projects                      # 项目列表
rexp-client model list | dataset list       # 模型/数据集列表（add/update/remove 同理）
rexp-client model show <name>                 # 含下载状态/进度（downloading/ready/failed）
rexp-client project-create demo --version v1
rexp-client upload demo v1 ./demo         # 上传本地项目目录
rexp-client submit demo v1 --config <服务端上的config路径>
rexp-client queue                         # 排队中的实验
rexp-client runs                          # 全部实验
rexp-client run run_001
rexp-client resume run_001 | cancel | retry
rexp-client eval run_001 | analyze run_001
rexp-client metrics run_001 | analysis run_001
```

## Agent（MCP）

把下面的命令注册为 Agent 的 stdio MCP server，即可全链路自动化：
拉取 facts/skills → 设计 → 上传 → 提交 → 监控 → 评测/分析 → 取结果。

```bash
rexp-client mcp
```

服务端机器上另有**服务端原生 MCP**（`lab mcp`，本地直连平台，不走 HTTP）以及走 HTTP 的
等价项 `lab client mcp`；远端 Agent 用本包的 `rexp-client mcp` 即可。

### 前置（Agent 所在机器）

```bash
pip install rexp-client
rexp-client config set --url http://<服务端地址>:<端口>
rexp-client ping          # 必须 OK
```

配置好后按下面任一方式注册 MCP server，并**重启 Agent** 让它加载。

### 通用 stdio 配置（最普遍）

MCP 本地进程型 server 的标准写法：一个名字 + `command` + `args`（+ 可选 `env`）：

```text
name    = rexp
command = rexp-client
args    = ["mcp"]
```

客户端配置文件不在默认位置（`~/.rexp/client.yaml`）时，加环境变量：

```text
env = { "REXP_CLIENT_CONFIG" = "/绝对路径/client.yaml" }
```

### Codex（CLI / IDE 扩展）

配置文件：`~/.codex/config.toml`

```toml
[mcp_servers.rexp]
command = "rexp-client"
args = ["mcp"]
```

也可以用命令添加（效果同上）：

```bash
codex mcp add rexp -- rexp-client mcp
codex mcp list          # 确认已注册
```

### Claude Desktop

配置文件：`~/Library/Application Support/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "rexp": {
      "command": "rexp-client",
      "args": ["mcp"]
    }
  }
}
```

### 其他 stdio 客户端（Cursor / VS Code / 通用 MCP 客户端）

同一套字段照抄即可，例如 Cursor：

```json
{
  "rexp": {
    "type": "stdio",
    "command": "rexp-client",
    "args": ["mcp"]
  }
}
```

### 验证

- 重启 Agent 后，工具列表里出现 `rexp_*` 前缀工具（platform_info、skills、models、
  get_model、add_model、update_model、remove_model、datasets、get_dataset、add_dataset、
  update_dataset、remove_dataset、submit、upload_project、list_runs、metrics 等）；
- 让 Agent 调用 `platform_info`，能返回服务端数据即接入成功；
- 典型闭环：`skills`（读平台规范）→ `create_project`/`upload_project` → `submit` →
  `queue`/`get_run` → `eval`/`analyze` → `metrics`/`analysis`。

### 说明

- `python -m rexp_client.mcp` 与 `rexp-client mcp` 等价；
- 依赖的 `mcp` SDK 钉在 1.x（`mcp>=1.0,<2`），使用 v1 `FastMCP`；
- `rexp-client mcp` 连接的是 `~/.rexp/client.yaml` 里配置的服务端地址；换服务端只改
  `rexp-client config set --url ...`，Agent 配置不用动。
