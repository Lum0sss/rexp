# Agent 接入指南（MCP）

REXP 提供**两个 MCP Server**，工具名一致（platform_info、skills、models、datasets、
submit、upload_project、metrics 等），Agent 用哪个取决于运行位置：

| MCP | 命令 | 运行位置 | 访问方式 |
|---|---|---|---|
| **服务端原生 MCP** | `lab mcp` | 服务端机器 | **本地直连平台**（不走 HTTP），用于本机操作平台 |
| **客户端 MCP** | `rexp-client mcp` | 远端（MacBook/Agent 机器） | **HTTP 远程调用**服务端 |
| （服务端机器走 HTTP 的等价项） | `lab client mcp` | 服务端机器 | 与 `rexp-client mcp` 等价，仅在需要 HTTP 回路时用 |

服务端机器上建议用 `lab mcp`（本地直连，不绕 HTTP）；远端用 `rexp-client mcp`。
两条路径都能覆盖：拉取平台事实/Skill → 设计实验 → 上传项目 → 提交 → 监控 → 评测/分析 → 拿结果。

## 0. 前置

在运行 Agent 的机器上先安装并配置好客户端：

```bash
pip install rexp-client
rexp-client config set --url http://<服务端地址>:<端口>
rexp-client ping          # 必须 OK
```

然后按下面的方式注册 MCP server，并**重启 Agent** 让它加载。

## 1. 通用接入方式（stdio，最普遍）

MCP 本地进程型 server 的标准写法是：一个名字 + `command` + `args`（+ 可选 `env`）。
REXP 对应的是：

```text
name    = rexp
command = rexp-client
args    = ["mcp"]
```

如果你的客户端配置文件不在默认位置（`~/.rexp/client.yaml`），再加一个环境变量：

```text
env = { "REXP_CLIENT_CONFIG" = "/绝对路径/client.yaml" }
```

不同 Agent 只是把上面这组字段放进自己的配置文件，格式稍有差别，见下。

## 2. Codex（CLI / IDE 扩展）

配置文件：`~/.codex/config.toml`

```toml
[mcp_servers.rexp]
command = "rexp-client"      # 服务端机器写 lab（原生 MCP）
args = ["mcp"]               # 服务端机器写 ["mcp"] 即 lab mcp
```

（Windows 下建议写绝对路径，例如 `command = "D:\Python\Scripts\lab.exe"`、
`args = ["mcp"]`；本指南已在 Windows Codex 配置中实测该格式可用。）

也可以用命令添加（效果同上）：

```bash
codex mcp add rexp -- rexp-client mcp
codex mcp list          # 确认已注册
```

## 3. Claude Desktop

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

## 4. 其他 stdio 客户端（Cursor / VS Code / 通用 MCP 客户端）

都是同一套字段，照抄即可，例如 Cursor 的 MCP 配置：

```json
{
  "rexp": {
    "type": "stdio",
    "command": "rexp-client",
    "args": ["mcp"]
  }
}
```

## 5. 验证

- 重启 Agent 后，工具列表里应出现 `rexp_*` 前缀的工具（platform_info、skills、models、
  get_model、add_model、update_model、remove_model、datasets、get_dataset、add_dataset、
  update_dataset、remove_dataset、submit、upload_project、list_runs、metrics 等）；
- 让 Agent 调用 `platform_info` 或 `ping`，能返回服务端数据即接入成功；
- 接入后 Agent 的典型闭环：`skills`（读平台规范）→ `models`/`datasets`（看可用资产，
  缺则 `add_model`/`add_dataset` 后台下载，`get_model`/`get_dataset` 查进度）→
  `create_project`/`upload_project` → `submit` → `queue`/`get_run` →
  `eval`/`analyze` → `metrics`/`analysis`。

## 6. 说明

- 也可以直接用 Python 模块方式启动：`python -m rexp_client.mcp`（等价于 `rexp-client mcp`）；
- 依赖的 `mcp` SDK 钉在 1.x（`mcp>=1.0,<2`）：本 MCP server 使用 v1 `FastMCP` API；
- `rexp-client mcp` 连接的是 `~/.rexp/client.yaml` 里配置的服务端地址；换服务端就改
  `rexp-client config set --url ...`，Agent 无需改配置。
