# AI Agent 接入指南（实验室多节点版）

在实验室多用户、多算力节点架构下，推荐将 **平台调度管理** 与 **服务器代码开发/排错** 解耦为两个互补通道：

1. **Streamable HTTP `/mcp`（v0.3 统一微内核，推荐）** 或 **`rexp hub mcp`（stdio）**：只配置一次，自动覆盖全实验室所有已注册算力节点与 Slurm 集群（增购新机接入 Hub 后无需修改任何客户端配置）。
2. **SSH / VS Code Remote / 通用 SSH-MCP**：仅用于登录目标服务器编写实验代码、调试 Python 环境与交互式排障。

---

## 0. 统一微内核 Streamable HTTP `/mcp` 与个人 API Key（MCP / REST API 认证）

v0.3 统一 Hub 直接在 `/mcp` 提供 Streamable HTTP MCP 服务端，并在 `/api/ai/config` 返回可直接复制的客户端接入片段（`authRequired: true` 时自动包含 `Authorization: Bearer <YOUR_REXP_API_KEY>` 引导）：

- 当 Hub 启用外部认证（如 `forward-auth`）时，请先登录 Web UI，在「插件与节点 → AI / MCP 接入」生成个人 API Key（`rexp_...`，仅展示一次，可选 `1..365` 天有效期；免登录 `strategy="none"` 模式下无需也不可签发 Key）。
- **Claude Code**：
  ```bash
  claude mcp add --transport http --header "Authorization: Bearer <YOUR_REXP_API_KEY>" rexp https://<HUB_HOST>/mcp
  ```
- **Codex CLI**：
  ```bash
  export REXP_API_KEY='<YOUR_REXP_API_KEY>'
  codex mcp add rexp --url https://<HUB_HOST>/mcp --bearer-token-env-var REXP_API_KEY
  ```
- **Antigravity / 通用 MCP JSON**：
  ```json
  {
    "mcpServers": {
      "rexp": {
        "url": "https://<HUB_HOST>/mcp",
        "headers": {
          "Authorization": "Bearer <YOUR_REXP_API_KEY>"
        }
      }
    }
  }
  ```
- 同步安装动态集群 `SKILL.md`：
  ```bash
  mkdir -p ~/.claude/skills/rexp-cluster && curl -fsSL -H "Authorization: Bearer <YOUR_REXP_API_KEY>" https://<HUB_HOST>/api/ai/skill -o ~/.claude/skills/rexp-cluster/SKILL.md
  ```
  （若 Hub 未开启认证，省略 `-H "Authorization: ..."` / `--header` / `headers` 即可。）

---

## 1. 配置单一入口 `rexp hub mcp`（stdio 兼容模式）

先在个人电脑（Mac / Windows / Linux）登录一次实验室 Central Hub（登录信息保存在本机 `~/.rexp/hub-client.json`；后续若更换 Hub 服务器地址，重新执行 `login` 即可，无需改动 MCP 配置）：

```bash
rexp hub login --url http://<HUB_IP>:8800 --username <你的账号>
rexp hub me
```

然后将 `rexp hub mcp` 注册到你的 AI Agent（stdio 模式）：

```bash
# Codex CLI
codex mcp add rexp-hub -- rexp hub mcp
```

或在 Claude Desktop / Cursor / Antigravity 的 MCP JSON 配置中加入：

```json
{
  "mcpServers": {
    "rexp-hub": {
      "command": "rexp",
      "args": ["hub", "mcp"]
    }
  }
}
```

### Hub MCP 核心工具速览

- **全局观测与智能选机**：`cluster_overview`、`cluster_runs`、`preview_placement`、`node_resources`、`node_assets`、`node_queue`
- **实验生命周期与结果直读**：`submit_experiment`（支持指定 `node_id` 或 `"auto"` 智能选机）、`manage_run`、`run_detail`、`run_logs`、`run_results`、`run_read_file`、`run_evaluate`、`run_analyze`
- **Ray Tune 超参数搜索**：`tune_searches`、`tune_summary`、`tune_trials`、`tune_trial_detail`、`tune_policy`
- **管理员专属（需管理员会话）**：`admin_set_priority`、`admin_priority_plan`、`admin_expedite`、`admin_scheduler`、`admin_join_token`

---

## 2. 算力节点本机降级通道（Hub 维护或离线时）

若 Central Hub 临时维护，算力节点上的实验与调度器均完全独立运行，Agent 或成员可直接通过 SSH 在目标节点调用无特权命令：

```bash
rexp connect --socket /run/rexp-lab-node/control.sock
rexp info
rexp resources
rexp queue
rexp submit --project-dir ~/work/demo --config ~/work/demo/configs/smoke.yaml
rexp runs
rexp results run_001
rexp tune list
```
