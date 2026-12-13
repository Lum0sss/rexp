# AI Agent 接入指南（实验室多节点版）

在实验室多用户、多算力节点架构下，推荐将 **平台调度管理** 与 **服务器代码开发/排错** 解耦为两个互补通道：

1. **`rexp hub mcp`（单一入口 REXP 控制面 MCP）**：只配置一次，自动覆盖全实验室所有已注册算力节点（增购新机接入 Hub 后无需修改任何客户端配置）。
2. **SSH / VS Code Remote / 通用 SSH-MCP**：仅用于登录目标服务器编写实验代码、调试 Python 环境与交互式排障。

---

## 1. 配置单一入口 `rexp hub mcp`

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
rexp lab connect --socket /run/rexp-lab-node/control.sock
rexp lab info
rexp lab resources
rexp lab queue
rexp lab submit --project-dir ~/work/demo --config ~/work/demo/configs/smoke.yaml
rexp lab runs
rexp lab results run_001
rexp lab tune
```
