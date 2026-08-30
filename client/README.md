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

```bash
rexp-client mcp
```

把这条命令注册为 Agent 的 stdio MCP server 即可全链路自动化：
拉取 facts/skills → 设计 → 上传 → 提交 → 监控 → 评测/分析 → 取结果。
服务端机器上另有**服务端原生 MCP**（`lab mcp`，本地直连平台，不走 HTTP），
以及走 HTTP 的等价项 `lab client mcp`。
各 Agent（Codex / Claude Desktop / Cursor 等）的配置示例见
[Agent 接入指南](../docs/agent-mcp.md)。
