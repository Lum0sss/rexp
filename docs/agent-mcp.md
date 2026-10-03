# Agent 接入指南（MCP）

本分支的远程控制入口是 Handfree SSH MCP。它管理 SSH 连接；REXP 插件沿用当前
SSH 主机的 `connectionName`，通过 SSH 执行该主机的 `lab`，通过 SFTP 上传项目、
取回结果。被控端保留 `lab mcp` 作为本机原生 MCP 入口。

## Handfree 控制端

先在 Handfree 的 `servers` 中配置 SSH 主机，再启用 `plugins/rexp.mjs`：

```yaml
servers:
  gpu-a:
    host: 192.0.2.10
    username: researcher
    allowedRemoteDirectories: [/srv/rexp]
    allowedLocalDirectories: [/local/projects, /local/results]
plugins:
  - module: ./plugins/rexp.mjs
    config:
      platformRoot: /srv/rexp
      labPath: /opt/conda/bin/lab
```

`platformRoot` 和 `labPath` 是必填绝对路径。多台主机路径不同，可配置
`pathsByConnection.<SSH别名>.platformRoot` 与 `labPath`；此映射只覆盖路径，
主机仍由 Handfree 选择。上传前插件会核对 `lab platform info --json` 的根目录。

一台主机时可直接调用 `rexp.inspect`；多台主机时，在每次 `rexp.*` 调用中
传 `connectionName`。实验流程是 `inspect` → `upload` → `submit` →
`queue/runs/logs` → `eval/analyze` → `collect`。被控端启动 `lab start`
即可调度实验。

## 被控端本机 MCP

在安装 `rexp-server` 的主机上，MCP 客户端可用 stdio 启动 `lab mcp`：

```toml
[mcp_servers.rexp]
command = "lab"
args = ["mcp"]
```

此入口直接访问本机平台。跨主机使用时，按上面的 Handfree SSH MCP 配置。
跨主机控制由 Handfree SSH MCP 提供；被控端只需启动 `lab start` 来运行调度器。
