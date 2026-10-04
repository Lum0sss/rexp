# Handfree SSH MCP 接入

本分支把 REXP 用作被控主机上的实验 worker。Handfree SSH MCP 选择主机；`rexp.*` 插件在同一条 SSH 连接上执行该主机的 `lab`，通过 SFTP 传输项目和结果。REXP 负责排队、运行、评测、分析及运行期间的存储。SSH 流程只需启动 `lab start`，无需 REXP HTTP 服务。

## 配置边界

- Handfree 的 `servers` 是唯一的 SSH 主机列表。只启用一台时，`rexp.*` 可以不传 `connectionName`；启用多台时，与 Handfree 其他工具一样，每次指定 `connectionName`。
- 插件配置的绝对路径 `platformRoot` 是该主机唯一的数据根目录，`labPath` 是已经安装的 `lab` 可执行文件。插件每次执行 `lab` 都显式设置 `PLATFORM_ROOT`，上传前先核对 `lab platform info --json` 报告的根目录；不一致时停止传输。
- 如果另一台 SSH 主机的安装路径不同，可在 `pathsByConnection.<SSH别名>` 下覆盖 `platformRoot` 和 `labPath`。此映射只提供路径，不注册或选择主机。
- SFTP 上传和下载继续受 Handfree 的 `allowedLocalDirectories`、`allowedRemoteDirectories` 限制。远端允许目录应包含该主机配置的 `platformRoot`。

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

## 工作流

1. 在被控主机安装 `rexp-server`，用 `lab init --root /srv/rexp` 初始化，并用 `lab node env add` 登记实验环境。
2. 控制端调用 `rexp.inspect`，核对 `server_alias`、`platform_root`、实验环境和 GPU 能力。
3. `rexp.upload` 上传项目，`rexp.submit` 提交配置；在被控主机运行 `lab start` 启动调度器。
   若项目有 `requirements.txt`，先通过 Handfree 普通 SSH 命令执行
   `lab project deps check <project> <version> --environment <name>`；确认报告后，
   停止调度器并带检查返回的 SHA-256 执行 `lab project deps install ... --yes`。
4. 用 `rexp.queue`、`rexp.runs`、`rexp.logs` 监控；完成后 `rexp.eval`、`rexp.analyze`，再用 `rexp.collect` 取回日志、产物和结果。

`rexp-server` 包只包含被控端代码、`lab` 和本机原生 MCP。Handfree 插件位于 Handfree 项目 `plugins/rexp.mjs`，不打进 Python 包。本分支没有独立的 REXP 客户端包、`lab client` 或 HTTP 服务命令。
