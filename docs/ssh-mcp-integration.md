# Handfree SSH MCP 接入

本分支把 REXP 用作被控服务器上的实验 worker。控制端由 Handfree SSH MCP 的
`plugins/rexp.mjs` 提供 `rexp.*` 工具；它通过 SSH 调用被控端的 `lab`，通过 SFTP
上传项目和取回结果。提交、排队、运行、评测与分析仍由 REXP 负责。这个流程不需要
启动 REXP HTTP 服务，也不需要在控制端安装 `rexp-client`。

## 分工

1. 在被控服务器的选定 Python 环境中安装 `rexp-server`，用 `lab init --root <绝对路径>`
   初始化一次，并用 `lab node env add` 登记实验环境。`lab start` 启动调度器。
2. 在控制端的 Handfree 配置中声明 SSH 服务器别名，并在插件 `targets` 中为每个别名
   配置该服务器的平台根目录和 `lab` 可执行文件绝对路径。别名由使用者自定。
3. 每次调用 `rexp.*` 工具时传 `server`，先用 `rexp.inspect` 核对目标与实验环境，
   再依次 `upload`、`submit`、查看 `queue`/`runs`/`logs`、`eval`/`analyze`、`collect`。
   文件传输受 Handfree 的本地与远端允许目录约束。

Handfree 插件属于 Handfree 项目，不复制进 REXP Python 包。当前本机实现位于
`handfree-ssh-mcp-main/plugins/rexp.mjs`；它支持多个 `targets`，可选 `defaultServer`。
本分支保留已有 HTTP API 与客户端代码以兼容旧流程，但 SSH MCP 接入不调用它们。

## 验证范围

已在 Ubuntu 主机上用一次性平台根目录完成项目上传、提交、调度、日志读取、评测、
分析和结果取回，并验证从安装包运行 `lab project create` 与 `lab agent-kit export`。
正式平台根目录和实验数据目录由使用者指定，测试不应写入正式根目录。
