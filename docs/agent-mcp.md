# Agent 接入指南

REXP 保留 CLI 与本机原生 MCP。SSH MCP 是通信平台，经所选 SSH 连接执行该主机的 rexp，
SFTP 负责跨主机文件传输；不需要额外 HTTP 服务或启动远端 rexp mcp。

## SSH MCP 通用插件

SSH 主机认证和命令/路径策略仍在 SSH MCP 的私人 servers 配置中。
插件 registry 默认位于 MCP 宿主机 `~/.config/handfree-ssh-mcp/plugins.yaml`，
由 `--plugins` 或 HANDFREE_PLUGINS_CONFIG 覆盖。个人配置放在用户配置目录。

registry 引用独立插件 manifest：

```yaml
schemaVersion: 1
plugins:
  rexp:
    manifest: ./plugins/rexp.yaml
    connections:
      gpu-a:
        platformRoot: /srv/rexp
        rexpPath: /opt/conda/bin/rexp
        platformPython: /opt/conda/bin/python
```

manifest 由 SSH MCP 项目的 examples/plugins/rexp.yaml 提供，声明安装来源、执行入口、
版本与 skill 命令。连接别名属于用户配置，不固定为某台服务器。platformRoot、rexpPath
使用对应主机的绝对路径；平台运行环境与实验环境分开；init 绑定 uv/Conda/venv，优先已有 uv，环境统一放在根目录 env/ 下。

Agent 操作顺序：

1. list-servers 发现目标 SSH connectionName，plugin-list 发现 rexp 插件。
2. plugin-activate，传 plugin="rexp"、connectionName=所选别名。默认只查安装版本和 skill 目录。
   缺少程序时显式选 mode="install"；更新时选 mode="update"，先检查工作负载。
3. plugin-skill 获取 platform-operations；设计实验再获取 experiment-authoring。
   这些内容来自实际安装版本，不是 SSH MCP 内置的 rexp 命令副本。
4. plugin-run 的 args 是不含 rexp 的参数数组，例如：
   `["platform","info","--json"]`、`["runs","--json","--limit","30"]`、
   `["run","show","run_001","--json"]`、`["run","logs","run_001","--lines","50","--json"]`。
   每次使用相同的目标 connectionName 与 plugin="rexp"。
5. 在传文件前核对 platform info 返回的 platform_root 与预期一致，再用原有 SFTP 工具上传/下载。
   通用插件不替任意 SFTP 请求自动检查实验根目录。

更新 platform 后重新读取 skill；新增 rexp 命令不需要同步修改 SSH MCP 的业务映射。
读取 skill 不等于安装全局客户端 skill。submit 只入队；rexp start 是独立的持久调度器进程，
不会因 MCP 连接退出而自动停止。不要用普通同步 plugin-run 启动永久前台循环。

## 无 SSH MCP 时

CLI 同样可以直接使用：`rexp skills list --json`、
`rexp skills show platform-operations --json`。无需先初始化数据根目录。
有其他通信链路的客户端也可以按自身能力调用 CLI 或原生 MCP。

## 本机原生 MCP

在安装 rexprun 的主机上启动 stdio：

```toml
[mcp_servers.rexp]
command = "rexp"
args = ["mcp"]
```

可通过 skills() 获取全部说明，或 skill_catalog()/read_skill(name) 按需读取同一份 skill。
其文件路径参数属于 MCP 服务所在主机；跨主机文件传输由通信层处理。
