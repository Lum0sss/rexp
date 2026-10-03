# REXP 架构设计（v0.1）

本分支的控制端入口是 Handfree SSH MCP 插件：SSH 下发 `lab` 命令，SFTP 传输项目与
结果，REXP 在被控端继续执行排队、运行、评测和分析。详见
[Handfree SSH MCP 接入](ssh-mcp-integration.md)。下方 HTTP 客户端结构保留为兼容路径。

## 分层

```
clients: lab CLI │ HTTP client (rexp.client) │ 离线 Agent Kit（另一台电脑）
                │
                ▼
rexp/server ── Application Service（rexp.server.services）
   ├── Scheduler / Runner / Node / Plugins / Evaluation / Analysis
   ├── HTTP API（rexp.server.api，stdlib，/api/v1/*）
   └── State Store (SQLite) + Storage (PLATFORM_ROOT/...)
                │
                └── research/<project>/<version>/experiment/experiment.py
```

CLI 与 HTTP API 都只做参数/传输，业务逻辑集中在 Application Service；未来客户端只需
对接 `rexp.client` 与 `/api/v1/*`，无需改动核心。共享的 `rexp.core`、`rexp.models`、
`rexp.datasets` 被服务端与实验代码复用。

本机配置目录 `~/.rexp/`（一机一份，类似 `~/.codex`，`REXP_HOME` 可覆盖）：
`config.yaml` 保存服务端配置（platform_root / node_id / server host+port，`lab server
set-port/set-host` 修改），`client.yaml` 保存客户端连接地址。旧安装写在
`configs/platform.yaml` 的 `server:` 段仍作为回退读取。

客户端还提供 MCP Server（`lab client mcp`，stdio）：Agent 以 MCP 工具形式调用平台的全部
远程能力（平台事实/Skill/项目上传/提交/控制/评测/分析/取结果），实现全链路自动化。

客户端代码位于独立轻量包 `client/`（`rexp_client`，依赖仅 mcp + pyyaml），可单独安装到
不跑实验的机器（如 MacBook）；平台侧 `rexp/client/*` 是该包的薄封装。

Agent 的 `skills` 工具返回服务端可用的 Skill 内容，来源优先级：
`platform_repo/skills`（`lab repo set` 指定，可覆盖）→ 源码仓库 `skills/`（源码运行时自动识别）
→ 安装包内置 `rexp/skills/`（`python tools/sync_skills.py` 与仓库 `skills/` 保持同步）。
远端 Agent 经 MCP 拉取到的是同一份内容。

## 核心概念

- **Research Project**：科研工作的基本单位（一个 Idea 对应一个 project），下含版本 v1/v2/...，每个版本含
  experiment / evaluation / analysis / configs / tests / README.md。
- **Run**：一次具体运行，目录 `runs/<project>/<version>/run_XXX/`，含 metadata / logs / checkpoints /
  artifacts / evaluation / analysis。失败重试创建新 run（run_001 不覆盖）。
- **Node**：一台安装了平台并运行实验的机器。Node 记录硬件与 schedule（如 latest_run_time 23:00）。
- **Environment**：Node 上的 Python 执行环境（conda env 或显式 python 路径）。实验通过
  `environment:` 选择；默认用 `default` 环境；provenance 记录实际解释器路径。
  安装包运行时仅把 `rexp` 包通过 `PLATFORM_ROOT/cache/runner_import/` 暴露给实验解释器，
  依赖仍从所选环境加载，避免平台 Python 与实验 Python 版本不同造成二进制包冲突。
- 平台事实将运行环境与计算环境分开：`platform_runtime` 只说明运行调度器的 Python；
  `node` 只说明主机硬件和 GPU 驱动；`environments[]` 才说明每个实验环境的 Python、
  PyTorch、PyTorch CUDA 版本与 CUDA 可用性。未注册 `default` 时，省略实验的
  `environment:` 会回退到平台 Python，需显式选择其他已注册环境才能使用其依赖。
  已注册的 `default` 如果解释器失效则等待资源修复；重新登记环境会清除旧探测缓存。
- **Model / Dataset Asset**：平台托管的模型与数据集，分别存于 PLATFORM_ROOT 的
  `models_store/<name>/`、`datasets_store/<name>/`，每个资产目录带 `asset.yaml` manifest。
  `lab model|dataset`（服务端 CLI）、`/api/v1/models|datasets`（HTTP）、`rexp-client model|dataset`
  与 MCP 工具均可增删改查；`platform_facts` 返回 `models[]`/`datasets[]`（含绝对 path），
  实验代码引用该路径加载，避免 AutoModel 下载到系统缓存。下载优先 modelscope（SDK 缺失时报错提示）。

## 状态机

平台：OFF → (start) → RUNNING → (空闲) IDLE → (到点) SCHEDULE_BLOCKED → (手动/异常) STOPPING/OFF。
实验：submit → PENDING → RUNNING；条件不满足时进入 WAITING_FOR_NODE / WAITING_FOR_RESOURCE /
WAITING_FOR_SCHEDULE；暂停 PAUSING → PAUSED；异常退出或断电 → RECOVERABLE；完成 COMPLETED；
失败 FAILED；取消 CANCELLED。平台状态与实验状态完全分离。

## 调度逻辑（单节点 v0.1）

1. 启动时扫描 RUNNING/PAUSING 且进程已死或心跳过期的 run → RECOVERABLE。
2. 每 tick：刷新节点硬件与环境缓存（60s 一次），重新加载 nodes.yaml。
3. 按 submitted_at 顺序取候选 run：target_node → environment 可解析 → 资源（GPU 数/显存/CPU/内存/
   环境 CUDA 能力）→ 调度窗口（now + estimated_minutes <= latest_run_time）。
4. 通过检查则启动子进程 runner；每 tick 监控进程存活与心跳，自动暂停/回收。
5. 到 pause 时间（latest_run_time - pause_before_minutes）请求运行中实验优雅暂停。

在 POSIX 系统中，每个 runner 使用独立进程会话与进程组，停止进程树时不会误伤调度器。
调度器会回收已退出的子进程；Linux 上的僵尸进程不视为仍在运行，以便及时标记异常退出的 run。

## 可恢复性

- checkpoint 原子写入（临时文件 + os.replace），带 SHA-256 校验，manifest.jsonl 记录历史。
- 断电/强杀后：runner 心跳停止 + 进程消失 → 下次 start 标记 RECOVERABLE；`lab resume` 从最新有效
  checkpoint 继续，不从头开始。

## 扩展

- Model / Dataset / Evaluation / Plugin：注册表 + 基类，LLaDA/Dream 只是 Model Adapter。
- Plugins 目录：PLATFORM_ROOT/plugins/<name>/plugin.py，通过 register(registry) 挂接。
- 平台核心不出现 `if model == "LLaDA"` 之类的方向绑定逻辑。
