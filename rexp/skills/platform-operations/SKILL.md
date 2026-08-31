# Platform Operations Skill（REXP 平台操作）

本 Skill 供 AI Agent 使用：在用户的科研平台上完成环境检查、项目创建、实验提交、
运行状态查询、暂停/恢复/重试、评测与分析等日常操作。

> 维护规则：本文件必须与仓库根 `docs/使用说明书.md`（即 `../../docs/使用说明书.md`）
> 保持一致。任何 CLI 命令/参数/行为变更，必须在同一提交内同步更新本文件与说明书，
> 并跑通测试（见仓库根 `AGENTS.md`）。

## 1. 平台是什么

REXP = Research Experiment Platform：单节点、离线优先的个人科研实验平台。
职责边界：Node / Scheduler / Queue / Run 生命周期 / Checkpoint / Storage / Provenance。
科研逻辑（实验、评测、分析）在 Research Project 里，平台核心不绑定模型或研究方向。

代码分层：`rexp/core`（共享）、`rexp/models` / `rexp/datasets`（共享适配器）、
`rexp/server`（服务端：调度/运行/API）、`rexp/client`（客户端库与离线工具）、
`rexp/cli`（lab 命令）。业务逻辑集中在 `rexp.server.services`。

## 2. 关键概念

- **PLATFORM_ROOT**：平台根目录，所有数据从这里派生。解析优先级：
  CLI `--root` > 环境变量 `PLATFORM_ROOT` > 用户配置 `~/.rexp/config.yaml`。
  用 `lab doctor` 确认当前根目录（`lab status` 不显示根目录）。
- **Node**：一台运行平台的机器，记录硬件与 schedule（如 23:00 断电）。
- **Environment**：节点上注册的实验环境（conda env 或显式 python），实验用
  `environment:` 字段选择；省略 = `default`。缺依赖时 `lab node env install-deps <name> [--research]`。
- **Research Project / Version**：`research/<project>/<version>/`，含 experiment /
  evaluation / analysis / configs / tests / README.md。
- **Run**：一次具体运行，`runs/<project>/<version>/run_XXX/`；失败 retry 建新 run，不覆盖历史。
- **状态**：
  - 平台：OFF / IDLE / RUNNING / STOPPING / SCHEDULE_BLOCKED / ERROR
  - 实验：PENDING / WAITING_FOR_NODE / WAITING_FOR_RESOURCE / WAITING_FOR_SCHEDULE /
    RUNNING / PAUSING / PAUSED / RECOVERABLE / COMPLETED / FAILED / CANCELLED

## 3. 命令参考

运行方式：`lab <命令>`（仓库根目录下）。

### 初始化与状态

- `lab init [--root PATH] [--node-id ID] [--repo PATH] [--yes]`：初始化根目录（交互式或指定；
  `--repo` 指定代码仓库，源码运行时自动识别，pip 安装时可不指定）。
- `lab repo show` / `lab repo set <path>`：查看 / 设置平台代码仓库（skills/项目模板来源）。
- `lab doctor`：环境体检（Python/Git/Conda/PyTorch/GPU/根目录/已注册环境）。
- `lab platform info [--json]`：平台事实（硬件/环境/CUDA/调度窗口）；
  `--json` 输出稳定 schema 的机器可读 JSON，供 Agent 设计实验前获取。
- `lab agent-kit export [--out PATH]`：导出离线 Agent Kit（Skill + 平台事实 +
  模板 + 说明书），供另一台电脑上的 Agent 离线设计实验。
- `lab start`：前台启动调度器；`lab stop` 优雅停止（先暂停实验）。
- `lab server [--host H] [--port P]`：启动服务端（调度器 + HTTP API），默认读本机配置
  `~/.rexp/config.yaml` 的 `server.host/port`（`lab init --port` 写入，`lab server set-port` /
  `set-host` 修改；旧 `configs/platform.yaml` 回退）。
- `lab client config set --url http://host:port` / `--host` / `--port`：配置客户端连接的服务端；
  `lab client ping` / `info` 验证连通与获取平台事实；配置存 `~/.rexp/client.yaml`。
- `lab client submit/queue/runs/run/resume/cancel/retry/eval/analyze/metrics/analysis/projects/
  project-create/upload/skills/node/envs/doctor`：远程调用服务端 API 执行对应操作。
- `lab mcp`：服务端原生 MCP Server（stdio，本地直连平台，不走 HTTP）；远端用
  `rexp-client mcp`（HTTP 远程），服务端走 HTTP 的等价项是 `lab client mcp`。供 Agent 自动化
  控制（拉取 facts/skills → 设计 → upload → submit → 监控 → eval/analyze 取结果）。
  各 Agent 配置见 [Agent 接入指南](../../docs/agent-mcp.md)。
- 独立客户端（MacBook 等）：`pip install rexp-client`（本地开发可用 `pip install ./client`），用
  `rexp-client` 命令执行远程操作与 MCP（`rexp-client mcp`）；依赖仅 mcp + pyyaml。
- `lab status`：平台状态、节点硬件、run 状态汇总。
- `lab version`：版本号。

### 模型与数据集

- `lab model list` / `lab model show <name>`：列出 / 查看 `models_store/<name>`（manifest + 绝对路径）。
- `lab model add <name> --path <服务器本地目录>`：把本地模型目录复制进平台存储；
  `--repo-id <repo>` 默认走 **modelscope**（`--source huggingface` 可切换），服务端后台下载；
  SDK 需已安装（服务端默认环境已装 modelscope）。
- `lab model update <name> --description ... --source ... --repo-id ...`：改元信息。
- `lab model remove <name> --yes`：删除模型资产（先确认，`--yes` 跳过）。
- `lab dataset list/show/add/update/remove`：数据集同模型（存 `datasets_store/<name>`）。
- 远端：`lab client model|dataset ...` 或 `rexp-client model|dataset ...`；Agent 经 MCP 用
  `models/get_model/add_model/update_model/remove_model` 与 datasets 同名工具。
- 实验引用：`platform_facts` 的 `models[]` / `datasets[]` 带绝对 `path`，实验代码用该路径
  加载即可，不要写死 AutoModel 下载到系统缓存；`--repo-id` 下载优先 modelscope。
- 下载是服务端后台任务：`add --repo-id` 立即返回 `status=downloading`，用
  `model show` / `dataset show`（或 MCP `get_model/get_dataset`）看
  `download.downloaded_bytes` 进度；`status=ready` 表示完成，`status=failed` 看 `download.error`。
- 下载长时间无进展会自动 failed（0.1.22：120s 停滞检测）；huggingface.co 不通时服务端
  自动回退 hf-mirror，也可 `--source modelscope`（先 `pip install modelscope`）。

### 节点与环境

- `lab node info`：本机硬件（GPU/显存/CPU/内存/驱动/torch）。
- `lab node schedule-set [--node-id ID] [--enabled|--disabled] [--latest-run-time HH:MM]
  [--timezone TZ] [--pause-before-minutes N]`：节点运行时间窗（如 23:00 断电）。
- `lab node env add <name> --conda-env <env> | --python <path> [--description TEXT]`：注册环境。
- `lab node env list`：列出环境并现场探测（torch/CUDA）。
- `lab node env remove <name>`：删除环境注册。
- `lab node env install-deps <name> [--research]`：给环境装平台核心依赖（+科研依赖）。

### 项目与提交

- `lab project create <project> --version <v> [--domain ...] [--template default|dlm_kv_staleness]`：
  创建项目骨架（别名 `project-create`）。
- `lab submit <project> <version> --config <yaml>`：校验并提交实验，生成新 run（PENDING）。
  注意：先 `project create`，且配置文件里 `environment:` 必须在节点上已注册。
- `lab queue`：排队中的实验；`lab runs [--project X] [--status S]`：运行记录列表。

### 运行管理

- `lab run show <run_id>`：run 详情（别名 `run-show`）。
- `lab run resume <run_id>`：续跑 PAUSED / RECOVERABLE 的 run（从 checkpoint 继续）。
- `lab run cancel <run_id>`：取消（PENDING/WAITING/RUNNING/PAUSING；已完成的不允许）。
- `lab run retry <run_id> [--config yaml]`：以新 run 重试（旧 run 保留；换配置时
  environment/target/resources 会从新配置同步）。
- `lab run eval <run_id> [--evaluator NAME]`：跑评测脚本，写 `evaluation/metrics.json`。
- `lab run analyze <run_id> [--script NAME]`：跑分析脚本，写 `analysis/`。

## 4. 典型操作模式

### 首次使用

```bash
python -m pip install pyyaml pydantic typer rich   # 运行 lab.py 的环境需要核心依赖
lab init --root D:\ResearchPlatform
lab node env add default --conda-env llm-platform
lab node env install-deps default --research
lab project create my_idea --version v1 --domain dlm
lab submit my_idea v1 --config <root>\research\my_idea\v1\configs\smoke.yaml
lab start            # 前台运行；另开终端用 status/queue 查看
```

### Agent 设计实验前

```bash
lab platform info --json
```

把返回的 GPU/显存/环境/CUDA/调度窗口事实交给实验设计 Skill；
环境变化无需改 Skill，事实每次实时获取。

### 断电/异常恢复

```bash
lab status           # 若 run 显示 RECOVERABLE
lab run resume <run_id>
```

### 实验失败后重试

```bash
lab run show <run_id>          # 看 error_message
lab run retry <run_id>         # 建 run_XXX 新 run
```

### 23:00 自动暂停

节点 schedule 开启且到暂停时间后，运行中实验自动 PAUSED。次日：

```bash
lab start
lab run resume <run_id>
```

## 5. 排障

- `No such command`：用 `lab --help` 查看；嵌套与扁平写法（如
  `project create` / `project-create`）都可用。
- `Config not found`：报错会显示当前根目录与可用配置；先确认 `lab init` 的根目录，
  再确认 `project create` 已执行。
- `WAITING_FOR_RESOURCE`：看 wait_reason——环境未注册 → `node env add`；
  显存/CUDA 不足 → 换 GPU 环境或改资源声明。
- `WAITING_FOR_SCHEDULE`：超过 `latest_run_time`，改 schedule 或等窗口开放。
- 实验 FAILED：`run show` 看 error_message；`node env install-deps` 补依赖后 retry。
- 环境缺 torch/CUDA：`node env list` 看探测结果；换 cu12x+ 的环境。
- 远端 `ping` OK 但 `info` 报 `RemoteDisconnected` 且后续请求卡住：多为服务端首次
  `platform_facts` 重活（torch 导入 + conda 环境探测，最长 180s）占住请求线程所致。
  0.1.16 起 `lab server` 启动时自动预热；旧版本先在本机 `lab platform info --json`
  热一次再重启服务端。客户端请求带 60s 超时，瞬时断连自动重试一次；
`lab server` 输出逐行记录请求，可据此判断请求是否到达服务端。

## 6. 边界与禁止

- 不自动管理实验室 SSH/GPU；不自动开机运行；不迁移 target_node 指定的实验。
- 不手动改 `runs/` 下的文件；不把运行产物写进 research/ 或仓库根目录。
- 平台没有的能力优先用 Plugin / 项目内扩展，改 Core 必须遵守 `AGENTS.md` 的同步规则。

