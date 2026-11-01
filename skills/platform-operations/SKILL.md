---
name: platform-operations
description: 使用 REXP 管理实验队列、环境、日志、断点恢复与评测。通过 SSH CLI 或原生 MCP 操作平台时读取。
---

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
`rexp/server`（服务端：调度/运行/本机 MCP）、
`rexp/cli`（lab 命令）。业务逻辑集中在 `rexp.server.services`。

## 2. 关键概念

- **PLATFORM_ROOT**：平台根目录，所有数据从这里派生。`--root` 只用于 `lab init`；
  其他命令按环境变量 `PLATFORM_ROOT` > 用户配置 `~/.rexp/config.yaml` 解析，
  不支持全局 `lab --root`。
  用 `lab doctor` 或 `lab status` 确认当前根目录。
- **Node**：一台运行平台的机器，记录硬件与每日运行时间限制（如 23:00 前结束运行）。
- **Environment**：节点上注册的实验环境（conda env 或显式 python），实验用
  `environment:` 字段选择；省略 = `default`。缺依赖时 `lab node env install-deps <name> [--research] --yes`。
- **Research Project / Version**：`research/<project>/<version>/`，含 experiment /
  evaluation / analysis / configs / tests / README.md。
- **Run**：一次具体运行，`runs/<project>/<version>/run_XXX/`；失败 retry 建新 run，不覆盖历史。
- **状态**：
  - 平台：OFF / IDLE / RUNNING / STOPPING / SCHEDULE_BLOCKED / ERROR
  - 实验：PENDING / WAITING_FOR_NODE / WAITING_FOR_RESOURCE / WAITING_FOR_SCHEDULE /
    RUNNING / PAUSING / PAUSED / RECOVERABLE / COMPLETED / FAILED / CANCELLED

## 3. 命令参考

运行方式：安装 `rexp-server` 后执行 `lab <命令>`。

### 初始化与状态

首次安装与初始化：先确认目标机器、平台安装环境和数据根目录。用户未指定的目录、
需要选择的初始化参数应先询问；用户明确授权“看着办”时才根据磁盘空间、现有目录与
用途自行选择，并告知实际位置。已有平台根目录优先保留，不在源码、cache 或临时目录下另起安装。
发现 Conda 后先检查现有环境；可用独立 Conda 命名环境运行平台（平台无需 PyTorch）。
Windows 平台命令通常位于 `<环境>\Scripts\lab.exe`，Python 位于 `<环境>\python.exe`；
通过 SSH 执行时使用目标系统支持的 shell，不直接套用 POSIX env/sh 命令。

安装成功与实验就绪是两步：执行 `lab init --root <已确认绝对目录> --save-default --yes`。
初始化默认创建独立 Conda 命名环境 `rexp-default`，登记为 `default`：只装 NumPy、Python
及 runner 基础依赖，供轻量 CPU 分析脚本使用，不预装 PyTorch/CUDA。已有 default 不覆盖。
`--default-conda-env NAME` 可指定其他名称；仅需存储初始化时显式加 `--skip-default-env`，
并说明环境设置尚未完成。初始化下载可能较慢，SSH/plugin-run 和客户端请求都留足时间（如 900000ms）。
失败后修复原因并重跑相同 init 命令，复用现有根目录，不删除数据或另起目录。

真正跑实验前读取 `conda env list --json` 和 `lab node env list --json`，
先检查 default 或其他已登记环境是否满足项目依赖，不满足才选择或新建专用环境。优先复用合适环境；确需新建时
以实验的 Python/依赖要求为准，要求不清楚则询问用户，不能猜测 baseline 依赖。
登记后用 `lab node env show <name> --refresh --json` 核对解释器与依赖，补中文介绍。
若不登记为 `default`，每个实验必须显式填写 `environment:`；不要依赖旧版默认回落到平台 Python。
最后执行插件内的 `lab doctor --json`，并通过普通 SSH 调用同一 lab 路径
（不额外设置 PLATFORM_ROOT）执行 `doctor --json`，确认二者根目录与环境一致。
首次初始化会保存默认根目录；已有默认根目录时，用 `--save-default` 明确切换。
仅环境变量临时切换根目录不改变已有默认根目录，不能把插件内成功当成普通终端也已配置成功。
`experiment_setup.status=needs_environment` 表示尚未登记环境，
应报告初始化未完成；`registered` 仅代表登记完成，不代表项目依赖已通过检查。
仅安装平台不自动启动调度器，也不自动创建测试实验。

- `lab init [--root PATH] [--node-id ID] [--yes] [--save-default] [--default-conda-env NAME] [--skip-default-env]`：
  初始化或补全现有根目录，并默认准备独立的 default 环境。首次保存默认根目录；
  已有默认根目录且设置 PLATFORM_ROOT 时保留原默认，除非显式加 `--save-default`。
  平台运行无需 Git，Skill 与项目模板随安装包提供。
- `lab doctor`：分别查看平台 Python、主机硬件和实验环境。平台 Python 无需 PyTorch；
  实验的 PyTorch/CUDA/NPU 能力看 `lab node env list`。
- `lab platform info [--json]`：平台事实（硬件/环境/CUDA/调度窗口）；
  `--json` 输出稳定 schema 的机器可读 JSON，供 Agent 设计实验前获取。
- `lab start`：前台启动**实验调度器**，持续从队列分配任务；需在持久会话中保持进程存活。
  上次进程异常退出时自动清理旧状态再启动。`lab stop` 请求暂停运行中的实验再退出。
  `lab submit` 只入队；提交后用 `lab status` / `lab queue` 确认调度器存活和任务状态。
  已有调度器运行时直接复用；OFF 时才启动，不为提交新任务重启正在管理实验的调度器。
  启动时自动恢复有有效断点的 PAUSED/RECOVERABLE 任务，重新入队并按当前资源分配 GPU；
  先等待旧 runner 进程组退出。无有效断点的暂停任务保留原状态并写明原因；
  FAILED/CANCELLED/COMPLETED 不自动重跑。自动续跑只针对启动时的存量，避免运行中反复恢复。
  原 GPU 编号是历史分配记录，恢复仍须通过当前环境、资源和每日时间限制检查。
- `lab mcp`：本机原生 MCP stdio 入口；SSH MCP 插件经 SSH 执行 CLI，不要求启动它。
- 通用插件入口：先 `plugin-list`，再 `plugin-activate`（默认只检查版本/skill 目录），
  `plugin-skill` 读取 `platform-operations`；设计实验还要读取 `experiment-authoring`。
  调用时传 `plugin: "rexp"` 与当前 SSH `connectionName`。`plugin-run` 的 `args` 是
  不含 `lab` 的参数数组，如 `["platform", "info", "--json"]`、`["runs", "--json"]`、
  `["run", "show", "run_001", "--json"]`。更新插件后重新获取对应版本的 skill。
- 私人插件 registry 位于 MCP 宿主机用户配置目录，按 `connections.<SSH别名>` 设置
  `platformRoot`、`labPath`、`platformPython`。这只是每台主机的路径配置，目标由 SSH MCP 选择。
  每条 lab 命令显式带 `PLATFORM_ROOT`；上传/下载用 SSH MCP 原有 SFTP 工具。
  传输前先查询 `lab platform info --json`，核对 platform_root 与预期固定根目录一致；
  通用插件不会自动替所有文件传输做这个业务检查。所有路径属于对应执行主机。
- `lab status`：平台状态、当前根目录、实时节点硬件、run 状态数量汇总；若旧状态称 IDLE 但调度器进程已退出，显示 OFF。具体实验及进度用 `lab runs`。
- `lab version`：版本号。

### 模型与数据集

- `lab model list` / `lab model show <name>`：列出 / 查看 `models_store/<name>`（manifest + 绝对路径）；
  列表显示 `status`，大小自动用 B/KiB/MiB/GiB，详情有原始 `size_bytes`。
- `lab model add <name> --path <服务器本地目录>`：把本地模型目录复制进平台存储；
  `--repo-id <repo>` 默认走 **modelscope**（`--source huggingface` 可切换），命令等待下载完成；
  先在平台运行环境安装对应的下载 SDK。
- `lab model update <name> --description ... --source ... --repo-id ...`：改元信息。
- `lab model retry <name>`：同名重试失败的网络下载；前次错误保留在 `attempts[]`，不会覆盖 ready 资产。
- `lab model remove <name> --yes`：删除模型资产（先确认，`--yes` 跳过）。
- `lab dataset list/show/add/update/remove`：数据集同模型（存 `datasets_store/<name>`）。
- `lab dataset retry <name>`：同名重试失败的数据集下载。
- 控制端可通过 Handfree SSH 分别执行 `lab model ...` 或 `lab dataset ...`；本机 MCP 提供
  `models/get_model/add_model/update_model/remove_model` 与 datasets 同名工具。
- 实验引用：`platform_facts` 的 `models[]` / `datasets[]` 带绝对 `path`，实验代码用该路径
  加载即可，不要写死 AutoModel 下载到系统缓存；`--repo-id` 下载优先 modelscope。
- `lab model/dataset add --repo-id` 与本机 MCP 添加工具会等待下载完成并返回
  `status=ready` 或 `status=failed`；失败的 CLI 命令以非零状态退出，原因见
  `download.error`。通过 SSH 执行时要留足命令超时时间。
- 下载长时间无进展会自动 failed（默认 120s 停滞检测）；huggingface.co 不通时服务端
  自动回退 hf-mirror，也可 `--source modelscope`（先 `pip install modelscope`）。

### 节点与环境

当前实验环境统一由 **Conda** 管理。切换 baseline 不等于必须创建环境，先按以下顺序判断：

1. 读取 `lab node env list --json` 或 `lab platform info --json` 的 `environments[]`，
   根据 `description`（中文用途/适用场景/已知限制）、Python、PyTorch/CUDA 和
   `key_packages`（实际安装版本摘要）筛选候选环境。
2. 需要更多依赖版本时用 `lab node env show <name> --json` 查看完整 `packages`；
   刚装过依赖、信息未知或怀疑缓存过时时加 `--refresh`，等待重新探测。
   没写介绍或探测失败不等于环境不可复用，不要因此直接新建环境。
   继承环境的同名包按解释器搜索顺序取优先版本；以实时探测为准，不照抄旧介绍里的版本。
3. 使用项目 `requirements.txt` 执行
   `lab project deps check <project> <version> --environment <候选名>` 检查真实版本约束，
   并核对 Python/CUDA、项目文档要求及必要的最小 smoke。介绍相似或 PyTorch 版本相同不能保证兼容。
   无 requirements 时按项目实际依赖核对，不能把缺少要求当成兼容通过。
4. 有兼容环境就复用；只有现有环境不兼容且需要隔离时才创建。
   同时查 `conda env list --json`，有合适但未登记的环境时补登记即可。
   不改动其他实验依赖来强行复用，也不修改正在运行实验的环境。

例如（名称与 Python 版本按实际依赖选择）：

```text
conda create --name <Conda环境名> python=<版本> -y
lab node env add <平台环境名> --conda-env <Conda环境名> --description <中文用途、适用场景及已知限制>
lab node env list
```

新环境使用 Conda 当前 `envs_dirs`，不要自行修改该配置，也不要用 `--prefix`
在 `cache/envs`、`tmp`、项目目录等位置创建；不要自动使用 venv、virtualenv 或 uv venv。
非交互 SSH 中找不到 Conda 时，先通过 `lab doctor` 查询可执行文件路径，
使用其绝对路径；仍无法定位时说明问题，不自行换用其他环境管理器。
实验配置的 `environment:` 填平台注册名；依赖安装按下文 `project deps` 流程进行，
不要向平台 base 安装实验依赖或修改仍在运行实验的环境。
用户明确指定其他管理方式或存放位置时遵从用户。

- `lab node info`：本机硬件（GPU/显存/CPU/内存/驱动），不表示实验环境的 PyTorch/CUDA。
- `lab node schedule-set [--enabled|--disabled] [--latest-run-time HH:MM]
  [--timezone TZ] [--pause-before-minutes N]`：查看/设置**每日运行时间限制**，无参数只查看。
  `enabled` 只控制这项时间限制；`latest_run_time` 是每天的截止时刻（如 23:00），
  不是上次实验执行时间。未启用限制时可全天调度，实验调度器是否运行用 `lab status` 查看；
  启停用 `lab start` / `lab stop`。
  节点 ID 在初始化时由 `lab init --node-id` 指定，不能通过调整时间窗来改名。
- `lab node gpu-limit --max-per-run 1`：限制一个 run 最多使用 1 张 GPU；不同 run 仍可各用一张卡。无参数查看，`--unlimited` 解除限制。
- `lab node env add <name> --conda-env <env>` 或
  `lab node env add <name> --python <path>`（均可加 `--description TEXT`）：只注册已有环境，不创建环境。
  当前流程使用 `--conda-env`；`--python` 保留兼容已有解释器。
- `lab node env list [--json]`：列出介绍、Python/PyTorch/CUDA 与主要包版本摘要、探测时间/错误。
- `lab node env show <name> [--json] [--refresh]`：环境介绍和完整包版本；`--refresh` 等待实时探测。
- `lab node env update <name> --description TEXT`：只补充/修改介绍，保留解释器和探测缓存。
  登记环境时 Agent 必须写简短中文介绍，例如“文本模型推理与评测；兼容标准 attention；不支持 flash-attn”。
  只记录已确认用途和限制，不凭环境名猜测 baseline 兼容性。版本由平台自动采集，无需手动维护版本清单。
  复用环境并验证新场景后可补充介绍；旧环境无介绍显示 `—`。
  同名重新登记会清除探测缓存，相同绑定未传介绍时保留旧介绍；修改介绍应使用 `update`。
- `lab node env remove <name>`：删除平台中的环境注册，不删除 Conda 环境本身。
- `lab node env install-deps <name> [--research] --yes`：给环境装平台核心依赖（+科研依赖）；
  成功后旧探测缓存会清除，用 `lab node env list` 复查。

### 项目与提交

- `lab project create <project> --version <v> [--template default|dlm_kv_staleness]`：
  创建项目骨架。
- `lab project list`：列出平台中的项目和版本。
- `lab project deps check <project> <version> --environment <name>`：检查项目
  `requirements.txt` 在已注册实验环境中的缺包和版本冲突；返回解释器、SHA-256 和受影响 run。
- `lab project deps install <project> <version> --environment <name> --sha256 <check返回值> --yes`：
  显式安装检查过的依赖；调度器必须已停止，目标不能是平台 Python。结果记在
  `PLATFORM_ROOT/.platform/dependency-installs/`。Handfree 可通过普通 SSH 命令调用。
- `lab submit <project> <version> --config <yaml>`：校验并提交实验，生成新 run（PENDING）。
  每份新配置必须含 `experiment.description`（默认用简体中文简述目的、信号和设置）及
  `experiment.total_samples`（正整数，预计样本数）；缺失时提交失败。
  Agent 提交前检查说明语言：用户未指定其他语言时，将已有英文说明依据实际配置改成
  简短中文，关键差异写在开头，必要的模型名和技术缩写可保留英文；不要用实验名或参数串
  代替说明。终端、Web 和完成/故障通知会直接使用这段文字。
  注意：先 `project create`。省略 `environment:` 且未注册 `default` 时会提示该 run 将使用平台 Python；
  GPU 实验应显式选择已注册的环境。项目、版本名必须是单个目录名，
  不能包含路径分隔符；项目文件上传不得越出项目目录。
- `lab queue`：排队中的实验；调度器未运行时会提示队列无法自行启动。
- `lab runs [--project X] [--status S] [--limit N|-n N] [--all] [--json]`：终端默认显示最近 30 条，
  `--limit N` 指定条数，`--all` 显示全部；先筛选再取最近记录，按提交时间从新到旧展示（最新在前，同一秒提交时后提交的在前）。
  `--all` 与 `--limit` 不能同时使用。`--json` 默认保留完整历史，显式 `--limit N` 时限制条数。
  紧凑列表显示任务号、实验说明预览（最多约 28 列宽，超出省略）、分配的 GPU 编号、状态、“已处理/预计总样本数”和提交时间；缺失值显示 `—`。项目、实验名、环境及完整说明用 `lab run show` 查看；`--json` 同时提供原始时间和按平台时区转换的 `submitted_display`。

### 运行管理

- `lab run show <run_id>`：run 详情、实验说明、预计总样本数与剩余数、分配的 GPU 编号、评测登记状态以及日志和产物目录。
  人类命令显示的时间按 `configs/platform.yaml` 的时区转换，格式为 `YYYY-MM-DD HH:MM:SS`；数据库与机器可读记录仍保留 UTC。
- `lab run logs <run_id> [--lines N]`：查看实验日志末尾（默认 50 行，最多 1000 行）。
- `lab run pause <run_id> [--json]`：仅请求单个 RUNNING 实验协作暂停，不停止调度器、不强杀进程。返回 PAUSING 仅表示已请求；须等脚本响应安全边界、保存有效 checkpoint 后变为 PAUSED。脚本不响应时会继续运行，正常完成也可能先发生。重复请求 PAUSING 是幂等的。
- `lab run resume <run_id> [--json]`：手动续跑 PAUSED / RECOVERABLE 的 run，校验有效 checkpoint 后入队；
  适用于调度器已运行时主动恢复任务。重启用 `lab start` 即可自动接续，无需逐个 resume。
- 进度使用 `ctx.report_progress(...)`，checkpoint 频率由实验设计按保存开销与重算成本决定；
  不要求每条样本保存，计时实验须把保存 I/O 排除在被测区间外。暂停时需脚本在安全边界保存状态。
- `lab run cancel <run_id>`：取消（PENDING/WAITING/RUNNING/PAUSING；已完成的不允许）。
- `lab run retry <run_id> [--config yaml]`：以新 run 重试（旧 run 保留；换配置时
  environment/target/resources 会从新配置同步）。
- `lab run eval <run_id> [--evaluator NAME]`：在该 run 记录的实验 Python 中跑评测，
  写 `evaluation/metrics.json`，日志在同一 run 的 `logs/`。
- `lab run analyze <run_id> [--script NAME]`：在同一实验 Python 中跑分析，写 `analysis/`。
- `lab run clean <run_id> [--yes] [--json]`：固定清空 `checkpoints/` 与 `artifacts/` 的内容，
  包括子目录和隐藏文件，保留这两个目录本身。默认仅预览占用；用户要求清理时加 `--yes` 一次执行，
  无需挑选目录，不依赖实验配置声明。`--json` 输出占用、是否允许清理、拦截原因和执行结果。
  仅允许 COMPLETED/FAILED/CANCELLED 且 runner 进程组已退出的 run；不隐式取消排队或暂停任务。
  同一 run 的清理、评测和分析不能并发执行，其他 run 可以继续运行。
  保留数据库 run 记录、项目脚本/配置、`metadata/`、`logs/`、`evaluation/`、`analysis/`；
  包括清理前的状态和样本进度。清理记录写入 `metadata/storage-cleanup.jsonl`，`run show` 可查看。
  清空也包括 `artifacts/final.json`、摘要等小文件；需要保留的结论和图表应预先写到
  `evaluation/`、`analysis/`。清理后无旧断点可续跑，依赖已删数据的评测/分析不能重算。
  不按 FAILED 状态、文件大小或磁盘紧张自动删除，不自行扩展到 logs、共享资产或其他目录。
  实验设计必须遵守 experiment-authoring 的 Run 存储约定，原始数据/中间产物不可散放到保留目录。

已登记的 `default` 环境如果解释器失效，run 会等待资源修复，不会退回平台 Python。

## 4. 典型操作模式

### 首次使用

```bash
python -m pip install rexp-server
lab init --root /srv/rexp --yes
lab node env add default --conda-env llm-platform --description "主要文本实验环境；按项目依赖检查兼容性"
lab node env install-deps default --research --yes
lab project create my_idea --version v1
lab submit my_idea v1 --config /srv/rexp/research/my_idea/v1/configs/smoke.yaml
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
lab start            # 自动检查有效断点并接续暂停/可恢复任务
# 另一个终端检查恢复结果；需要更多历史时加 --all
lab runs
lab queue
```

### 实验失败后重试

```bash
lab run show <run_id>          # 看 error_message
lab run retry <run_id>         # 建 run_XXX 新 run
```

### 23:00 自动暂停

每日运行时间限制开启且到暂停时间后，支持断点的运行中实验响应请求后 PAUSED。次日：

```bash
lab start            # 自动续跑；当前窗口不允许运行时仍会等待
```

## 5. 排障

- `No such command`：用 `lab --help` 查看顶层命令，再用 `lab project --help`
  或 `lab run --help` 查看对应子命令。
- `Config not found`：报错会显示当前根目录与可用配置；先确认 `lab init` 的根目录，
  再确认 `project create` 已执行。
- `WAITING_FOR_RESOURCE`：看 wait_reason——环境未注册 → `node env add`；
  显存/CUDA 不足 → 换 GPU 环境或改资源声明；GPU 被其他 run 预留 → 等待其进程退出。
  一张 GPU 默认独占；多卡主机可让不同 run 分别运行。`min_vram_gb` 按每张卡计算，
  CPU/RAM 也会扣除已有 run 的预留量。推理 COMPLETED 不等于评测通过；
  `evaluation: recorded` 仅代表结果已登记，后续项目门槛应显式核对指标。
  若 run 没有默认 analysis，先读命令列出的可用脚本，并核对与该 run 配置快照是否匹配，
  再显式使用 `lab run analyze <run_id> --script <name>`。
- `WAITING_FOR_SCHEDULE`：超过 `latest_run_time`，改 schedule 或等窗口开放。
- 实验 FAILED：先 `lab run show <run_id>` 看 error_message 和路径，再 `lab run logs <run_id>`
  查看 experiment.log 的日志尾部，必要时增大 --lines 并按 run 路径读完整 experiment.log / runner.err；若报错来自科学子进程，继续读其 science.log 等完整日志。
  先区分同目录导入/模块定位、配置与资产、环境依赖、资源不足、实验算法或业务断言错误。
  同目录模块找不到先核对文件上传与导入约定；配置、校准与算法问题应修实验代码，不能一律补依赖。
  只有确认依赖缺失/版本不兼容才检查所选实验环境并按项目 requirements 处理；
  `node env install-deps` 仅是通用预设，不能修复任意实验错误。修正并验证后才 retry，旧 run 保留。
  子进程失败应由实验入口上报具体异常摘要与日志绝对路径，同时保留完整日志（见默认模板辅助模块）。
- `lab project deps check` 只核对声明依赖与环境版本，不执行 experiment.py、setup 或短测；
  检查通过不代表入口能导入或实验能运行。提交也不会自动加载大模型。
- 环境缺 torch/CUDA：`node env list` 看探测结果；换 cu12x+ 的环境。
- 根目录不一致：确认插件 `platformRoot` 与被控端初始化目录一致，
  再用 `lab platform info --json` 核对；不要向未知目录上传实验。

## 6. 边界与禁止

- 不自动管理实验室 SSH/GPU；不自动开机运行；不迁移 target_node 指定的实验。
- 不手动改 `runs/` 下的文件；不把运行产物写进 research/ 或仓库根目录。
- 平台没有的能力优先用 Plugin / 项目内扩展，改 Core 必须遵守 `AGENTS.md` 的同步规则。


## 通用插件接入与结构化查询（2026-10-16）

- CLI 帮助与程序提示统一英文；实验说明、环境介绍和本 skill 保持中文。
- `lab skills list --json` 获取当前安装版本的 skill 目录（name / description / sha256）；
  `lab skills show platform-operations --json` 获取正文、版本和哈希；省略 `--json` 为原文。
  无需 `lab init`，不读取数据根目录里的旧副本。
- 原生 MCP 保留 `skills()` 全文接口，新增 `skill_catalog()` / `read_skill(name)`，
  与 CLI 使用同一份随包发布的 skill。SSH MCP 可直接执行 CLI，并用 SFTP 上传文件；
  不要求启用远端 `lab mcp`，也不会自动安装全局客户端 skill。
- 每次连接选 SSH MCP 当前目标别名；为每台主机保留独立 `platformRoot` / `labPath`。
  这些路径属于执行命令的主机，不是 Agent 电脑上的路径。
- `lab status --json`、`lab queue --json`、`lab run show ID --json`、
  `lab run logs ID --lines 50 --json` 提供结构化查询。原有 `lab runs --json`
  schema_version=1 和默认完整历史保持兼容，终端列表仍默认最近 30 条。
- submit 只入队并报告调度器进程状态，不主动启动它。调度器不接收任务时，
  在持久会话中运行 `lab start`。插件退出或读取 skill 不应关闭调度器。
- cancel 返回 `cancellation.process_alive`；CANCELLED 是任务记录状态，不保证旧进程已退出。
  `lab stop` 请求脚本在安全边界保存/暂停；超时可能终止 runner，最近断点之后的工作可能丢失。
- run show 新增最近有效断点的保存时间/进度、与当前进度的差值、可否恢复及原因。
  无断点明确显示 none；`ctx.report_progress()` 不会隐式保存 checkpoint。
- queue 优先显示描述、状态、申请资源和等待原因，描述过长截断。
- 环境 remove/rebind 被未完成任务引用时拒绝执行，避免排队/暂停任务换错环境。
  更新 description 不受此限制。remove 仅删除登记，不删除 Conda 环境文件。
- `lab node env install-deps NAME [--research] --yes` 必须确认，且和 project deps install
  共用环境修改保护：停止调度器、无活动任务、目标不是平台 Python。
  `--research` 是通用预设；项目具体依赖版本优先走 `project deps check/install`。
  已取消但进程仍活着的任务也会阻止改包；同一解释器的已登记别名一并检查。
- 原生 MCP 补充 `status`、`logs`、`env_show(refresh)`、`env_update`、`env_remove`、
  `env_install_dependencies(confirm)`、`node_schedule`、`node_gpu_limit`、`list_runs(limit)`。
  调度器仍由 CLI 持久进程管理，不把前台循环包装成普通阻塞 MCP 工具。
- 删除无效的 `project create --domain`；实验 YAML 的 domain 字段仍可保留。
- `model/dataset update` 只更新元信息，不重新下载资产。`upload_project.local_dir` 与
  `submit.config_path` 均属于原生 MCP 服务所在主机；跨机器先用通信层传文件。


## 昇腾 NPU 节点（初步适配，待真卡验证）

- `lab doctor` / `lab platform info --json`：`node.accelerator_backend=npu` 时按 NPU 判断，
  `gpu_devices[].index` 是运行时逻辑编号；`card_id` / `chip_id` 是 npu-smi 板卡/芯片编号。
  不用物理板卡号替代逻辑编号。拓扑无法识别时不猜编号；先检查 `npu-smi info -m`。
- 实验环境看 `npu_available`、`npu_device_count`、`torch_npu` 和 `npu_error`。
  昇腾环境 CUDA 不可用正常；平台 Python 无需装 torch/torch_npu。
  登记后用 `lab node env show <name> --refresh` 检查目标实验解释器。
- 优先复用云主机已提供的兼容 Conda 环境，按官方 PyTorch/torch_npu/CANN/驱动版本表检查。
  不在平台环境安装科研框架，不对昇腾环境盲用 `install-deps --research` 安装通用 torch。
- 配置写 `resources.accelerator_backend: npu`，原 `gpu_count` / `min_vram_gb` 在这里代表
  NPU 数量 / 每卡显存。默认 auto 沿用节点后端，不代表实验脚本自动兼容另一后端。
- 用 `--template ascend_smoke` 创建小型真卡数值检查；通过后再迁移模型实验。
  分卡通过 runner 的 `ASCEND_RT_VISIBLE_DEVICES`，不重写容器启动时的 `ASCEND_VISIBLE_DEVICES`。
  这是进程级设备可见性约定，不提供恶意脚本的硬件隔离。
- 初期面向同构、未切分的 Linux 昇腾整卡节点；混合 NVIDIA/昇腾主机优先识别 NVIDIA。
  vNPU、Windows NPU 和多卡分布式训练未验证；不宣称自动适配 CUDA 内核、FlashAttention 等实现。

## Ray Tune 参数搜索

- 普通 `lab submit` 提交带 `experiment.tune` 的配置，排队/取消/暂停/恢复仍用既有 run 命令。
- `lab project create search_demo --template ray_tune`：生成 CPU 示例及 trainable/config。
- `lab tune list [--json]`：参数搜索列表。
- `lab tune show run_XXX [--json]`：trial 参数、指标、失败信息与 Pareto 候选。
- 原生 MCP 对应 `parameter_searches()` / `parameter_search(run_id)`；SSH-MCP 继续通过
  `plugin-run` 调 `args=["tune","list","--json"]` 或 `["tune","show",run_id,"--json"]`。
  不需要在 SSH-MCP 添加专用 Ray 工具。

Ray 仅需装入所选 Conda 实验环境（`rexp-server[tune]`），查询端与平台 Python 无须安装。
一个搜索在 `lab runs` 中只占一个父 run；trial 用 SQLite 资源租约进入统一调度，不产生独立 run。
父 run 不占整池资源；每个 trial 由平台分配空闲卡，进程退出前不释放租约。
双卡各跑一个单卡 trial：resources.gpu_count=2，tune.gpus_per_trial=1，max_concurrent_trials=2。
`lab node gpu-limit --max-per-run 1` 对参数搜索约束每个 trial，而非整个父资源池。
GPU 搜索当前只支持 CUDA；不要将 NPU 节点用于 Ray GPU 搜索。

父 run 的 `total_samples` 兼容字段存储计划 trial 上限，`progress_unit=trials`；原始配置
`experiment.total_samples` 仍指每个 trial 的样本计划。普通 run 的进度仍是 samples。
结束计数包含成功与失败 trial，ASHA 提前停止也属于已结束；不能把父 run 的 100% 理解为每个候选均完成全量训练。
时间预算可能导致少于计划 trial 就结束。

`lab stop` 请求 Ray 合作中断并保存搜索状态，仍受平台的退出超时限制；停止不是瞬时完成。
`lab start` 按已有启动恢复规则续跑，`lab run resume` 只恢复 PAUSED/RECOVERABLE。
模型计算能否续跑取决于 trainable 的 Ray checkpoint。`retry` 新建一轮搜索，不续用旧 trial。
`lab run clean` 清空 Ray 状态与收集数据，保留 metadata/tune.json 中的轻量摘要；清理后无法恢复。
不在用户实验进行时更新远端包或重启调度器。

列表读取独立的 `metadata/tune-summary.json`，不加载 trial 历史；详情读取 tune.json。
每个 trial 历史最多 128 点；有限搜索按计划预算收紧至约 20000 点。持续搜索按已生成数量收紧后续历史，最终指标和 trial 记录随搜索增长。

普通实验优先级为 0；`tune.yield_to_normal` 默认 false。开启后等待中的 trial 优先级为 1，
关闭后为 0（数字越小越优先），同级按实际入队顺序。只影响下一次派发，不杀掉运行中的 trial。
平台跳过暂时缺少资源/指定 GPU 不空闲的任务，不让队首阻塞后续可运行任务。
普通实验占用一张卡时，搜索仍可填充另一张空闲卡；不必等所有卡一起释放。
`resources.gpu_ids: [0]` 可将普通实验限定在指定物理卡；搜索可用 `[0, 1]` 限制可选卡池，不写则自动分配。

```sh
lab tune policy run_XXX --yield-to-normal       # 优先级 1，让位普通实验
lab tune policy run_XXX --no-yield-to-normal    # 优先级 0，同级 FIFO
lab tune policy run_XXX --yield-to-normal --json
```

设置持久化到平台 SQLite，恢复后保留；原生 MCP 用 `parameter_search_policy(run_id, yield_to_normal)`。
SSH-MCP 用 `plugin-run` 的同名 CLI 参数，不需要专用 SSH 工具。Web 搜索详情提供同一开关。
`lab tune show` / Web trial 列表默认按配置目标效果排序（max 降序、min 升序，缺失值靠后）；
多目标先展示已完成的 Pareto 候选，再按配置的指标顺序排序。Web 还可选择单指标排序。
`lab queue --json` 增加独立 trials 数组（含 priority/queue_order/wait_reason），不把 trial 混进 runs。

## 历史记录与研究方向

`lab runs --search "关键词" [--topic "研究方向"] [--stage smoke|small|full|analysis|search]`
支持检索描述、运行编号、项目、研究方向和研究问题，多词同时匹配；筛选在最近 N 条截取前执行。
`--json` 保留全部匹配历史，终端仍默认最近 30 条；`--limit` 可限制数量。
分类来自提交时的可选 `research_topic/study/stage`，不会按项目名推测历史结论或自动迁移旧目录。
设计实验前检索旧记录，优先复用适合的项目；一个想法不应自动对应一个新项目。

`lab tune show <run_id> --json` 的 trials 增加 number/display_name/description/parameter_summary；
说明由真实参数与可选中文标签/模板生成。原始 trial_id/parameters 是执行与恢复依据，展示编号只用于阅读。
旧快照也在查询时生成展示字段，不写回原快照。Web 在旧版节点上可直接显示真实参数摘要。

### Tune 指标中文标签

新搜索配置应提供 `experiment.tune.metric_labels`，将 `metrics` 中的原始目标名映射到简短中文，
例如 `metric_labels: {strict_accuracy: 严格准确率, mean_generation_seconds: 平均生成耗时（秒）}`。
标签不能为空、最长 30 字符，键必须是已声明的目标指标；标签仅用于展示，不改变上报键、排序、
算法或断点。Web 对旧记录的常用指标提供中文名，未知自定义指标显示“指标 N”，悬停查看原名；
列表、图表、选择器与详情统一展示，完整数值和原始键保留在可展开的原始指标中。

### 尝试时间与样本进度

`lab tune show --json` 的 trial 返回 `submitted_at`（平台首次记录该尝试的 UTC 时间）、
`execution_started_at`（拿到平台资源后实际开跑）、`finished_at`（结束），三者含义不同。
旧快照的 `started_at` 原本记录首次观察时间，查询时用作 `submitted_at` 的兼容回退，不当作实际开跑。
Web 按提交时间升序/降序排列；正在运行/暂停中的尝试独立展示，其他尝试分页，不重复列出。

trainable 每隔合适批次调用 `tune.report`，携带 `samples_completed`（累计处理样本数）；
旧模板的 `samples` 兼容同一含义。可同时报告 `total_samples` 覆盖本次尝试总数，
否则查询从实验配置快照的 `experiment.total_samples` 读取每次尝试计划。
这些计数作为 `progress` / `total_samples` / `progress_unit=samples` 返回；
未上报计数时为 null，Web 显示 —；不能用 `training_iteration` 或上报次数替代样本进度。
结束或 ASHA 提前停止不强制补到 100%。普通更新仍复用现有快照，不额外扫描大日志。

网页与其他客户端可用 `run show --json` 的 `management.actions` 获取当前操作能力，`scheduler` 表示节点调度器是否接受工作；操作执行时仍重新校验。继续只入队，调度器 OFF 时仍需显式 `lab start`。取消与清理应明确目标并确认；清理先预览磁盘占用，不得通过全局 `lab stop` 暂停单个实验。
