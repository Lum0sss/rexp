---
name: platform-operations
description: 使用 REXP 管理实验队列、环境、日志、断点恢复与评测。通过 SSH CLI 或原生 MCP 操作平台时读取。
---

# Platform Operations Skill（REXP 平台操作）

## 实验室共享节点（仅 HTTP 实验室分支）

先区分私人平台和实验室共享队列。实验室由 root 维护节点服务，成员通过自己的 SSH 账号直接使用顶层 `rexp` 命令连接本机 broker；不要套用下文私人根目录初始化/启动步骤，不重新 init 共享根目录，也不直接写共享 SQLite 或 research。

- 先 `rexp connect --socket <管理员提供的 socket>`、`rexp info`；信息缺失时向管理员确认，不读取或索取节点管理 token。
- `rexp env-add <name> --python <绝对解释器>` 返回 `u<UID>_<name>`，config.environment 使用返回名。只登记自己的环境，或使用管理员提供的共享环境。
- 代码上传到当前 OS 用户自己的目录，`rexp submit --project-dir ... --config ...`；源码快照自动打包为压缩 `tar.gz`（禁止 symlink 和 `.safetensors`/`.ckpt`/`.pth`/`.pt` 等模型权重文件，单文件上限 32 MiB、解压总上限 64 MiB）。多用户节点在成员首次提交实验时会自动在成员 Linux 家目录下创建（若已存在则直接复用）个人实验空间 `~/rexp/`（运行产物存放在 `~/rexp/runs/<project>/<version>/<run_id>/`，个人临时中转放在 `~/rexp/tmp/` 或公共 `PLATFORM_ROOT/tmp/`，严禁直接扔进用户 `~` 顶层目录；临时目录每 6 小时自动清理超过 7 天未修改的文件）。可通过 `rexp workspace` 查看当前个人实验空间路径与所在分区剩余磁盘；若检测到默认 `~/rexp` 所在分区剩余空间较小而服务器挂载有更大容量数据盘，Agent 应主动询问用户是否将个人实验空间切换到数据盘目录（`rexp workspace --path /data/<user>/rexp` 或由用户建立 `~/rexp` 顶层软链接），不得未经确认擅自猜测路径。
- `rexp runs --page N`、`rexp run show <id>`、`rexp logs <id>`（或 `rexp run logs <id>`）、`rexp results <id>` 查看自己的记录；`rexp run pause|resume|retry|cancel|clean <id>` 只操作自己的实验。`rexp run eval|analyze <id> --script <name>` 也验证归属。取消/清理需用户授权并确认目标，clean 仍只清空 checkpoints/artifacts。
- 普通 pause 保持暂停。若急需运行一个排队中的 GPU/NPU 实验，管理员在 Web 等待队列选中它，预览设备及需让位的实验后确认。让位实验保存检查点，待目标结束后按原优先级和入队顺序自动恢复排队。优先级、优先运行、Tune 让位策略、调度器启停和其他人的实验只能由 Web 管理员管理。管理员会话5分钟无操作/15分钟绝对到期，新登录会顶掉旧会话。
- Web 成员账号与节点安装 UUID + OS 用户名 + UID 由管理员绑定，owner 由内核身份确定，不能自报。Web停用账号会撤销网站会话和 MCP token，不等于关闭 Linux SSH 账号；系统账号由管理员另行管理。
- 中央 MCP 仅使用成员个人 token，提供节点登记和分页读取；登记后仍需管理员配置节点凭据、核验 OS 关联，不传 SSH 密码/私钥，不把节点 API token 交给 Agent。
- retry 使用最初受保护源码快照并保留 owner/priority；改过代码需从自己的工作目录重新提交。Web离线不会停止节点队列，但节点 API/broker 是运行必需组件，不应随意停止。节点管理员可在节点本机执行 `/opt/rexp-lab/runtime/bin/rexp api config|restart|upgrade [--root <新目录>]` 自动复用已保存的节点部署配置完成查看、重启、原地更新或迁移数据盘，无需重输启动参数。
- **Hub 宕机/不可达时的降级规则**：日常优先通过中央 Hub MCP（`rexp hub mcp`）操作多节点；若 Hub 不可达或超时，直接改用 SSH 连接目标算力节点，执行该节点本地的 `rexp` CLI（`rexp status` / `rexp runs` / `rexp submit` / `rexp logs` / `rexp run pause|resume|retry|cancel`）或通过 SSH 拉起节点本地 MCP（`ssh <user>@<node> rexp mcp`）。节点状态库、调度器与实验进程均在节点本地独立运行，降级操作与 Hub 看到的是同一份实时状态。

部署细节见实验室 HTTP 节点文档；这不是把共享目录 chmod 777 或给所有用户同一个 root SSH 账号。

## 首次部署与收尾补充（0.2.1）

- 独立环境安装后用同一根目录执行 `rexp init`，登记用户级命令。Linux/macOS 所有账户（包括 root）均使用 `~/.local/bin/rexp`；Windows 登记用户目录的 `rexp.cmd` 和用户 PATH。不覆盖无关同名程序。提示需要新终端时重新打开终端，或先使用返回的绝对入口。必须在新的普通 SSH 登录终端直接验收 `rexp version`、`rexp status`、`rexp doctor --json`，不手工添加 PATH 或 PLATFORM_ROOT，不能只验证插件绝对路径。
- `.platform/bootstrap` 是安装 uv 的引导环境，不是实验环境；其 uv 仍被使用时不要删除。
- CANN 工具包优先保留显式 `ASCEND_HOME_PATH` / `ASCEND_TOOLKIT_HOME`；否则识别 `/usr/local/Ascend/cann` 或 `ascend-toolkit/latest`，仅补充一套已存在安装的路径。Torch 首次导入失败应按原始库加载错误排查，不重复导入造成二次注册错误。
- 非登录 SSH 的硬件探测、实验环境探测与 runner 共用 Ascend 环境准备：仅补充已存在的标准安装路径，保留用户路径与设备 mask，不执行 shell profile、不重装驱动。硬件 JSON 的 `accelerator_probe_error` 表示探测失败；不能把失败当成没有设备或直接重装 torch。
- cancel 只是取消请求。用 `management.process_alive` 确认退出；退出后补记结束时间，Tune 未结束尝试投影为 CANCELLED，不再显示虚假运行状态。子进程活着时仍保留占用语义。
- 停止调度器会收尾处理已完成但尚未自动评测的任务，评测失败仍保留错误。日志使用节点时区并标明时区名称；JSON 仍保存 UTC。CPU-only Tune runtime 后端显示 cpu。
- 插件清单与安装版 skill 均需更新。`dependencyIndex` 可设置依赖镜像；REXP 本体仍从正式 PyPI 下载校验。安装支持 MCP progress，超时后检查实际状态再显式重试。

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
`rexp/cli`（rexp 命令）。业务逻辑集中在 `rexp.server.services`。

## 2. 关键概念

- **PLATFORM_ROOT**：平台根目录，所有数据从这里派生。`--root` 只用于 `rexp init`；
  其他命令按环境变量 `PLATFORM_ROOT` > 用户配置 `~/.rexp/config.yaml` 解析，
  不支持全局 `rexp --root`。
  用 `rexp doctor` 或 `rexp status` 确认当前根目录。
- **Node**：一台运行平台的机器，记录硬件与每日运行时间限制（如 23:00 前结束运行）。
- **Environment**：节点上注册的实验环境（conda env 或显式 python），实验用
  `environment:` 字段选择；省略 = `default`。缺依赖时 `rexp node env install-deps <name> [--research] --yes`。
- **Research Project / Version**：`research/<project>/<version>/`，含 experiment /
  evaluation / analysis / configs / tests / README.md。
- **Run**：一次具体运行，`runs/<project>/<version>/run_XXX/`；失败 retry 建新 run，不覆盖历史。
- **状态**：
  - 平台：OFF / IDLE / RUNNING / STOPPING / SCHEDULE_BLOCKED / ERROR
  - 实验：PENDING / WAITING_FOR_NODE / WAITING_FOR_RESOURCE / WAITING_FOR_SCHEDULE /
    RUNNING / PAUSING / PAUSED / RECOVERABLE / COMPLETED / FAILED / CANCELLED

## 3. 命令参考

运行方式：安装 `rexprun` 后执行 `rexp <命令>`。
正式安装源是 PyPI；包名为 rexprun，Python 导入为 rexp。旧 rexp-server 与 rexprun 不能同时保留在同一环境。迁移前停止实验和调度器、先下载校验新包，再卸载旧 rexp-server 并安装新包；保留原根目录，不重新 init。

### 初始化与状态

首次安装与初始化：先确认目标机器、平台安装环境和数据根目录。用户未指定的目录、
需要选择的初始化参数应先询问；用户明确授权“看着办”时才根据磁盘空间、现有目录与
用途自行选择，并告知实际位置。已有平台根目录优先保留，不在源码、cache 或临时目录下另起安装。
`rexp init` 会检测 Conda 与 uv：首次配置时两者都有优先 uv，只有一个则绑定该管理器。都没有时交互询问是否安装 uv/Conda；选择不安装则使用 Python venv。`--yes` 不擅自安装管理器，缺少管理器时使用 venv；Agent 应先询问用户，再通过 `--install-manager uv|conda` 明确表达安装授权，也可用 `--env-manager uv|conda|venv` 指定已安装的管理器。已绑定的管理器保留，除非显式切换。

Agent 提问时必须完整列出：**安装 uv（推荐）／安装 Conda／使用现有 Python venv、不安装管理器**。推荐顺序不能成为省略 Conda 的理由；仅在目标系统/架构确实不支持时说明限制。探测常见安装位置，不能只凭非登录 shell 的 `command -v` 就断言不存在。确认目录与选择后按插件清单安装，不反复遍历本机配置、技能或读取平台源码。

下载失败时先说明失败阶段、耗时和下一步，检查已有进程/环境后再重试。初始化的 pip/uv 网络默认超时 15 秒、重试一次，保留用户显式配置；这不是整个初始化过程的总时限。来源已确认不可达时，不重复发起长时间在线安装；可使用用户认可的依赖镜像，或控制端准备匹配远端 OS/架构/Python ABI 的官方 wheel。

离线 wheelhouse 同时设置 `UV_OFFLINE=true UV_FIND_LINKS=<目录>` 与 `PIP_NO_INDEX=1 PIP_FIND_LINKS=<目录>`，再执行原 init。`UV_NO_INDEX=1` 不能替代 `UV_OFFLINE=true`；`uv venv --seed` 也会获取种子包，所以集合需包含所选 Python 版本所需的 pip/setuptools/wheel 及 default 的 NumPy、PyYAML、pydantic、packaging 等完整依赖。已有 wheelhouse 时直接离线安装，不再发起在线安装试探；保留 SSH 长连接，不为初始化重启 MCP/Web。

平台复用现有独立运行环境；从系统 Python 或 Conda base 初始化时准备 `<根目录>/env/platform` 并安装平台，原全局 `rexp` 命令会转交给已配置的平台 Python。平台无需 PyTorch，不安装科研依赖。默认实验环境为 `<根目录>/env/default`，登记为 `default`，安装 NumPy、PyYAML、pydantic、packaging 等轻量分析/runner 依赖。已有 default 保留并检查解释器存在；不自动启动调度器。`--skip-default-env` 仅初始化存储，跳过全部环境准备。

其他实验环境用 `rexp node env create NAME --python 3.11 --description "中文用途及限制"` 创建、登记在 `<根目录>/env/NAME`；uv/Conda 可按版本创建，venv 需要已安装的 Python 可执行文件（可用 `--python /path/to/python`）。优先复用已有兼容环境；云镜像的 TorchNPU/CANN 环境也可用 `node env add --python` 登记，不重装驱动。Conda prefix 环境与 uv/venv 一样由平台记录绝对解释器路径；既有 Conda 命名环境继续支持 `--conda-env` 登记。`env/platform` 保留给平台，不能登记为普通实验环境。

环境设置失败保留数据根目录，修复原因后重跑相同 init。依赖下载失败但解释器已建好时可重试安装；解释器创建中断留下不完整目录时会提示先检查，不自动删除。首次初始化保存用户默认根目录；已有默认根目录时用 `--save-default` 显式切换。安装后分别检查插件内和不设置 PLATFORM_ROOT 的普通终端 `rexp doctor --json`，确认根目录、绑定管理器、平台解释器及 default 环境一致。

真正跑实验前读取 `rexp node env list --json`，Conda 节点还可查 `conda env list --json`，
先检查 default 或其他已登记环境是否满足项目依赖，不满足才选择或新建专用环境。优先复用合适环境；确需新建时
以实验的 Python/依赖要求为准，要求不清楚则询问用户，不能猜测 baseline 依赖。
登记后用 `rexp node env show <name> --refresh --json` 核对解释器与依赖，补中文介绍。
若不登记为 `default`，每个实验必须显式填写 `environment:`；不要依赖旧版默认回落到平台 Python。
最后执行插件内的 `rexp doctor --json`，并通过普通 SSH 调用同一 rexp 路径
（不额外设置 PLATFORM_ROOT）执行 `doctor --json`，确认二者根目录与环境一致。
首次初始化会保存默认根目录；已有默认根目录时，用 `--save-default` 明确切换。
仅环境变量临时切换根目录不改变已有默认根目录，不能把插件内成功当成普通终端也已配置成功。
`experiment_setup.status=needs_environment` 表示尚未登记环境，
应报告初始化未完成；`registered` 仅代表登记完成，不代表项目依赖已通过检查。
仅安装平台不自动启动调度器，也不自动创建测试实验。

- `rexp init [--root PATH] [--node-id ID] [--yes] [--save-default] [--env-manager auto|uv|conda|venv] [--install-manager uv|conda] [--skip-default-env]`：
  初始化或补全现有根目录，并默认准备独立的 default 环境。首次保存默认根目录；
  已有默认根目录且设置 PLATFORM_ROOT 时保留原默认，除非显式加 `--save-default`。
  平台运行无需 Git，Skill 与项目模板随安装包提供。
- `rexp doctor`：分别查看平台 Python、主机硬件和实验环境。平台 Python 无需 PyTorch；
  实验的 PyTorch/CUDA/NPU 能力看 `rexp node env list`。
- `rexp platform info [--json]`：平台事实（硬件/环境/CUDA/调度窗口）；
  `--json` 输出稳定 schema 的机器可读 JSON，供 Agent 设计实验前获取。
- `rexp start`：启动**实验调度器**，持续从队列分配任务；已注册服务时后台运行，否则需在持久会话中保持进程存活。
  上次进程异常退出时自动清理旧状态再启动。`rexp stop` 请求暂停运行中的实验再退出。
  `rexp submit` 只入队；提交后用 `rexp status` / `rexp queue` 确认调度器存活和任务状态。
  已有调度器运行时直接复用；OFF 时才启动，不为提交新任务重启正在管理实验的调度器。
  启动时自动恢复有有效断点的 PAUSED/RECOVERABLE 任务，重新入队并按当前资源分配 GPU；
  先等待旧 runner 进程组退出。无有效断点的暂停任务保留原状态并写明原因；
  FAILED/CANCELLED/COMPLETED 不自动重跑。自动续跑只针对启动时的存量，避免运行中反复恢复。
  原 GPU 编号是历史分配记录，恢复仍须通过当前环境、资源和每日时间限制检查。
- `rexp mcp`：本机原生 MCP stdio 入口；SSH MCP 插件经 SSH 执行 CLI，不要求启动它。
- 通用插件入口：先 `plugin-list`，再 `plugin-activate`（默认只检查版本/skill 目录），
  `plugin-skill` 读取 `platform-operations`；设计实验还要读取 `experiment-authoring`。
  调用时传 `plugin: "rexp"` 与当前 SSH `connectionName`。`plugin-run` 的 `args` 是
  不含 `rexp` 的参数数组，如 `["platform", "info", "--json"]`、`["runs", "--json"]`、
  `["run", "show", "run_001", "--json"]`。更新插件后重新获取对应版本的 skill。
- 私人插件 registry 位于 MCP 宿主机用户配置目录，按 `connections.<SSH别名>` 设置
  `platformRoot`、`rexpPath`、`platformPython`。这只是每台主机的路径配置，目标由 SSH MCP 选择。
  每条 rexp 命令显式带 `PLATFORM_ROOT`；上传/下载用 SSH MCP 原有 SFTP 工具。
  传输前先查询 `rexp platform info --json`，核对 platform_root 与预期固定根目录一致；
  通用插件不会自动替所有文件传输做这个业务检查。所有路径属于对应执行主机。
- `rexp status`：平台状态、当前根目录、实时节点硬件、run 状态数量汇总；若旧状态称 IDLE 但调度器进程已退出，显示 OFF。具体实验及进度用 `rexp runs`。
- `rexp version`：版本号。

### 模型与数据集

- 资产跨项目复用。登记前按 repo_id、版本、路径查重；description 写模型身份、规模、
  通用用途与限制，不只写某次实验的题数、run 编号或方案；具体用途写 experiment.description。
  旧说明不合适时用 model/dataset update NAME --description TEXT，只改元信息，不重下权重。
- 下载中的 Size 是已下载量（downloaded），来自现有进度快照；failed 保留部分占用，
  ready 才表示完整大小。总量未知时不编造百分比。
- 所有人类终端时间按 platform.yaml 的 timezone（默认 Asia/Shanghai）显示为
  YYYY-MM-DD HH:MM:SS，无 T、时区后缀；包括环境探测、checkpoint、嵌套下载历史及新实验日志。
  Web 按浏览器时区转换，旧日志不重写。Agent 用显式 --json 保留原始带偏移时间；
  model/dataset list/show/add/update/retry、project deps check/install 和 Tune 查询均支持。


- `rexp model list` / `rexp model show <name>`：列出 / 查看 `models_store/<name>`（manifest + 绝对路径）；
  列表显示 `status`，大小自动用 B/KiB/MiB/GiB，详情有原始 `size_bytes`。
- `rexp model add <name> --path <服务器本地目录>`：把本地模型目录复制进平台存储；
  `--repo-id <repo>` 默认走 **modelscope**（`--source huggingface` 可切换），命令等待下载完成；
  先在平台运行环境安装对应的下载 SDK。
- `rexp model update <name> --description ... --source ... --repo-id ...`：改元信息。
- `rexp model retry <name>`：同名重试失败的网络下载；前次错误保留在 `attempts[]`，不会覆盖 ready 资产。
- `rexp model remove <name> --yes`：删除模型资产（先确认，`--yes` 跳过）。
- `rexp dataset list/show/add/update/remove`：数据集同模型（存 `datasets_store/<name>`）。
- `rexp dataset retry <name>`：同名重试失败的数据集下载。
- 控制端可通过 Handfree SSH 分别执行 `rexp model ...` 或 `rexp dataset ...`；本机 MCP 提供
  `models/get_model/add_model/update_model/remove_model` 与 datasets 同名工具。
- 实验引用：`platform_facts` 的 `models[]` / `datasets[]` 带绝对 `path`，实验代码用该路径
  加载即可，不要写死 AutoModel 下载到系统缓存；`--repo-id` 下载优先 modelscope。
- `rexp model/dataset add --repo-id` 与本机 MCP 添加工具会等待下载完成并返回
  `status=ready` 或 `status=failed`；失败的 CLI 命令以非零状态退出，原因见
  `download.error`。通过 SSH 执行时要留足命令超时时间。
- 下载长时间无进展会自动 failed（默认 120s 停滞检测）；huggingface.co 不通时服务端
  自动回退 hf-mirror，也可 `--source modelscope`（先 `pip install modelscope`）。

### 节点与环境

实验环境使用初始化绑定的 **uv / Conda / venv** 管理器，先读取 `rexp doctor --json` 的 `environment_manager` 和 `managed_env_directory`。切换 baseline 不等于必须创建环境，先按以下顺序判断：

1. 读取 `rexp node env list --json` 或 `rexp platform info --json` 的 `environments[]`，
   根据 `description`（中文用途/适用场景/已知限制）、Python、PyTorch/CUDA 和
   `key_packages`（实际安装版本摘要）筛选候选环境。
2. 需要更多依赖版本时用 `rexp node env show <name> --json` 查看完整 `packages`；
   刚装过依赖、信息未知或怀疑缓存过时时加 `--refresh`，等待重新探测。
   没写介绍或探测失败不等于环境不可复用，不要因此直接新建环境。
   继承环境的同名包按解释器搜索顺序取优先版本；以实时探测为准，不照抄旧介绍里的版本。
3. 使用项目 `requirements.txt` 执行
   `rexp project deps check <project> <version> --environment <候选名>` 检查真实版本约束，
   并核对 Python/CUDA、项目文档要求及必要的最小 smoke。介绍相似或 PyTorch 版本相同不能保证兼容。
   无 requirements 时按项目实际依赖核对，不能把缺少要求当成兼容通过。
4. 有兼容环境就复用；只有现有环境不兼容且需要隔离时才创建。
   同时查 `conda env list --json`，有合适但未登记的环境时补登记即可。
   不改动其他实验依赖来强行复用，也不修改正在运行实验的环境。

例如（名称与 Python 版本按实际依赖选择）：

```text
rexp node env create <环境名> --python <版本或解释器路径> --description <中文用途、适用场景及已知限制>
rexp node env list
```

通过统一 create 接口创建的环境集中在根目录 `env/NAME`；不要在 cache、tmp、项目源码中散放环境。
uv/Conda 支持按版本准备 Python；venv 使用已经安装的 Python，不自行下载 Python。
已有兼容环境用 `node env add --python` 或 `--conda-env` 登记即可，不强制迁移。
绑定管理器失效时先排查 `doctor` 中的路径，再经用户授权用 init 显式切换；不偷偷改环境。

实验配置的 `environment:` 填平台注册名；依赖安装按下文 `project deps` 流程进行，
不要向平台 base 安装实验依赖或修改仍在运行实验的环境。
用户明确指定其他管理方式或存放位置时遵从用户。

- `rexp node info`：本机硬件（GPU/显存/CPU/内存/驱动），不表示实验环境的 PyTorch/CUDA。
- `rexp node schedule-set [--enabled|--disabled] [--latest-run-time HH:MM]
  [--timezone TZ] [--pause-before-minutes N]`：查看/设置**每日运行时间限制**，无参数只查看。
  `enabled` 只控制这项时间限制；`latest_run_time` 是每天的截止时刻（如 23:00），
  不是上次实验执行时间。未启用限制时可全天调度，实验调度器是否运行用 `rexp status` 查看；
  启停用 `rexp start` / `rexp stop`。
  节点 ID 在初始化时由 `rexp init --node-id` 指定，不能通过调整时间窗来改名。
- `rexp node gpu-limit --max-per-run 1`：限制一个 run 最多使用 1 张 GPU；不同 run 仍可各用一张卡。无参数查看，`--unlimited` 解除限制。
- `rexp node env create <name> --description TEXT [--python VERSION_OR_PATH]`：按绑定管理器在根目录 env/ 中创建并登记环境。
- `rexp node env add <name> --conda-env <env>` 或
  `rexp node env add <name> --python <path>`（均可加 `--description TEXT`）：只注册已有环境，不创建环境。
  Conda 命名环境可用 `--conda-env`；uv/venv 或已有镜像环境使用 `--python`。
- `rexp node env list [--json]`：列出介绍、Python/PyTorch/CUDA 与主要包版本摘要、探测时间/错误。
- `rexp node env show <name> [--json] [--refresh]`：环境介绍和完整包版本；`--refresh` 等待实时探测。
- `rexp node env update <name> --description TEXT`：只补充/修改介绍，保留解释器和探测缓存。
  登记环境时 Agent 必须写简短中文介绍，例如“文本模型推理与评测；兼容标准 attention；不支持 flash-attn”。
  只记录已确认用途和限制，不凭环境名猜测 baseline 兼容性。版本由平台自动采集，无需手动维护版本清单。
  复用环境并验证新场景后可补充介绍；旧环境无介绍显示 `—`。
  同名重新登记会清除探测缓存，相同绑定未传介绍时保留旧介绍；修改介绍应使用 `update`。
- `rexp node env remove <name>`：删除平台中的环境注册，不删除 Conda 环境本身。
- `rexp node env install-deps <name> [--research] --yes`：给环境装平台核心依赖（+科研依赖）；
  成功后旧探测缓存会清除，用 `rexp node env list` 复查。

### 项目与提交

- `rexp project create <project> --version <v> [--template default|dlm_kv_staleness]`：
  创建项目骨架。
- `rexp project list`：列出平台中的项目和版本。
- `rexp project deps check <project> <version> --environment <name>`：检查项目
  `requirements.txt` 在已注册实验环境中的缺包和版本冲突；返回解释器、SHA-256 和受影响 run。
- `rexp project deps install <project> <version> --environment <name> --sha256 <check返回值> --yes`：
  显式安装检查过的依赖；调度器必须已停止，目标不能是平台 Python。结果记在
  `PLATFORM_ROOT/.platform/dependency-installs/`。Handfree 可通过普通 SSH 命令调用。
- `rexp submit <project> <version> --config <yaml>`：校验并提交实验，生成新 run（PENDING）。
  每份新配置必须含 `experiment.description`（默认用简体中文简述目的、信号和设置）及
  `experiment.total_samples`（正整数，预计样本数）；缺失时提交失败。
  Agent 提交前检查说明语言：用户未指定其他语言时，将已有英文说明依据实际配置改成
  简短中文，关键差异写在开头，必要的模型名和技术缩写可保留英文；不要用实验名或参数串
  代替说明。终端、Web 和完成/故障通知会直接使用这段文字。
  注意：先 `project create`。省略 `environment:` 且未注册 `default` 时会提示该 run 将使用平台 Python；
  GPU 实验应显式选择已注册的环境。项目、版本名必须是单个目录名，
  不能包含路径分隔符；项目文件上传不得越出项目目录。
- `rexp queue`：排队中的实验；调度器未运行时会提示队列无法自行启动。
- `rexp runs [--project X] [--status S] [--limit N|-n N] [--all] [--json]`：终端默认显示最近 30 条，
  `--limit N` 指定条数，`--all` 显示全部；先筛选再取最近记录，按提交时间从新到旧展示（最新在前，同一秒提交时后提交的在前）。
  `--all` 与 `--limit` 不能同时使用。`--json` 默认保留完整历史，显式 `--limit N` 时限制条数。
  紧凑列表显示任务号、实验说明预览（最多约 28 列宽，超出省略）、分配的 GPU 编号、状态、“已处理/预计总样本数”和提交时间；缺失值显示 `—`。项目、实验名、环境及完整说明用 `rexp run show` 查看；`--json` 同时提供原始时间和按平台时区转换的 `submitted_display`。

### 运行管理

- `rexp run show <run_id>`：run 详情、实验说明、预计总样本数与剩余数、分配的 GPU 编号、评测登记状态以及日志和产物目录。
  人类命令显示的时间按 `configs/platform.yaml` 的时区转换，格式为 `YYYY-MM-DD HH:MM:SS`；数据库与机器可读记录仍保留 UTC。
- `rexp run logs <run_id> [--lines N]`：查看实验日志末尾（默认 50 行，最多 1000 行）。
- `rexp run pause <run_id> [--json]`：仅请求单个 RUNNING 实验协作暂停，不停止调度器、不强杀进程。返回 PAUSING 仅表示已请求；须等脚本响应安全边界、保存有效 checkpoint 后变为 PAUSED。脚本不响应时会继续运行，正常完成也可能先发生。重复请求 PAUSING 是幂等的。
- `rexp run resume <run_id> [--json]`：手动续跑 PAUSED / RECOVERABLE 的 run，校验有效 checkpoint 后入队；
  适用于调度器已运行时主动恢复任务。重启用 `rexp start` 即可自动接续，无需逐个 resume。
- 进度使用 `ctx.report_progress(...)`，checkpoint 频率由实验设计按保存开销与重算成本决定；
  不要求每条样本保存，计时实验须把保存 I/O 排除在被测区间外。暂停时需脚本在安全边界保存状态。
- `rexp run cancel <run_id>`：取消（PENDING/WAITING/RUNNING/PAUSING；已完成的不允许）。
- `rexp run retry <run_id> [--config yaml]`：以新 run 重试（旧 run 保留；换配置时
  environment/target/resources 会从新配置同步）。
- `rexp run eval <run_id> [--evaluator NAME]`：在该 run 记录的实验 Python 中跑评测，
  写 `evaluation/metrics.json`，日志在同一 run 的 `logs/`。
- `rexp run analyze <run_id> [--script NAME]`：在同一实验 Python 中跑分析，写 `analysis/`。
- `rexp run clean <run_id> [--yes] [--json]`：固定清空 `checkpoints/` 与 `artifacts/` 的内容，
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
python -m pip install rexprun
rexp init --root /srv/rexp --yes
rexp node env add default --conda-env llm-platform --description "主要文本实验环境；按项目依赖检查兼容性"
rexp node env install-deps default --research --yes
rexp project create my_idea --version v1
rexp submit my_idea v1 --config /srv/rexp/research/my_idea/v1/configs/smoke.yaml
rexp start            # 已注册服务时后台运行，否则前台；用 status/queue 查看
```

### Agent 设计实验前

```bash
rexp platform info --json
```

把返回的 GPU/显存/环境/CUDA/调度窗口事实交给实验设计 Skill；
环境变化无需改 Skill，事实每次实时获取。

### 断电/异常恢复

```bash
rexp start            # 自动检查有效断点并接续暂停/可恢复任务
# 另一个终端检查恢复结果；需要更多历史时加 --all
rexp runs
rexp queue
```

### 实验失败后重试

```bash
rexp run show <run_id>          # 看 error_message
rexp run retry <run_id>         # 建 run_XXX 新 run
```

### 23:00 自动暂停

每日运行时间限制开启且到暂停时间后，支持断点的运行中实验响应请求后 PAUSED。次日：

```bash
rexp start            # 自动续跑；当前窗口不允许运行时仍会等待
```

## 5. 排障

- `No such command`：用 `rexp --help` 查看顶层命令，再用 `rexp project --help`
  或 `rexp run --help` 查看对应子命令。
- `Config not found`：报错会显示当前根目录与可用配置；先确认 `rexp init` 的根目录，
  再确认 `project create` 已执行。
- `WAITING_FOR_RESOURCE`：看 wait_reason——环境未注册 → `node env add`；
  显存/CUDA 不足 → 换 GPU 环境或改资源声明；GPU 被其他 run 预留 → 等待其进程退出。
  一张 GPU 默认独占；多卡主机可让不同 run 分别运行。`min_vram_gb` 按每张卡计算，
  CPU/RAM 也会扣除已有 run 的预留量。推理 COMPLETED 不等于评测通过；
  `evaluation: recorded` 仅代表结果已登记，后续项目门槛应显式核对指标。
  若 run 没有默认 analysis，先读命令列出的可用脚本，并核对与该 run 配置快照是否匹配，
  再显式使用 `rexp run analyze <run_id> --script <name>`。
- `WAITING_FOR_SCHEDULE`：超过 `latest_run_time`，改 schedule 或等窗口开放。
- 实验 FAILED：先 `rexp run show <run_id>` 看 error_message 和路径，再 `rexp run logs <run_id>`
  查看 experiment.log 的日志尾部，必要时增大 --lines 并按 run 路径读完整 experiment.log / runner.err；若报错来自科学子进程，继续读其 science.log 等完整日志。
  先区分同目录导入/模块定位、配置与资产、环境依赖、资源不足、实验算法或业务断言错误。
  同目录模块找不到先核对文件上传与导入约定；配置、校准与算法问题应修实验代码，不能一律补依赖。
  只有确认依赖缺失/版本不兼容才检查所选实验环境并按项目 requirements 处理；
  `node env install-deps` 仅是通用预设，不能修复任意实验错误。修正并验证后才 retry，旧 run 保留。
  子进程失败应由实验入口上报具体异常摘要与日志绝对路径，同时保留完整日志（见默认模板辅助模块）。
- `rexp project deps check` 只核对声明依赖与环境版本，不执行 experiment.py、setup 或短测；
  检查通过不代表入口能导入或实验能运行。提交也不会自动加载大模型。
- 环境缺 torch/CUDA：`node env list` 看探测结果；换 cu12x+ 的环境。
- 根目录不一致：确认插件 `platformRoot` 与被控端初始化目录一致，
  再用 `rexp platform info --json` 核对；不要向未知目录上传实验。

## 6. 边界与禁止

- 不自动管理实验室 SSH/GPU；仅在用户开启 autostart 后注册开机运行；不迁移 target_node 指定的实验。
- 不手动改 `runs/` 下的文件；不把运行产物写进 research/ 或仓库根目录。
- 平台没有的能力优先用 Plugin / 项目内扩展，改 Core 必须遵守 `AGENTS.md` 的同步规则。


## 通用插件接入与结构化查询（2026-10-16）

- CLI 帮助与程序提示统一英文；实验说明、环境介绍和本 skill 保持中文。
- `rexp skills list --json` 获取当前安装版本的 skill 目录（name / description / sha256）；
  `rexp skills show platform-operations --json` 获取正文、版本和哈希；省略 `--json` 为原文。
  无需 `rexp init`，不读取数据根目录里的旧副本。
- 原生 MCP 保留 `skills()` 全文接口，新增 `skill_catalog()` / `read_skill(name)`，
  与 CLI 使用同一份随包发布的 skill。SSH MCP 可直接执行 CLI，并用 SFTP 上传文件；
  不要求启用远端 `rexp mcp`，也不会自动安装全局客户端 skill。
- 每次连接选 SSH MCP 当前目标别名；为每台主机保留独立 `platformRoot` / `rexpPath`。
  这些路径属于执行命令的主机，不是 Agent 电脑上的路径。
- `rexp status --json`、`rexp queue --json`、`rexp run show ID --json`、
  `rexp run logs ID --lines 50 --json` 提供结构化查询。原有 `rexp runs --json`
  schema_version=1 和默认完整历史保持兼容，终端列表仍默认最近 30 条。
- submit 只入队并报告调度器进程状态，不主动启动它。调度器不接收任务时，
  运行 `rexp start`（未注册服务时需持久会话）。插件退出或读取 skill 不应关闭调度器。
- cancel 返回 `cancellation.process_alive`；CANCELLED 是任务记录状态，不保证旧进程已退出。
  `rexp stop` 请求脚本在安全边界保存/暂停；超时可能终止 runner，最近断点之后的工作可能丢失。
- run show 新增最近有效断点的保存时间/进度、与当前进度的差值、可否恢复及原因。
  无断点明确显示 none；`ctx.report_progress()` 不会隐式保存 checkpoint。
- queue 优先显示描述、状态、申请资源和等待原因，描述过长截断。
- 环境 remove/rebind 被未完成任务引用时拒绝执行，避免排队/暂停任务换错环境。
  更新 description 不受此限制。remove 仅删除登记，不删除 Conda 环境文件。
- `rexp node env install-deps NAME [--research] --yes` 必须确认，且和 project deps install
  共用环境修改保护：停止调度器、无活动任务、目标不是平台 Python。
  `--research` 是通用预设；项目具体依赖版本优先走 `project deps check/install`。
  已取消但进程仍活着的任务也会阻止改包；同一解释器的已登记别名一并检查。
- 原生 MCP 补充 `status`、`logs`、`env_show(refresh)`、`env_update`、`env_remove`、
  `env_install_dependencies(confirm)`、`node_schedule`、`node_gpu_limit`、`list_runs(limit)`。
  调度器仍由 CLI 持久进程管理，不把前台循环包装成普通阻塞 MCP 工具。
- 删除无效的 `project create --domain`；实验 YAML 的 domain 字段仍可保留。
- `model/dataset update` 只更新元信息，不重新下载资产。`upload_project.local_dir` 与
  `submit.config_path` 均属于原生 MCP 服务所在主机；跨机器先用通信层传文件。


## 昇腾 NPU 节点（普通实验已通过 A3 真卡验证）

- `rexp doctor` / `rexp platform info --json`：`node.accelerator_backend=npu` 时按 NPU 判断，
  `gpu_devices[].index` 是运行时逻辑编号；`card_id` / `chip_id` 是 npu-smi 板卡/芯片编号。
  不用物理板卡号替代逻辑编号。拓扑无法识别时不猜编号；先检查 `npu-smi info -m`。
- 实验环境看 `npu_available`、`npu_device_count`、`torch_npu` 和 `npu_error`。
  昇腾环境 CUDA 不可用正常；平台 Python 无需装 torch/torch_npu。
  登记后用 `rexp node env show <name> --refresh` 检查目标实验解释器。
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

- 普通 `rexp submit` 提交带 `experiment.tune` 的配置，排队/取消/暂停/恢复仍用既有 run 命令。
- `rexp project create search_demo --template ray_tune`：生成 CPU 示例及 trainable/config。
- `rexp tune list [--json]`：参数搜索列表。
- `rexp tune show run_XXX [--json]`：trial 参数、指标、失败信息与 Pareto 候选。
- 原生 MCP 对应 `parameter_searches()` / `parameter_search(run_id)`；SSH-MCP 继续通过
  `plugin-run` 调 `args=["tune","list","--json"]` 或 `["tune","show",run_id,"--json"]`。
  不需要在 SSH-MCP 添加专用 Ray 工具。

Ray 仅需装入所选实验环境（`rexprun[tune]`），查询端与平台 Python 无须安装。
一个搜索在 `rexp runs` 中只占一个父 run；trial 用 SQLite 资源租约进入统一调度，不产生独立 run。
父 run 不占整池资源；每个 trial 由平台分配空闲卡，进程退出前不释放租约。
双卡各跑一个单卡 trial：resources.gpu_count=2，tune.gpus_per_trial=1，max_concurrent_trials=2。
`rexp node gpu-limit --max-per-run 1` 对参数搜索约束每个 trial，而非整个父资源池。
支持 CPU / CUDA / NPU 搜索；NPU 使用平台租约分配逻辑设备，Ray 不直接占用加速器资源。

父 run 的 `total_samples` 兼容字段存储计划 trial 上限，`progress_unit=trials`；原始配置
`experiment.total_samples` 仍指每个 trial 的样本计划。普通 run 的进度仍是 samples。
结束计数包含成功与失败 trial，ASHA 提前停止也属于已结束；不能把父 run 的 100% 理解为每个候选均完成全量训练。
时间预算可能导致少于计划 trial 就结束。

`rexp stop` 请求 Ray 合作中断并保存搜索状态，仍受平台的退出超时限制；停止不是瞬时完成。
`rexp start` 按已有启动恢复规则续跑，`rexp run resume` 只恢复 PAUSED/RECOVERABLE。
模型计算能否续跑取决于 trainable 的 Ray checkpoint。`retry` 新建一轮搜索，不续用旧 trial。
`rexp run clean` 清空 Ray 状态与收集数据，保留 metadata/tune.json 中的轻量摘要；清理后无法恢复。
不在用户实验进行时更新远端包或重启调度器。

列表读取独立的 `metadata/tune-summary.json`，不加载 trial 历史；详情读取 tune.json。
每个 trial 历史最多 128 点；有限搜索按计划预算收紧至约 20000 点。持续搜索按已生成数量收紧后续历史，最终指标和 trial 记录随搜索增长。

普通实验优先级为 0；`tune.yield_to_normal` 默认 false。开启后等待中的 trial 优先级为 1，
关闭后为 0（数字越小越优先），同级按实际入队顺序。只影响下一次派发，不杀掉运行中的 trial。
平台跳过暂时缺少资源/指定 GPU 不空闲的任务，不让队首阻塞后续可运行任务。
普通实验占用一张卡时，搜索仍可填充另一张空闲卡；不必等所有卡一起释放。
`resources.gpu_ids: [0]` 可将普通实验限定在指定物理卡；搜索可用 `[0, 1]` 限制可选卡池，不写则自动分配。

```sh
rexp tune policy run_XXX --yield-to-normal       # 优先级 1，让位普通实验
rexp tune policy run_XXX --no-yield-to-normal    # 优先级 0，同级 FIFO
rexp tune policy run_XXX --yield-to-normal --json
```

设置持久化到平台 SQLite，恢复后保留；原生 MCP 用 `parameter_search_policy(run_id, yield_to_normal)`。
SSH-MCP 用 `plugin-run` 的同名 CLI 参数，不需要专用 SSH 工具。Web 搜索详情提供同一开关。
`rexp tune show` / Web trial 列表默认按配置目标效果排序（max 降序、min 升序，缺失值靠后）；
多目标先展示已完成的 Pareto 候选，再按配置的指标顺序排序。Web 还可选择单指标排序。
`rexp queue --json` 增加独立 trials 数组（含 priority/queue_order/wait_reason），不把 trial 混进 runs。

## 历史记录与研究方向

`rexp runs --search "关键词" [--topic "研究方向"] [--stage smoke|small|full|analysis|search]`
支持检索描述、运行编号、项目、研究方向和研究问题，多词同时匹配；筛选在最近 N 条截取前执行。
`--json` 保留全部匹配历史，终端仍默认最近 30 条；`--limit` 可限制数量。
分类来自提交时的可选 `research_topic/study/stage`，不会按项目名推测历史结论或自动迁移旧目录。
设计实验前检索旧记录，优先复用适合的项目；一个想法不应自动对应一个新项目。

`rexp tune show <run_id> --json` 的 trials 增加 number/display_name/description/parameter_summary；
说明由真实参数与可选中文标签/模板生成。原始 trial_id/parameters 是执行与恢复依据，展示编号只用于阅读。
旧快照也在查询时生成展示字段，不写回原快照。Web 在旧版节点上可直接显示真实参数摘要。

### Tune 指标中文标签

新搜索配置应提供 `experiment.tune.metric_labels`，将 `metrics` 中的原始目标名映射到简短中文，
例如 `metric_labels: {strict_accuracy: 严格准确率, mean_generation_seconds: 平均生成耗时（秒）}`。
标签不能为空、最长 30 字符，键必须是已声明的目标指标；标签仅用于展示，不改变上报键、排序、
算法或断点。Web 对旧记录的常用指标提供中文名，未知自定义指标显示“指标 N”，悬停查看原名；
列表、图表、选择器与详情统一展示，完整数值和原始键保留在可展开的原始指标中。

### 尝试时间与样本进度

`rexp tune show --json` 的 trial 返回 `submitted_at`（平台首次记录该尝试的 UTC 时间）、
`execution_started_at`（拿到平台资源后实际开跑）、`finished_at`（结束），三者含义不同。
旧快照的 `started_at` 原本记录首次观察时间，查询时用作 `submitted_at` 的兼容回退，不当作实际开跑。
Web 按提交时间升序/降序排列；正在运行/暂停中的尝试独立展示，其他尝试分页，不重复列出。

trainable 每隔合适批次调用 `tune.report`，携带 `samples_completed`（累计处理样本数）；
旧模板的 `samples` 兼容同一含义。可同时报告 `total_samples` 覆盖本次尝试总数，
否则查询从实验配置快照的 `experiment.total_samples` 读取每次尝试计划。
这些计数作为 `progress` / `total_samples` / `progress_unit=samples` 返回；
未上报计数时为 null，Web 显示 —；不能用 `training_iteration` 或上报次数替代样本进度。
结束或 ASHA 提前停止不强制补到 100%。普通更新仍复用现有快照，不额外扫描大日志。

网页与其他客户端可用 `run show --json` 的 `management.actions` 获取当前操作能力，`scheduler` 表示节点调度器是否接受工作；操作执行时仍重新校验。继续只入队，调度器 OFF 时仍需显式 `rexp start`。取消与清理应明确目标并确认；清理先预览磁盘占用，不得通过全局 `rexp stop` 暂停单个实验。


硬件类型显示：`rexp runs` 的设备列、`rexp run show` 的分配设备和 `rexp node info` 的硬件属性随节点显示 GPU 或 NPU。JSON 字段继续使用 `gpu_*` / `allocated_gpu_ids`，在昇腾节点代表逻辑 NPU，不能据此判断是 NVIDIA。`rexp node gpu-limit` 保留命令名称，提示按实际设备类型显示。资源统计在 Linux 容器内遵循 cgroup CPU/内存限额。普通 NPU 实验已经支持，Ray Tune 支持通过平台租约运行 NPU 尝试；实验代码本身仍需兼容 TorchNPU。

昇腾卡数区分物理板卡（`card_id`）与运行时逻辑设备（`index`）：A3 实例的 1 张物理卡可能对应 2 个逻辑设备，每个 64 GiB HBM。配置 `gpu_count` 按逻辑设备申请；显示物理卡数不得直接使用此值。系统 RAM 与 HBM 分别统计。


### Ray Tune 的昇腾设备约定（0.1.68）

`resources.accelerator_backend: npu` 指定昇腾，`resources.gpu_count` 是搜索池逻辑设备数，
`tune.gpus_per_trial` 是每个尝试的逻辑 NPU 数；名称保留兼容。A3 的 1 张物理卡可能提供两个逻辑设备。
`rexp project create npu_search --template ray_tune_npu` 提供真实 NPU 运算与梯度校验示例，实验环境需有兼容的 TorchNPU/CANN 和 `rexprun[tune]`。
控制器不预占卡；trial 在用户模块导入前领取租约，按 `ASCEND_RT_VISIBLE_DEVICES` 隔离，使用本进程可见的 `npu:0`，不写物理卡号。
不得覆盖容器 `ASCEND_VISIBLE_DEVICES`。控制器保留宿主允许的范围，禁用 Ray 对 NPU mask 的自动覆盖；私有 Ray runtime 的 GPU/NPU 资源均为 0，实际卡归平台队列管理，不使用 `ray.get_gpu_ids()` 判断分配。
`config['_rexp']` 提供 `accelerator_backend` 与 `allocated_device_ids`；轻量 runtime 快照的 `visible_devices` 随后端记录对应 mask。
CPU/CUDA/NPU 共用优先级、动态让位、资源释放与暂停恢复；不抢占正在执行的尝试。模型续算必须保存原生 Ray checkpoint，频率按计算代价决定。
`tune list --json` 的 `accelerator_backends` 列出当前插件支持的后端，网页用它判断 NPU 搜索能力；旧节点不因网页升级而被误认为已支持。


### 平台升级与解释器（0.2.0）

初始化若创建了专用平台运行环境，全局 rexp 会转交给该环境。升级时读取 `doctor --json`
的 `environment_manager.runtime_python`，使用这个 Python 执行 `-m pip install --upgrade rexprun`，
避免只更新最初用于引导安装的系统/base Python。无需重新 init，也不重建实验环境。
### 按需读取参数搜索

Web/Agent 查看大搜索时，先 `rexp tune show RUN --summary --json` 读取元数据，
再 `rexp tune trials RUN --page 1 --page-size 50 --sort default --json`。页码从 1 开始，
每页 1–100 条；排序、关键词、状态筛选均在服务器对全量快照处理后分页。
`--sort time:newest|time:oldest|metric:KEY`、`--status TERMINATED|ERROR|PAUSED|pareto`、
`--query TEXT` 可组合。默认列表排除运行中的尝试；用 `--active` 单独读取并刷新。
列表不含完整参数或历史；点击后 `rexp tune trial RUN TRIAL_ID --json` 才读取单次详情。
图表用 `rexp tune charts RUN --metric KEY --json`：直方图、累计最优来自全部成功结果；
曲线至多 350 点、参数图至多 320 组抽样，不传全部尝试的完整历史。
普通 `tune show --json` 保留全量导出兼容性，不用于网页轮询。浏览器按节点、run、
页码和筛选缓存；运行状态单独刷新，管理操作后失效缓存。查询不修改快照或调度器。


## 共享服务器：限制可用算力卡

先与用户确认归其使用的卡，不能从“显卡当前空闲”推断使用权限。配置按平台根目录保存，普通实验与 Ray Tune 尝试共用：

```bash
rexp node devices --allow 0 --allow 1 --allow 2 --allow 3
rexp node devices --json
rexp node devices --none  # 不再分配算力卡，CPU 实验仍可运行
rexp node devices --all   # 明确允许全部可见卡，包括后来新增的卡
```

`--allow` 可重复传当前卡号或完整驱动 UUID。卡号只在设置时解析一次，`configs/nodes.yaml` 实际保存 `allowed_device_uuids`。之后调度时按 UUID 匹配；掉卡则减少可用卡，绝不把占据其旧编号的另一张卡补进来。原卡恢复后授权仍有效。已授权但暂时缺失的 UUID 可以保留或移除。无参数只查看，不改设置。旧平台根目录默认保持此前的“全部可见设备”行为，需主动选定范围。

修改只影响后续分配，不会强停已有任务。旧运行任务若没有记录 UUID，新限制下的 GPU 分配会等待其结束。搜索的总卡数是上限，只要单次尝试放得下，就能在较小的授权卡池继续运行。`resources.gpu_ids` 是基于当前卡号的额外约束，不能突破节点卡池；自动分配时不要指定它，也不要用它代替持久的 UUID 授权。

此设置只约束当前平台根目录，不修改驱动、系统权限、其他用户进程，也不能阻止别人使用同一张卡。当前昇腾探针没有返回经验证的稳定 UUID，所以不能用 NPU 逻辑编号设置持久授权；继续支持全部可见设备或 `--none`，不能承诺 NPU 掉卡重编号后的单卡绑定。网页资源详情页通过同一 SSH `plugin-run` 调用此接口，旧版节点会提示升级。


## 调度器开机自启动（Linux systemd）

`rexp autostart --json` 查询当前根目录的注册状态；`--enable` 开启，`--disable` 关闭。
安装和 init 不默认注册；用户要求开机自动调度时，初始化完成后执行 `rexp autostart --enable`。
开启时立即启动尚未运行的调度器；已有调度器则复用，不创建第二个。
非 root 使用 systemd 用户服务并启用 linger，确保未登录 SSH 也能开机运行。权限不足时报告实际错误，
按提示请用户执行 `sudo loginctl enable-linger <用户名>` 后再试，不能将仅登录后启动误报为开机就绪。
`boot_ready=true` 表示开机条件已配置，`active` 只代表托管服务是否运行；已有前台调度器仍可单独运行。
macOS、Windows 或无 systemd 的主机返回 supported=false，仍可手动 `rexp start`。

已注册服务时 `rexp start` 后台启动服务；`rexp stop` 优雅暂停当前实验并停止服务，不改变开机开关。
`rexp autostart --disable` 仅关闭下次开机启动，不停止当前实验。服务日志为 `<根目录>/.platform/scheduler.log`。
服务启动仅恢复因调度器停止/节点中断的有有效断点的任务，用户主动暂停的保持暂停。
没有有效断点不得声称可以自动恢复，不会静默从零重跑。
未注册服务时 `rexp start` 保留原来的前台行为（恢复有有效断点的暂停/可恢复任务）；
`--foreground --resume-interrupted` 可前台运行但仅恢复被中断的任务。
不要为了验证自启动擅自重启用户的服务器。


搜索父任务 RUNNING 与尝试正在执行分开理解：搜索控制器可能存活，但所有尝试均在等资源。
使用 `tune show RUN --summary --json` 查看 counts.RUNNING、waiting_trials，
结合 `tune trials RUN --status PENDING --json` 的 wait_reason 与实际卡进程定位占用者。
不同搜索共用节点队列；不要因当前搜索运行数为 0 就重复提交、暂停别的搜索或重启调度器。


## 摩尔线程 MUSA 节点

整卡 Linux 节点通过 `mthreads-gmi -q --json` 探测，`accelerator_backend: musa`；设备继续显示为 GPU。平台不导入 torch_musa 进行硬件监测，不安装或替换驱动、SDK、PyTorch。实验环境须有兼容的 torch 与 torch_musa，可复用镜像自带解释器：

```sh
rexp node env add musa --python /path/to/python --description "摩尔线程 MUSA 训练与推理环境；版本见探测信息"
rexp node env show musa --refresh
rexp project create musa_check --template musa_smoke
rexp project create musa_search --template ray_tune_musa
```

实验配置 `resources.accelerator_backend: musa` 与 `gpu_count` 指定后端和卡数。实验内先导入 torch_musa，再用 `torch.musa` / `musa:0`，不得静默回退 CPU。CUDA 生态依赖不会自动转换；按厂商兼容表选择依赖。

平台保存驱动 UUID 作为授权/分配身份，调度时刷新当前编号；MUSA_VISIBLE_DEVICES 只写数字编号，空任务用 -1。当前驱动会忽略无效字符串和 UUID，因此不要自行填写这些值；非法继承掩码按无授权处理。MTHREADS_VISIBLE_DEVICES 属于容器范围，平台不改写。每个 Ray 尝试获得平台租约后才导入用户代码；Ray 不分配 GPU。支持原有让位、暂停/继续、按页查询和清理。缺少环境能力或设备身份时等待并说明原因。当前支持整卡，不自动猜测 MPC 分区或异构混合节点的映射。

## 用户级安装与跨管理端复用

同一远端 SSH 用户的安装登记位于 `~/.rexp/config.yaml`，包含 `platform_root`、`node_id`、
`runtime_python` 和 `command_entry`。新管理设备先通过 SSH-MCP 的只读发现关联这份登记，
不依据控制端是否安装过或非交互 SSH 的 PATH 判断是否需要重装。旧登记仅有根目录时，
继续读取该根目录的 `configs/nodes.yaml` 与用户启动入口。已登记运行环境失效时修复原路径，
不得静默使用系统或其他人的 Python 替代，不自动重装或初始化。

缺少用户入口时，用已确认的平台解释器执行同根目录 `-m rexp init --root ROOT --save-default --yes`
修复，不重建已有环境、不启停调度器。安装后新登录终端直接执行 version/status/doctor 验收；
非交互 SSH 不保证读取用户 PATH，插件始终按登记的绝对路径调用。

POSIX 新建平台根目录与用户配置目录默认 0700，用户配置文件 0600；已有目录权限保留。
预先创建根目录再创建平台虚拟环境时，同样先以当前用户创建私有目录。
不写系统 PATH 或 /etc/profile，不改旧 /usr/local/bin 入口，不设置系统级 PLATFORM_ROOT。
当前用户自己的 Bash 登录配置与交互配置、Zsh 的 .zprofile/.zshrc 会登记命令目录。
PATH 不是访问控制：多人应使用不同系统账户；共用 SSH 账号、root 管理员及主动授权的共享目录不能隔离。
Windows 使用当前用户 PATH 和目录继承的 ACL，不承诺 POSIX mode 的隔离效果。

## 实验室外部占卡保护

派发 GPU/NPU 实验及生成优先运行让位方案前，节点会检查平台认为空闲的卡是否存在非平台计算进程或已用显存达到 512 MiB 阈值；非空卡自动跳过不分配，也不会被强制抢占，同时在 `wait_reason` 与 `GET /api/v1/resources` 的 `processes[]` 中返回占卡进程对应的系统用户名与显存占用，便于成员协商。

## 实验室单守护进程与 Worker 容错

`rexp api serve` 以单一节点守护进程同时运行 HTTP API、Unix socket broker 和内嵌调度器（`--start-scheduler` 可随守护进程立即开启调度，默认关闭等待管理 API 开启）；控制目录写入受跨进程文件锁保护，实验子进程 `WorkerStore` 在守护进程短暂重启时自动指数退避重试（默认最多 30s）。
节点可通过 `rexp api storage-add <name> --path <abs_path>` 登记 NAS 共享存储并在 `/api/v1/info`、`/api/v1/assets` 与 `rexp info` / `rexp assets` 中暴露；成员可通过 `rexp queue / resources / assets / tune list` 查询队列、实时占卡人、公共资产和参数搜索，提交支持 `--version`（旧 `rexp lab <cmd>` 仅作为隐藏兼容别名保留）。

## 统一开放微内核 Hub 与 Slurm 26.11 调度（v0.3）

- 启动统一 Hub（默认免认证 `AuthPlugin=none`，按需采集 0 访客自动释放全部 SSH 子进程）：
  - `rexp hub serve --host 127.0.0.1 --port 8800 --config hub.yaml --monitoring-mode on-demand --standby-grace 15`
  - 离线/CI 演示与前端联调：`rexp hub serve --host 127.0.0.1 --port 8800 --mock`
  - 非回环暴露与 TLS：`--tls-cert <cert.pem> --tls-key <key.pem>`（或仅在明确受控私网下加 `--allow-http`；非回环 + `auth.strategy: none` 会向 `stderr` 打印安全告警）；跨域名反代请配置 `--allowed-hosts` / `REXP_ALLOWED_HOSTS`（或 `allowedHosts`）放行公开 `Host`；多用户账号绑定支持 `rexp hub user-add <账号> --server-user <Linux用户名> [--server-uid <UID>]`。
  - 可选自定义声明式插件清单：`--config <hub.json|yaml>` 单传时作为权威可重载文件源（不被 `~/.config/rexp/plugins.yaml` 覆盖，UI 保存仅写非密钥差量 `runtime-overrides.yaml`，支持 `env:`/`file:` 密钥引用）；亦可叠加 `--plugins-config <path>`；支持热重载 `POST /api/plugins/reload`（坏清单或已加载文件消失返回 HTTP `422` 并保留上次合法配置绝不降级 `auth: none`，并自动刷新变更的 Provider 与调度器配置）。
  - 外部反代认证（`forward-auth`）：在 `plugins.yaml` 设置 `auth.strategy: forward-auth` 并配置 `plugins.auth.forward-auth.enabled: true`、`trustProxyHeaders: true` 与 `trustedProxies` CIDR（可选 `sharedSecretHeader`/`sharedSecret`、`userHeader`/`groupsHeader`/`adminGroups`）。
- 原生 Streamable HTTP MCP 与动态集群 Skill（Stage 2c）：
  - `POST /mcp`（`HTTP/1.1` 持久连接、MCP `2025-03-26` Streamable HTTP JSON-RPC 2.0，`Mcp-Session-Id` 空闲 TTL 3600s，未知/已删会话返回 404，批量上限 64；`notifications/initialized` 与响应对象返回无 `Content-Type` 的 `202`；`GET /mcp` 返回 405、`DELETE /mcp` 返回 204），进程内暴露 **32 个工具**（只读 15 项含 `slurm_container_images`/`slurm_job_logs`/`slurm_wait_jobs`/`preemption_status`/`zone_storage_info`/`scnet_hpc_queues`/`scnet_hpc_jobs`/`scnet_efile_ls` / 写入 11 项含 `slurm_import_container_image`/`slurm_stage_files`/`slurm_update_job`/`slurm_reserve_node`/`preemption_submit_borrow`/`preemption_cancel_borrow`/`scnet_hpc_submit`/`scnet_hpc_cancel` / 管理员 6 项含 `zone_storage_update`/`zone_storage_reset`/`cloud_slurm_attach`/`cloud_slurm_detach`，所有工具入参统一支持 `camelCase <-> snake_case` 别名；`slurm_cancel_job` 对本人 `PENDING` 作业免确认直接取消，其余情况与 `preemption_cancel_borrow`、`scnet_hpc_cancel`、`zone_storage_reset`、`cloud_slurm_detach` 强制 `confirm: true`；严禁暴露云实例释放/电源操作；支持通过管理员 API Key `Authorization: Bearer rexp_...` 调用管理类工具）；
  - 跨区 Slurm 作业查询、控制、代码暂存与项目预留 CLI：`rexp hub slurm capabilities [--min-free-vram-gb N]`、`rexp hub slurm jobs`、`rexp hub slurm history [--limit 50]`、`rexp hub slurm logs <job_id> [--lines 200] [--stream stdout|stderr]`、`rexp hub slurm cancel <job_id> [--yes]`、`rexp hub slurm stage <path>`（尊重 `.gitignore`、先查重再上传、逐文件返回 `md5`/`sha256`）、`rexp hub slurm stages`、`rexp hub slurm submit --stage-dir <path> [--candidate-nodes a,b] [--project p] --command "..."`、`rexp hub slurm update <job_id> [--comment "..."]`、`rexp hub slurm wait <job_id...>`、`rexp hub slurm reserve <node> (--project <p> | --release)`（上述命令均支持 `--hub-url` 与 `--json`）。
  - `GET /api/ai/skill`（支持 `Accept: text/markdown` 与 `?format=json`）按实时集群能力动态渲染脱敏 `rexp-cluster` `SKILL.md`（含 Zone 共享目录表与 `HF_HUB_OFFLINE=1` 离线加载约定）；
  - `GET /api/ai/config` 返回 `authRequired`（`active_auth_id != "none"`）及 Claude Code / Codex CLI / Antigravity / 动态 Skill 的接入片段（认证开启时自动附带 `Authorization: Bearer <YOUR_REXP_API_KEY>` 配置，受 Host 白名单与 CSRF 规则保护）。
  - 可选 ASGI 部署：支持 CLI 参数 `rexp hub serve --asgi`（或 `--server asgi`，默认 `--server stdlib`），或 Python 调用 `rexp.hub.asgi.serve_hub_asgi(hub_dir, host, port, ...)` / `rexp.hub.asgi.create_hub_asgi_app(...)`（强制 `proxy_headers=False` 保留 Hub 自身可信代理判断）；`/mcp` 与 `/mcp/` 由官方 FastMCP 以 stateless JSON 模式提供同一组 32 个工具（stdio 入口 `rexp hub mcp` 与 `python -m rexp.hub.mcp` 默认仅暴露同一组 32 个统一工具实现 1:1 对齐，需旧版 Node-Agent 兼容工具时可显式传入 `--include-legacy`；`rexp hub me` / `overview` 原生兼容个人 API Key `rexp_*` 与 `forward-auth`），`/api/*`、`/api/stream` 与 `/events` 与 `rexp hub serve` 一致。
- Slurm 26.11 选卡、容器执行、日志与单卡隔离：
  - Enroot + Pyxis 容器作业：通过 `GET /api/plugins/jobs/containers`、MCP `slurm_container_images` 或 `rexp hub slurm containers [--refresh]` 查看支持节点、本地 `.sqsh` 缓存与预置 OCI 镜像；通过 `POST /api/plugins/jobs/containers/import`、MCP `slurm_import_container_image` 或 `rexp hub slurm import-image <image>` 提交轻量 CPU 作业将 OCI 镜像原子导入为本地 `.sqsh`；`rexp hub slurm submit` 与 `slurm_submit_job` 支持 `--container-image` / `--container-mount` / `--container-workdir` / `--container-writable` / `--container-remap-root` / `--container-name` / `--container-save` / `--no-container-mount-home`，可与 `--stage-id` / `--stage-dir` 直接组合（自动固定 `--ntasks=1`、按 `gpuCount` 隔离/透传 `NVIDIA_VISIBLE_DEVICES` 并经 `50-rexp-task-prolog.fstab` 兼容 `TaskProlog`）。云嵌套节点与 Windows/WSL2 节点不支持 Enroot+Pyxis，提交时返回 `400 CONTAINER_UNSUPPORTED_ON_NODE`。生产硬件端到端验收脚本：`tools/live_hardware_test.py`。
  - 通过 `/api/plugins/jobs/capabilities` 或 MCP `slurm_capabilities` 查看可用分区、节点、卡型（含异构按卡型 `availableGpuTypes` 与 `gpuTypeFeatures`，自动过滤纯故障 `*_faulty` 卡型）与硬件特征（`fp16`/`bf16`/`fp8`/`fp4`/`nvlink`/`vram*g`）；
  - 需要实时剩余显存时给 `slurm_capabilities` / `monitor_snapshot`（或 `GET /api/plugins/jobs/capabilities` / `GET /api/plugins/monitor/snapshot`）传 `min_free_vram_gb`（GiB，0–1024，非法值返回 `400 INVALID_MIN_FREE_VRAM`）：只保留实时遥测正常且至少一张卡剩余显存达标的节点，按 `maxFreeVramMiB` 降序；`capabilities` 每节点返回 `telemetryAvailable`/`maxFreeVramMiB`/`freeVramGpus`，被排除节点列在 `excludedByFreeVram`（`node_unavailable` / `no_live_telemetry` / `insufficient_free_vram`）。待机或无实时遥测的节点一律排除；Slurm 没有按剩余显存调度的参数，提交时把不满足的节点放进 `exclude_nodes`；
  - 提交支持按机器（`nodelist`）、排除节点（`exclude_nodes`）、卡型（`gpu_type`）、精度/互联能力（`features`/`exclude_features`/`enforce_nvlink`）、交互开卡（`job_kind="interactive"` 返回 `--overlap` 与 VS Code Remote-SSH URI）与规范实验前台执行（`rexp exec <project> <version> --config <yaml>`）；
  - 通过 `GET /api/plugins/jobs/<job_id>/logs` 或 MCP `slurm_job_logs` 安全尾读运行中与 `sacct` 历史任务的本机/远端日志；
  - 提交前确认模型与数据集：`GET /api/plugins/zones/storage[?zone=zone-a&subpath=models/dlm&refresh=1]` 或 MCP `zone_storage_info(zone?, refresh=false, subpath="")` 查看各 Zone（`zone-a` / `zone-b` / `zone-c` 及清单中自定义的 Zone）自动挂载的共享目录（默认 `/mnt/zone-shared`，`plugins.modules.zones` 可按 Zone 配置 `mountPath` / `probeNode` / `note`）、挂载健康（`healthy` / `directory_only` / `unmounted` / `error`）、容量统计（`diskUsage`）、配置元数据（`config`）与多级只读目录（`subpath` 仅在指定 `zone` 时允许，拒绝前导 `/`、`..`、反斜杠、隐藏/敏感段与符号链接逃逸）；`POST /api/plugins/zones/storage/:zone/refresh`（`viewer+`，支持 `all`）清缓存并立即重探；管理员可通过 `PUT / DELETE /api/plugins/zones/storage/:zone` 或 MCP `zone_storage_update` / `zone_storage_reset(confirm=true)`（支持管理员 API Key）编辑或重置配置并持久化到 `plugins.yaml`（记录 `zones.storage.update`/`zones.storage.reset` 审计日志，拒绝 `/` 及 `/etc`、`/proc`、`/sys`、`/dev`、`/boot`、`/root`、`.ssh` 等危险路径）；目标 Zone 健康时，提交 `extra_env: {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}` 并从 `REXP_ZONE_SHARED_DIR` 指向的目录加载，避免作业运行时在线下载；`400 INVALID_ZONE` / `400 INVALID_SUBPATH` / `404 ZONE_NOT_FOUND` 表示参数非法或 Zone 不存在；
  - 手动单卡排除（`manual_exclude:`）与静态坏卡屏蔽（`hardware_fault:`）受 `SingleGpuDrainGuard` 保护，绝不会随野进程退出而自动恢复（对未上线 `UNKNOWN`/`NOT_RESPONDING` 节点明确返回 `409 SLURM_NODE_UNAVAILABLE`）；周期对账默认每 30s 运行一次（`drainGuardIntervalSec`，`0` 禁用），彻底弃用设备级 `GPU-Util` 与 `POWER`，改以非豁免计算进程、显存占用（`mem > 500 MiB`）及免 DCGM `nvidia-smi pmon -c 1 -s u` 进程级 `sm%` / `mem%` 判定外部占用（配合 2-tick 释放防抖与待机单次 `pmon` 探针）；被外部进程占用的卡再按可用阈值分类：剩余显存 ≥ `externalFreeMemMiB`（默认 `16384`；总显存不超过该值的卡按剩余 ≥ `externalFreeMemPct`%，默认 `75`）且非豁免进程 `pmon` `sm%` / `mem%` 均 ≤ `externalMaxSmPct` / `externalMaxMemPct`（默认 `5`，向后兼容旧 `externalMaxUtil` 键）为**轻占用**（不 Drain、Slurm 可调度、`owner.source = "external_light"`、快照 `lightOccupied: true`，`rexp-preemptd` 标为 `DISABLED` 不参与无感借卡），否则单卡 Drain；`externalThresholdOverrides: {<slurm节点名>: {...}}` 可按节点覆盖，两个显存阈值都设为 `null`/`0` 即关闭轻占用；含坏卡的节点可通过 `physicalToSlurmIndex`（或结合 Slurm `gpusTotal` 自动判定恒等/压缩映射）精确对齐物理 GPU 与 Slurm GRES 索引；
  - 运行中 Slurm 作业可通过 `POST /api/plugins/jobs/<job_id>/report` 或 `scontrol update JobId=$SLURM_JOB_ID Extra='{"progress":42.5,"stage":"epoch-2","metrics":{"loss":0.37}}'` 汇报 `progress`/`stage`/`metrics`；`sacct` 不可用时 `/api/plugins/jobs/history` 优雅降级返回 `historyAvailable: false` 与告警信息。
- 外部认证多节点账号绑定（`account-bindings` 模块，复用 `hub.db` `user_node_bindings` 表）：
  - `GET /api/plugins/auth/bindings/me[?nodeId=...]`（`viewer+`）查询本人节点 Linux 用户名映射与已关联旧账号；`GET / PUT / DELETE /api/plugins/auth/bindings`（`admin`）管理全员按节点绑定（拒绝 `root`/`slurm`/`munge` 等特权用户名）；
  - `POST /api/plugins/auth/link-legacy`（`viewer+`）校验旧本地 Hub 账号密码（锁外 PBKDF2 + 加锁复验），仅领养该旧账号自有 Linux 用户名（`COALESCE(NULLIF(server_username,''), username) = legacy_server_user`）的节点绑定，禁止非管理员关联特权或管理员旧账号，并禁止通过 API Key 调用；
  - 个人 API Key（`hub.db` `user_api_keys` 表，MCP / REST API 认证）：`GET /api/plugins/account-bindings/api-keys[?all=1]`（`?all=1` 限 `admin`）、`POST /api/plugins/account-bindings/api-keys`（支持可选 `expiresInDays` 1..365；`strategy="none"` 或未认证会话返回 `400 AUTH_REQUIRED_FOR_API_KEY`；禁止 `strategy="api-key"` 嵌套签发；默认角色 `viewer`，与 `audit_log` 同事务原子写入）与 `DELETE /api/plugins/account-bindings/api-keys/:key_id`（禁止 `strategy="api-key"` 调用；首次吊销与 `audit_log` 同事务原子写入）；`rexp/hub/http_api.py` 与 `rexp/hub/asgi.py` 在非 fail-closed、`active_auth_id != "none"` 且 `account-bindings` 模块启用时支持 `/mcp`、`/api/stream`、`/api/*` 的 `Authorization: Bearer rexp_...` 认证（校验 `auth_provider` 隔离与 `expires_at` 有效期，解耦 `last_used_at` 写盘）。
- 云算力 Provider（AutoDL / SCNet / MornAI / Google Colab）与异构 DCU 采集：
  - 凭据仅通过环境变量或本地配置提供，未配置时静默返回 `configured: false`；`release` 强制后端 `confirm: true`；严禁将凭据或私网 IP 写入代码仓库；`--mock` 模式自动禁用 `colab` 等云 Provider。
  - **SCNet HPC/Slurm & `efile`**：`SCNetProvider` 支持 `list_hpc_clusters` / `list_hpc_queues` / `list_hpc_jobs` / `submit_hpc_job` / `cancel_hpc_job` 与 `efile_ls` / `efile_mkdir`；BW1000/DCU 提交默认强制 `ppn >= 15` 防止 4 核 cgroup OOM（除非显式 `allow_low_ppn=True`），并禁止 `extra_job_info` 覆盖受保护 `GAP_*` 键。
  - **Hygon DCU（`hygon-dcu` Collector）**：对 `accelerator` 为 `dcu` / `amd` / `rocm` 的节点自动加载 `/opt/dtk/env.sh` 并优先调用 `/opt/hyhal/bin/hy-smi`（兼容 `hy-smi` 与 `rocm-smi --json` 回退），采集 BW1000（`gfx936` 64GB）显存、利用率、温度、功耗与进程。
  - **Google Colab（`colab` Provider & Module，`/api/plugins/colab/*`）**：封装官方 `google-colab-cli`，支持代理透传、多账号隔离目录、CCU 余额/消耗率最严下界守卫与单账号单会话并发约束；支持 `ephemeral`（`colab run -- <script>`）与 `pooled`（`colab ssh` 复用 + 空闲自动 `stop`）；提交 `script` 路径须在 `allowedScriptRoots` 白名单内（否则 `403 FORBIDDEN_SCRIPT_PATH`）；`POST /api/plugins/colab/sessions/:name/stop` 与 `POST /api/plugins/colab/jobs/:jobId/cancel` 均强制 `confirm: true`，停止会话另校验管理员或创建者身份且拒绝停止 `busy` 会话。
  - **Cloud-to-Slurm 26.11 自动化接入（`rexp/hub/slurm_cloud.py`，`plugins.modules.cloud.slurmCloud`）**：管理员可通过 `GET /api/plugins/cloud/slurm-attachments`、`POST /api/plugins/cloud/:provider/instances/:instanceId/slurm-attach`、`POST /api/plugins/cloud/:provider/instances/:instanceId/slurm-detach`（强制 `confirm: true`）或 MCP 工具 `cloud_slurm_attach` / `cloud_slurm_detach` 将运行中的云算力容器（AutoDL / SCNet / MornAI 及基于 `ProxyCommand` 0700 包装脚本的 Google Colab，带 `ColabScheduler` `slurm_attached` 租约防误杀）接入 `zone-cloud` 分区并自动管理双向 SSH 隧道、GPU UUID 卡映射、容器 `slurmd -N` 配置、失败全回滚、Hub 重启恢复与关机/无卡模式自动卸载（`zone-cloud` 节点不参与 Zone 共享存储探测）。
- 事件触发透明单卡借还（`rexp preempt` 与 `/api/preemption/*`）：
  - 节点端通过 `tools/slurm-preempt/install-preempt-node.sh [--borrow-user <user>]` 或 `rexp preempt daemon --config /etc/rexp/preempt.yaml` 运行 `rexp-preemptd`（支持 `rexp preempt status|reclaim|release|register-owner|prolog-claim|release-by-job-id|submit-borrow [--json-stdin]|cancel-borrow|borrow-logs|build-gate`，`--json-stdin` 经 stdin 传递借卡 JSON 避免密钥出现在远端 `ps` argv）；零 Slurm 源码改动，仅对非容器单卡任务启用借出（`prolog.sh` 识别 `:container=1` 自动 `--reserved-only`，`task_prolog.sh` 仅信 root 拥有的 `/etc/rexp/preempt.env`），强制 `MemAvailable` 安全裕量、WSL2 熔断、NVIDIA `#53` suspend-before-kill 与 `#66` `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`；在无 `CAP_SYS_PTRACE` 容器内 `CheckpointExecutor` 自动同 UID 降权调用 `cuda-checkpoint`，云容器接入时 `slurmCloud.enablePreemption` **默认关闭（`false`）**，仅在管理员显式开启时自动离线装配 `env-pgid` 守护与非零 GPU 映射。
  - Hub 侧通过 `GET /api/preemption/status`、`POST /api/preemption/borrow`、`POST /api/preemption/borrow/<id>/cancel`、`GET /api/preemption/borrow/<id>/logs`、`POST /api/preemption/reclaim` 及 MCP `preemption_status`/`preemption_submit_borrow`/`preemption_cancel_borrow` 统一编排；`SingleGpuDrainGuard` 自动豁免受管借卡 PID 避免误 Drain。

### 统一 Web 界面（Stage 2b）

- `rexp hub serve` 直接托管统一前端（`REXP_WEB_DIST` → 包内 `rexp/hub/web` → 仓库 `web/dist`），支持哈希路由（`#/monitor`、`#/jobs`、`#/storage`、`#/cloud`、`#/system`）与 `npm --prefix web test` 前端单测；Node.js `monitor/` 已删除，不要再尝试 `node monitor/server/index.mjs`。离线演示：`rexp hub serve --host 127.0.0.1 --port 8800 --mock --monitoring-mode always`。
- 页面：节点监控（区域（Zone A / Zone B / Zone C / 云端，Zone C 仅在有节点归属时出现，区域显示名支持通过本地 `plugins.modules.monitor.zoneLabels` 配置）× 状态 × 「可用显存」筛选：不限 / ≥8G / ≥12G / ≥16G / ≥24G / 自定义 GiB，无实时遥测的待机节点按不满足处理；轻占用卡显示为灰色虚线框并计为可调度；抽屉内单卡「手动排除 / 恢复调度」走 `POST /api/plugins/jobs/nodes/<slurmNode>/gpus/<物理序号>/drain|resume` 且 `indexSpace=physical`，带撤销；非静态 `hardware_fault` 卡支持管理员确认后强制恢复，静态 `excludedGpus` 需在主机配置中修改）、作业与选卡（可视化选卡 + 「实时显存」条件（不满足的机器进收纳区并映射为 `--exclude`）+ 候选图下方「Zone 公共目录」（路径 / 健康徽章 / 一级目录 / 复制离线变量，节点抽屉概览同样显示所属 Zone 的共享目录）+ 实时 Slurm 参数 + 任意命令 / 交互开发卡 / `rexp exec` 规范实验三种显式提交 + 每张作业卡内置「日志」弹窗 + 队列取消二次确认）、云算力（余额、实例、SSH 按需获取与复制、开机 / 无卡开机 / 关机可撤销，释放需输入实例名并带 `confirm: true`）、插件与节点（`plugins.yaml` 状态与热重载、主机区域 / 加速器类型 / 能力标签 / 坏卡屏蔽与原因编辑、个人 API Key 生成/吊销与 MCP 接入配置）。
- 界面只是同一套 `/api/plugins/*` 接口的前端；Agent 自动化仍优先使用 CLI / MCP（`slurm_capabilities` 等），不要模拟点击。
中央控制面（内嵌轻量化 Web UI `GET /` 与 HTTP API 共用服务）通过 `rexp hub init / serve / node-add / node-list / node-status / user-add / user-list / overview` 聚合多台算力节点，强制校验 `X-REXP-Node`、维护管理员定时过期会话与审计日志，并提供 `/api/v1/hub/*` 标准接口；管理员可通过 `user-add --server-user` 或 Web UI 按服务器 UID 关联成员账号，并通过 `rexp api env-add / env-promote` 登记或提升全组共享环境。看板默认采用“全员只读透明 + 本人可管理 + 管理员全权”模式（每条记录含 `is_owner`/`can_manage`，支持 `--mine` 与按提交者筛选）。Web UI、CLI（`rexp hub tune`）与 Hub MCP（`tune_searches` / `tune_summary` / `tune_trials` / `tune_trial_detail` / `tune_policy`）完整支持跨节点 Ray Tune 搜索查看、收敛/分布/Pareto 图表与本人或管理员 `yield_to_normal` 让位切换。支持 `rexp hub placement-preview` 与 `rexp hub submit auto` 按显卡型号/显存/环境跨节点智能选机，同时保留显式指定节点。AI Agent 可只配置一个 `rexp hub mcp` 管理全集群实验（含 `run_results`、`run_read_file`、`run_evaluate`、`run_analyze` 直读与触发结果分析，以及失败自动附带 `runner.err` 尾部排障摘要），新机接入 Hub 后按 `node_id` 或 `auto` 立即可用；通用 Linux 排错继续配合 SSH-MCP 使用。新节点可通过 `rexp hub join-token` 签发一次性接入码与复制即用命令，配合 `install-lab-node.sh --join ... --join-token ...` 自动回调注册。
