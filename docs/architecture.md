# REXP 架构设计（v0.1）

初始化环境命令的子进程保留调用者环境（包括离线 wheelhouse 与镜像设置），仅补充未设置的 pip/uv 网络超时与重试默认值，并输出执行阶段。每次请求超时和环境创建总时限分开；超时保留既有数据，不自动重试安装。

0.2.1：初始化登记独立运行环境之外的持久命令入口。Ascend 硬件探测、环境探测与 runner 共用 `ascend_runtime_environment`，只补充存在的标准目录，不修改父进程或设备 mask。搜索查询结合父终态与存活租约协调展示；调度器退出时释放已退出进程的租约、补记取消结束时间并收尾自动评测。

发行包名为 `rexprun`，Python 模块名和终端命令均为 `rexp`；数据布局不受发行包名影响。

本分支的控制端入口是 Handfree SSH MCP 插件：SSH 下发 `rexp` 命令，SFTP 传输项目与
结果，REXP 在被控端继续执行排队、运行、评测和分析。详见
[Handfree SSH MCP 接入](ssh-mcp-integration.md)。

## 分层

```
控制端：Handfree SSH MCP + REXP 插件（SSH 命令 / SFTP 文件）
                │
                ▼
被控端：rexp CLI │ rexp mcp（本机原生）
                │
                ▼
rexp/server ── Application Service（rexp.server.services）
   ├── Scheduler / Runner / Node / Evaluation / Analysis
   └── State Store (SQLite) + Storage (PLATFORM_ROOT/...)
                │
                └── research/<project>/<version>/experiment/experiment.py
```

CLI 与原生 MCP 只做参数/传输，业务逻辑集中在 Application Service。
`rexp.core`、`rexp.models`、`rexp.datasets` 被服务端与实验代码复用。

Run 存储清理由 `rexp.server.run_cleanup` 实现，CLI `rexp run clean` 与原生 MCP `clean_run`
共用同一服务。清理范围固定为 run 内 `checkpoints/`、`artifacts/` 的全部内容，保留目录外壳，
不依赖实验配置、不接受任意删除路径。默认预览，显式确认才删除；仅允许已结束且无存活 runner
进程组的任务。`rexp.core.run_lock` 使用操作系统文件锁，防止同一 run 的清理、评测和分析并发；
锁存于 `.platform/run-locks/`，进程退出自动释放锁。其他 run 与调度器无需停止。
删除前检查符号链接、Windows reparse point 和嵌套挂载点，避免跨目录误删。
清理事件追加到 run 的 `metadata/storage-cleanup.jsonl`，不改变数据库的原始运行记录。
实验设计 Skill 约定原始数据进入 artifacts、恢复状态进入 checkpoints、需保留的结果进入
evaluation/analysis；目录纪律由实验脚本遵守，不宣称对任意脚本提供文件系统沙箱。

本机配置目录 `~/.rexp/`（一机一份，类似 `~/.codex`，`REXP_HOME` 可覆盖）：
`config.yaml` 保存本机平台根目录和节点 ID。旧安装留下的 `server.host/port`
首次读取时自动移除；`configs/platform.yaml` 中的旧 `server` 字段也在加载时移除。
不需要重新初始化平台。

控制端不安装 REXP Python 客户端。Handfree 的 SSH 主机列表是唯一的连接来源；插件
`platformRoot` / `rexpPath` 固定数据根目录和命令路径，并在上传前核对平台根目录。
被控端还提供 `rexp mcp`（本机 stdio）；远程控制走 Handfree SSH MCP。

本机原生 MCP 的 `skills` 工具返回可用的 Skill 内容：源码开发时读取仓库 `skills/`，
安装运行时读取包内 `rexp/skills/`（由 `python tools/sync_skills.py` 与仓库保持同步）。
Handfree 插件通过 SSH 调用被控端命令。

## 核心概念

- **Research Project**：科研工作的基本单位（一个 Idea 对应一个 project），下含版本 v1/v2/...，每个版本含
  experiment / evaluation / analysis / configs / tests / README.md。
- **Run**：一次具体运行，目录 `runs/<project>/<version>/run_XXX/`，含 metadata / logs / checkpoints /
  artifacts / evaluation / analysis。失败重试创建新 run（run_001 不覆盖）。
  新提交的实验配置必须带简短 `description` 和正整数 `total_samples`；服务端将二者
  随配置快照写入 SQLite run 记录。`progress` 由实验脚本按已处理样本数更新，
  CLI/Web 可显示已处理、预计总数和预计剩余。旧库自动增加这两列，历史 run
  留空，不根据旧进度或项目名猜测。无替换配置的 retry 继承原元数据；使用新配置
  的 retry 重新校验并保存新元数据。
- **Node**：一台安装了平台并运行实验的机器。Node 记录硬件与每日运行时间限制（如每日截止时刻 latest_run_time 23:00）。
  时间限制的 enabled 字段不表示调度器是否运行；调度进程由 rexp start / rexp stop 管理。
- **Environment**：Node 上的 Python 执行环境（conda env 或显式 python 路径）。实验通过
  `environment:` 选择；默认用 `default` 环境；provenance 记录实际解释器路径。
  安装包运行时仅把 `rexp` 包通过 `PLATFORM_ROOT/cache/runner_import/` 暴露给实验解释器，
  依赖仍从所选环境加载，避免平台 Python 与实验 Python 版本不同造成二进制包冲突。
  评测和分析也作为子进程使用 run 记录的解释器；脚本运行日志写到该 run 的 `logs/`。
  项目 `requirements.txt` 可先检查、再经显式确认安装到已注册且空闲的实验环境；
  安装审计写入 `PLATFORM_ROOT/.platform/dependency-installs/`。
  每次运行的 `runs/.../metadata/environment.json` 还保存所选解释器当时的包版本清单。
  环境用途介绍保存在 `configs/nodes.yaml` 的 `description`；实际包版本通过目标解释器的
  `importlib.metadata` 读取并缓存到 SQLite `env_cache`，不用导入每个依赖包。
  平台事实与环境列表共享版本摘要，环境详情提供完整包清单与同步刷新入口。
  包清单与项目依赖检查共用采集逻辑；同名发行包按解释器搜索路径优先级取首个版本，
  避免继承环境中的旧版本覆盖当前环境自己的包（包名大小写和 `-_.` 差异也统一处理）。
  常规查询沿用 5 分钟缓存/过期后台刷新的策略，不在每次请求中重复扫描包。
  Agent 先按介绍与版本选候选，再按项目依赖和必要 smoke 确认复用，确需隔离才按绑定管理器创建实验环境。
- 平台事实将运行环境与计算环境分开：`platform_runtime` 只说明运行调度器的 Python；
  `node` 只说明主机硬件和 GPU 驱动；`environments[]` 才说明每个实验环境的 Python、
  PyTorch、PyTorch CUDA 版本与 CUDA 可用性。未注册 `default` 时，省略实验的
  `environment:` 会回退到平台 Python，需显式选择其他已注册环境才能使用其依赖。
  已注册的 `default` 如果解释器失效则等待资源修复；重新登记环境会清除旧探测缓存。
- **Model / Dataset Asset**：平台托管的模型与数据集，分别存于 PLATFORM_ROOT 的
  `models_store/<name>/`、`datasets_store/<name>/`，每个资产目录带 `asset.yaml` manifest。
  `rexp model` / `rexp dataset`（服务端 CLI）与本机 MCP 工具
  均可增删改查；`platform_facts` 返回 `models[]`/`datasets[]`（含绝对 path），
  实验代码引用该路径加载，避免 AutoModel 下载到系统缓存。下载优先 modelscope（SDK 缺失时报错提示）。
  SDK 预检在创建资产目录前完成；失败的网络下载可原名重试，历史错误保留在清单的
  `attempts[]`。Hugging Face 的显式或自动选择端点写入 `download.endpoint`。

## 状态机

平台：OFF → (start) → RUNNING → (空闲) IDLE → (到点) SCHEDULE_BLOCKED → (手动/异常) STOPPING/OFF。
实验：submit → PENDING → RUNNING；条件不满足时进入 WAITING_FOR_NODE / WAITING_FOR_RESOURCE /
WAITING_FOR_SCHEDULE；暂停 PAUSING → PAUSED；异常退出或断电 → RECOVERABLE；完成 COMPLETED；
失败 FAILED；取消 CANCELLED。平台状态与实验状态完全分离。

## 调度逻辑（单节点 v0.1）

1. 启动时检查旧 RUNNING/PAUSING 任务的进程状态：已有断点记录则转 RECOVERABLE，
   无断点则 FAILED。启动时的 PAUSED/RECOVERABLE 任务校验实际断点文件及校验和后自动重新入队；
   旧进程组仍在运行时等待其退出，无有效断点时保留原状态并说明原因。
   入队操作以状态条件原子更新，避免复活并发取消的任务；进度回退到已保存位置，清除旧 PID/显卡分配。
   恢复仍走通常的资源、环境和时间窗口检查，不复用历史卡号作为资源承诺。
   仅接续启动时的存量，运行中后来暂停/失败的任务不在同一进程中反复自动恢复。
2. 每 tick：刷新节点硬件与环境缓存（60s 一次），重新加载 nodes.yaml。
3. 按 submitted_at 顺序取候选 run：target_node → environment 可解析 → 资源（逐卡显存、
   空闲 GPU、扣除在运行进程预留后的 CPU/内存、环境 CUDA 能力）→ 调度窗口。
   一张 GPU 默认只分配给一个 run；多 GPU 主机可把不同 run 分给不同卡。
   节点可设 `max_gpus_per_run` 限制单 run 的显卡数，不影响不同 run 分别占用不同卡。
4. 在 SQLite 写事务中再次核对资源并把 run 原子改为 RUNNING，持久保存分配的 GPU 编号，
   再启动 runner，并在 run provenance 中记录分配编号。子进程通过
   `CUDA_VISIBLE_DEVICES` 中的设备 UUID 只看见分配的卡；
   CPU 任务看不见 GPU。
   已标记 COMPLETED/FAILED/CANCELLED 的 runner 若进程组尚未退出，预留仍保留。
   调度器重启后根据持久记录和进程组重建占用，进程组退出后释放；旧版未记录分卡的
   GPU run 存活时保守占用全部 GPU。
5. 每 tick 监控进程存活与心跳，自动暂停/回收。
6. 到 pause 时间（latest_run_time - pause_before_minutes）请求运行中实验优雅暂停。

在 POSIX 系统中，每个 runner 使用独立进程会话与进程组，停止进程树时不会误伤调度器。
调度器会回收已退出的子进程；Linux 上的僵尸进程不视为仍在运行，以便及时标记异常退出的 run。
`rexp status` 从主机实时检测硬件，并检查调度器 PID 是否存活，避免数据库中旧 IDLE 状态或旧显卡数量误导。
时间在 SQLite 中统一存 UTC；人类 CLI 按平台配置时区显示为 `YYYY-MM-DD HH:MM:SS`，不修改历史记录。

## 可恢复性

- checkpoint 原子写入（临时文件 + os.replace），带 SHA-256 校验，manifest.jsonl 记录历史。
- 断电/强杀后：runner 心跳停止 + 进程消失 → 下次 start 标记 RECOVERABLE；`rexp run resume` 从最新有效
  checkpoint 继续，不从头开始。

## 扩展

- Model / Dataset / Evaluation：使用各自的适配器和项目内脚本，LLaDA/Dream 只是 Model Adapter。
- 平台核心不出现 `if model == "LLaDA"` 之类的方向绑定逻辑。

## 进度与恢复断点

`ExperimentContext.report_progress()` 只更新 SQLite 中的显示进度和心跳，
`checkpoint()` 才保存状态文件、校验和并更新断点记录。进度可以领先于最近断点，
恢复时以最近有效断点为准，期间未保存的部分需要重算。保存频率由实验设计决定，
不由平台强制逐样本触发。实验在安全边界发现暂停请求后可提前保存一次断点并响应暂停。


## 独立插件接入与共享服务（2026-10-16）

platform 不依赖 SSH MCP。CLI 与 stdio 原生 MCP 都调用 services；项目创建、取消、重试、
评测、分析与节点策略共用业务入口。SSH MCP 的声明式插件仅通过 SSH 调用 rexp，文件走 SFTP；
本机 Web 生命周期与 MCP 会话、调度器相互独立。用户 registry 留在宿主机个人配置目录。
技能通过 services.list_skills / skill_catalog / read_skill 读取同一份当前发布包内容；CLI 获取
不依赖初始化。运行状态显式分离数据库记录与调度器进程存活状态。断点详情流式验证校验和，
不为查看状态把 tensor checkpoint 加载进内存。

环境改包共用 dependencies.environment_mutation_info / ensure_environment_modifiable，禁止修改平台
Python、活动任务使用的解释器，要求先停止调度器；检查不是跨进程事务锁，调用者仍须避免在安装期间
从其他终端启动调度器。环境重绑定/移除保护队列和暂停任务，描述修改不改变解释器。
# Installation readiness

Platform runtime installation, data-root initialization and experiment-environment
registration are separate steps. The shared service reports `experiment_setup` in
doctor/platform facts; CLI and release skills explain any missing registration.
The SSH plugin manifest exposes installation guidance before the worker is installed.

## Initialization and default analysis environment

Initialization reuses an existing root and preserves runs and registered environments. `NodeConfig.environment_manager` stores kind (uv/conda/venv), manager executable and runtime_python. First-time automatic selection prefers uv, then Conda; no installed manager triggers an interactive installation choice. Non-interactive --yes falls back to venv without installing a manager; --install-manager grants explicit installation permission. An existing binding is retained unless explicitly changed.

Managed interpreters live in PLATFORM_ROOT/env/NAME, including platform and default. An existing isolated platform runtime is reused; system/base installations bootstrap a private runtime and the global CLI forwards to its interpreter. `node env create` creates an isolated environment, installs lightweight runner/analysis dependencies, then registers its absolute Python path and manager. Registered environments are never overwritten. uv venv uses --seed to retain compatibility with pip-based dependency APIs. Existing Conda named environments and explicit interpreter registrations remain supported. --skip-default-env skips all environment provisioning. Failures preserve storage and do not register an unusable environment.


## 昇腾 NPU 后端（初步适配）

硬件探测保持与平台 Python 的科研依赖分离：先检测 NVIDIA，无 NVIDIA 时调用 npu-smi。
通过 info -m 建立板卡/芯片/运行时逻辑 ID 映射，再按芯片读取 HBM 容量；不能识别的拓扑不猜卡号。
兼容 info -m 是否包含 Chip Phy-ID 列的两种格式；物理编号不混入设备名称，调度仍使用 Chip Logic ID。
混合后端和虚拟 NPU 暂不纳入自动调度支持范围。

实验环境探针独立收集 torch_npu 版本、torch.npu.is_available()、device_count 和错误；
同一份探测代码用于本地和目标解释器。缓存表采用增量迁移，旧 CUDA 字段不改变语义。
调度器按节点后端校验资源与环境，资源预留、排队、暂停和恢复仍使用同一套生命周期。
旧 gpu_* 字段沿用；NPU 分配记录保存逻辑编号。runner 子进程通过 ASCEND_RT_VISIBLE_DEVICES
只暴露分到的卡；CPU 任务隐藏 NPU。父级 mask 不扩张，容器启动变量不重写。

平台只提供管理与运行时可见性，不安装驱动/CANN，不将 CUDA 实验自动转成 NPU 实验，
也不实现跨卡通信或安全沙箱。ascend_smoke 已在 A3 镜像（PyTorch/torch_npu 2.10、CANN 9.0.0，两个 64GiB 计算设备）
验证单设备矩阵乘法及反向传播、双设备独立执行与排队接续；不代表其他驱动组合或模型性能已验证。

## Ray Tune 适配器

`core/tuning.py` 仅验证声明式搜索配置，不导入 Ray；`server/tuning.py` 将搜索接入既有 Runner。
父 run 仅作为搜索控制器，不占整池资源。私有本地 Ray runtime 的逻辑槽位限制并发，GPU 额度为 0；
`server/trial_queue.py` 在 trial 导入用户代码前申请 SQLite 资源租约，由平台统一分配物理 GPU/CPU/RAM。
调参算法与原生 checkpoint 仍由 Ray Tune 执行，不连接已有 Ray 集群。平台在用户代码导入前设置 CUDA/NPU 掩码，
用户代码应使用 torch 的可见 cuda 设备，不用 ray.get_gpu_ids()（返回空，因为 Ray 不拥有 GPU）。支持 CPU、CUDA 与昇腾 NPU。
每 trial GPU 限制沿用节点配置 max_gpus_per_run；普通 run 保持原有语义。

Ray/Optuna 是实验环境中的可选依赖，CLI/MCP/Web 查询读 metadata/tune.json，无须导入引擎。
Callback 更新有限数值、每 trial 最近 128 条目标指标与 Pareto 前沿；结果汇报期间摘要写入最多约每秒一次，
trial 状态切换即时写入。Web 不扫描大型 Ray 日志。
搜索状态/trial checkpoints 留在 checkpoints/ray/search，产物留在 artifacts/tune/<id>，
临时 runtime 在 checkpoints/runtime，正常退出清理；Unix 短 socket 路径用 /tmp 临时符号链接指向运行目录。
轻量元数据在 metadata，即便清理收集数据仍可查看搜索结果。

合作暂停通过现有 pause.request 通知 Ray，让原生 Tune SIGINT 流程保存搜索状态后退出，
再用既有 REXP checkpoint manifest 接入启动恢复。Tuner.restore 保留已完成 trial；
未完成 trial 计算恢复依赖 trainable 通过 Ray Checkpoint 显式保存，不由平台推断模型状态。
retry 创建新的搜索摘要与新 trial；原生 MCP 和 SSH CLI 共用同一服务与数据。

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

SQLite dispatch_clock 为普通 run 与 trial 提供共同的递增入队序号；runs 保存 queue_order / tune_yield。
tune_leases 仅为运行时调度请求，不创建新 run。租约在 BEGIN IMMEDIATE 事务中检查普通运行记录、
其他租约与父池限制后授予，防止普通实验与 trial 重复占卡。等待 actor 仅持有 Ray 逻辑槽位，不执行用户函数。
返回结果后先标记 RELEASING，非复用的 Ray actor 进程退出后才释放资源；控制器异常退出时调度器终止其孤儿 worker。
开关只更改队列中 trial 的动态优先级，既不暂停整组，也不抢占正在执行的 trial；恢复仍使用原生 Ray checkpoint。

## 普通实验的入口导入

`runner._load_experiment` 使用绝对路径加载 experiment.py，并在 exec_module 前将模块登记到
sys.modules（兼容 dataclass 等反查模块的代码）。入口所在 experiment/ 被加入当前独立 runner
进程的 sys.path 首位并保留至退出，支持同目录辅助模块的顶层与延迟导入。
不修改工作目录：scheduler 仍从 runner_import_root 启动进程。
项目输入通过 __file__ 定位，输出通过 ctx.run_dir 定位。此行为不改变原生 Tune 的 trainable 接口。
依赖检查仅核对元数据，不导入入口；普通提交不自动进行代码加载或模型预热。

## 研究分类与搜索展示

runs 增加可空 TEXT research_topic/study/stage；SQLite 迁移保留旧行并留空分类。
提交与 retry 从配置快照保存分类，CLI 在 StateStore 使用参数化过滤后再 LIMIT。
研究方向是展示分类，不改变物理项目路径、run 身份或资源调度。

search_details 对原始快照行按创建顺序增加只读展示编号及参数说明，再按目标排序；
说明模板/中文参数标签在 TuneConfig 校验，旧快照缺字段时按真实参数降级。
模板禁止访问属性/下标及格式表达式。trial_id/原始参数/算法状态保持不变。
SearchSnapshot 可记录 finished_at 和 Ray time_total_s，对外命名 duration_seconds；
该计时可能包含等待。分配后 runtime.json 保存 execution_started_at。
Web 图表从既有快照本机计算，不开启 Ray/Optuna Dashboard、不增加远端指标轮询。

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

单实验暂停由 services.pause_run 统一供 CLI / 原生 MCP 调用，以条件状态更新 RUNNING → PAUSING 防止覆盖并发终态，再写协作暂停标记；标记写入失败回退请求。不会调用调度器级 stop。runner 在安全边界保存 checkpoint 后进入 PAUSED，resume 校验断点后重新入队。

0.1.66 起：Python 发行包只注册 rexp 控制台入口，python -m rexp 调用同一个 main；
SSH 清单使用 rexpPath 而不在宿主新增实验专属工具，Web 的 argv 仍不包含可执行文件名。


硬件展示按 `accelerator_backend` 区分 GPU 与 NPU。JSON 中 `gpu_*` / `allocated_gpu_ids` 保留兼容语义，代表当前后端的加速设备。Linux 容器 CPU/RAM 取宿主资源与 cgroup v1/v2 配额的较小值，CPU 同时受进程 affinity 约束。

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
### Tune 只读分页

展示时间统一由 core/time_display.py 处理。CLI 人类输出与 runner 日志使用平台时区；
存储与机器协议保留原始带偏移时间，Web 在浏览器端转换。
资产服务从已有下载快照投影当前占用，避免为状态列表反复遍历大目录；说明编辑不影响资产文件。


`server/tune_queries.py` 在计算节点读取既有原子快照，提供概览、服务器排序/筛选后的
分页、单次尝试详情和图表统计/抽样。CLI 为协议入口，SSH-MCP 只传 argv 与结果。
Web 不通过提高输出上限拉取全部 trials 后再 slice；浏览器按完整 URL 缓存并合并
并发请求，运行状态和历史页分别刷新。现阶段仍为节点本地快照扫描，不是数据库索引分页；
网络传输量由页大小和图表抽样上限约束。


### Device ownership on shared nodes

A per-root UUID allowlist gates ordinary tasks and Ray Tune trial leases before allocation. Driver inventory is refreshed when dispatching queued NVIDIA work; failures do not fall back to stale card numbering. Access policy applies before experiment affinity/VRAM filters. SQLite reservations record UUIDs, compare physical identity for occupancy, and pass UUID CUDA masks to runners/trials. No driver settings or other users' processes are changed. Pool updates affect subsequent dispatch; running allocations finish normally. Ascend stable identity selection remains unavailable until a verified identifier is exposed by the detector.


### 可选的节点开机服务

`server/autostart.py` 为每个绝对 PLATFORM_ROOT 生成独立 systemd unit，以安装平台的
Python 启动 `rexp start --foreground --resume-interrupted`。注册显式 opt-in；非 root
需要 user manager + linger，root 使用 system manager。CLI 与原生 MCP `scheduler_autostart`
共用此服务层；Web 通过通用插件命令调用，SSH-MCP 不承担节点调度器生命周期。

SIGTERM/SIGINT 只设置停止标记，由调度循环请求 checkpoint 并等待 runner 退出。
unit 使用 KillMode=mixed，使停止信号先发给调度器；超出宽限期才清理进程组。
shutdown 标记 `resume_on_start=1`；显式 run pause 将其置 0，既有 PAUSING 请求不被 shutdown 覆盖。
崩溃恢复把有断点的 RUNNING 标为可恢复；自动服务仅重新入队被标记的任务。
不改变用户主动暂停的任务，也不在缺少有效断点时自动重跑。


参数搜索摘要使用非终态 trial 状态索引，与当前资源租约按 trial ID 协调，再计算摘要计数；
不会将已经计入 PENDING 的请求再次累计，也不会扣除其他正在计算的尝试。
新摘要不扫描历史完整参数或指标；旧格式仅在节点本地兼容读取原快照。
父 run 的 RUNNING 是控制器生命周期，资源占用与等待分别由租约决定。


### MUSA backend

`resources.accelerator_backend` accepts `musa`. Vendor JSON inventory supplies numeric runtime indices, immutable GPU UUIDs, per-card MiB and backend=musa. env_cache adds nullable torch_musa, musa_available, musa_device_count and musa_error columns through additive migration. Environment probes run in the registered experiment interpreter. Missing/false MUSA capability blocks admission even if CUDA is available. GPU access policy and lease identity retain vendor UUIDs; runtime masks use numeric MUSA_VISIBLE_DEVICES resolved from current inventory. Invalid inherited masks grant no devices; container MTHREADS_VISIBLE_DEVICES is preserved. Ray advertises musa capability while platform leases, not Ray GPU slots, govern each trial. MPC partitions and mixed-vendor topology are outside this initial mapping contract.

## SSH 用户安装登记

`~/.rexp/config.yaml` 为当前远端 OS 账户保存默认根目录与绝对运行环境/命令入口；
控制端无需持有安装历史。init 在绑定平台运行环境、注册用户入口后保存登记；
切换默认根目录会移除旧运行环境登记，防止混用。非交互 SSH 的发现不依赖 PATH，
插件优先使用明确设置或已登记环境，失效时报告错误，不代用全局包。
新建 POSIX 数据根目录及配置目录默认私有；已有目录、系统入口和运行中进程不改动。


## 实验室 HTTP 分支补充

实验室采用中央Web管理、各节点独立调度。新成员提交由 Linux Unix socket peer UID 鉴权，节点 HTTP 的全权限 bearer 只存在中央后端。Web角色/归属检查不能由前端代替，SSH成员接口不允许调整 priority。`rexp api serve` 以单一节点守护进程同时承载 HTTP API、Unix socket broker 与内嵌调度器控制器（`EmbeddedSchedulerController`；默认启动时不自动开启调度，可由管理 API 或 `--start-scheduler` 开启），并对控制目录写操作加跨进程文件锁（`.platform/lab-control.lock`）和原子替换。实验子进程的 `WorkerStore` 在遇到 broker 短暂重启或连接中断时自动指数退避重试（默认最多 30s），避免长任务因守护进程重启而崩溃。详情见 docs/lab-http-plan.md。

`runs` 增加 `priority INTEGER NOT NULL DEFAULT 0`、`owner_uid INTEGER`、`owner_name TEXT`、`yield_resume INTEGER NOT NULL DEFAULT 0`、`source_directory TEXT`、`run_dir TEXT`；旧记录不自动分配 owner。多用户物理节点在成员首次提交实验时自动在其家目录下创建或复用个人实验空间 `~/rexp/`（产物存放在 `~/rexp/runs/<project>/<version>/<run_id>/`，支持成员通过 `rexp workspace --path` 或本人持有的顶层 `~/rexp` 软链接指向数据盘；旧路径 `PLATFORM_ROOT/runs/<owner_name>/...` 与平铺路径自动向后兼容）；云端单 `root` 租卡容器（`--cloud-container`）则在 `PLATFORM_ROOT/users/<owner_name>/rexp/runs/...` 下按 Hub 逻辑用户名隔离。priority越小越先，Tune lease继承父级priority并叠加让位值。`lab_workers(run_id PRIMARY KEY, token_hash, uid)` 保存每次启动的 run capability，成员worker不能更新归属/优先级/资源。`.platform/lab-control.json` 保存安装UUID、socket、multi_user、cloud_container、token_hash，raw token仅在创建/轮换时返回；`.platform/sources/<run>`保存受保护源码，成员运行副本在run metadata/source；`.platform/lab-environments.json` 保存成员环境归属；`.platform/lab-workspaces.json` 保存成员自定义实验空间路径。控制目录仅服务账号可写。

`api` 命令负责节点凭据与前台服务；`lab` 命令负责成员连接、环境登记、分页、提交及自己run管理。GET /runs 分页在SQLite执行，page_size最大100；Web SSE只在有订阅时采样，普通轮询不延长管理员会话。


### 实验室节点调度

普通实验和 Tune 尝试共用节点派发顺序。实验室节点向中央 Web 提供同源的分页等待队列，中央只调用管理 API。兼容卡被部分占用时，节点可以为前面的多卡实验留住空闲卡，再派发使用其他卡的实验。管理员确认优先运行方案后，节点在检查点边界暂停必要的实验，待设备实际释放后派发目标。目标结束后，让位实验按原顺位续跑。普通手动暂停由用户继续。

派发前通过 `resource_snapshot.external_occupancy` 探测硬件空卡状态（CUDA / MUSA / Ascend NPU）：对平台未分配的卡，只要存在活跃计算进程或已用显存达到 512 MiB 阈值，即视为外部占用，自动跳过不分配也不纳入优先运行让位方案；同时解析占卡进程的 OS 用户名，在 `wait_reason` 与 `/api/v1/resources` 的 `processes[]` 中返回。

支持通过 `resources.gpu_model` 在单节点内按显卡/NPU 型号（词边界忽略大小写匹配）与 `gpu_count` 自动选卡、多卡逻辑留位及优先运行让位，无需在配置中写死物理卡号 `gpu_ids`，兼容同机混插多型号设备的场景。

### 轻量中央控制面（Central Hub）

`rexp/hub/` 与 `rexp hub` CLI 提供无 UI 的中央控制面（`hub.db` 存放在中央服务器本地盘，不放 NAS）：登记并健康检查多个 Node Agent，每次调用强制校验 `X-REXP-Node` 实例 UUID 且禁止 HTTP 重定向；提供全集群节点/卡型/外部占卡聚合视图（`/api/v1/hub/overview`）；基于一致 Linux 用户名自动向节点核验并缓存 `(username, uid)` 绑定，在定向路由 `/api/v1/hub/nodes/<node_id>/*` 上强制实施成员归属隔离、管理员定时过期会话（轮询不自动续期）与集中审计日志。

### 开放微内核架构（Open Micro-Kernel + Slurm 26.11，v0.3）

为统一 GPU 实时遥测、硬件健康体检、Slurm 26.11 全网调度与云算力 Provider，`rexp/hub/kernel/` 与 `rexp/hub/plugins/` 引入纯标准库 + PyYAML 的开放微内核（零重依赖，不再依赖 `ssh_tunnel.py` 常驻隧道）：

- **微内核核心（`rexp/hub/kernel/`）**：
  - `contracts.py`：统一响应包络（`ok_envelope`/`err_envelope`）、通用作业 10 态有限状态机（`queued`/`preparing`/`running`/`verifying`/`completed`/`cancelling`/`cancelled`/`failed`/`recovering`/`orphaned` 与 `map_slurm_state`）、`SubmitJobSpec` 及 Slurm 参数白名单安全校验（所有外部命令一律 `shell=False`）。
  - `protocols.py`：5 类开放 `typing.Protocol`（`AuthPlugin`、`SchedulerPlugin` 含预留 `PreemptionHook` 接口、`ProviderPlugin`、`CollectorPlugin`、`ModulePlugin`）。
  - `registry.py`：来源感知分层声明式 `schemaVersion: 1` YAML/JSON 插件清单加载器（合并顺序：`DEFAULT_PLUGIN_MANIFEST < --config < inline < --plugins-config 或非密钥 runtime-overrides.yaml < runtime_patches < ephemeral cli_overrides`；单传 `--config` 时禁止隐式 `~/.config/rexp/plugins.yaml` 覆盖，并支持热重载 `--config`、防隐式/显式已加载清单消失降级 `auth: none`、支持 `env:`/`file:` `SecretResolver`、落盘 `save()` 剥离继承密钥与默认倾倒；热重载按插件配置摘要自动刷新已启用 Provider / `reconfigure` 调度器并同步更新存储与待机参数）及 `importlib.metadata.entry_points(group="rexp.plugins")` 外部插件自动发现。
  - `store.py` / `sse.py` / `host.py` / `ssh_runner.py`：2s 环形历史 + 1m SQLite（`0600` 权限、O(1) 阈值裁剪与定期 `wal_checkpoint(PASSIVE)`）降采样、30min 僵尸卡识别（`stalled`）、1.5s 合并 SSE 推送（带并发上限 `max_clients` 与 503 保护）+ 20s 心跳（`X-Accel-Buffering: no`）、按需待机控制器 `OnDemandController`（含 `shutdown()` 与 `PluginHost` `_stopping` 关停屏障，先停生产者再卸采集器与 SSH 子进程）与带空闲流超时看门狗（`inactivity_timeout_s`）的 `SshRunner`。
- **官方内置插件（`rexp/hub/plugins/`）**：
  - `auth/{none,forward_auth}`：第一版默认 `none` 免登录直通；预留外部反代（Traefik + Authelia / Pocket ID）`forward-auth` 身份头插件（强制校验 `trustedProxies` 对端 IP CIDR，可选 `sharedSecretHeader`/`sharedSecret`，重复身份头 Fail-Closed）。
  - `schedulers/{slurm,drain_guard,preemption}`：原生对齐 Slurm `26.11.1`（`data_parser/v0.0.46`）JSON 协议（安全解包 `{set, infinite, number}` 与 `NO_VAL=4294967294`，并校验提取有限非负整数 `userId`），支持 `submitAsUser`（非 `none` 认证模式默认自动开启，显式 `false` 可关闭）时在 `jobs` 模块按 `user_node_bindings`（按 `SubmitJobSpec.from_dict` 同序读取 `nodelist`/`nodeList`/`nodes` 或按 `partition` 过滤节点绑定，已知分区无匹配且无通配 `*` 绑定时 fail-closed 报 `403 NO_NODE_BINDING`，仅未知分区回退全部绑定；记录有效 `uid >= 1000` 时经 `pwd.getpwuid` 映射为 Hub 本机占位账号如 `rexp_u<uid>`；缺占位号报 `409 HUB_UID_PLACEHOLDER_MISSING`；无条件拦截 `root`、`local-admin` 及受保护/系统账号，仅管理员在 Hub 运行用户非受保护账号时可直跑，非管理员撞上系统账号或 Hub 服务进程用户一律报 `403 FORBIDDEN_HUB_UID_CONFLICT`；`local-admin` 跳过逻辑仅限 `auth.strategy == "none"`）解析目标账号并通过 `sudo -n -u <user>`（严禁 `root`/`local-admin`/受保护系统账号；`scancel` 非管理员缺少归属信息时 fail-closed 报 `403 FORBIDDEN`、要求各归属来源一致且严禁取消 Hub 服务用户/受保护账号作业，本机 `pwd` 缺失时回退按 ASCII 数字 `userId`/`uid` 解析占位号并严禁落回 Hub 服务用户或受保护账号）执行 `sbatch`/`scancel`（未显式指定 `outputPath` 且提供 `workdir` 时日志默认落入 `<workdir>/rexp-slurm-%j.out`），提交自动附加 `--output=<logDir>/rexp-slurm-%j.out` 并持久化 `job_meta`（支持运行中与 `sacct` 历史任务的本地/跨节点安全日志尾读），`extraEnv` 通过子进程环境注入且 `--export=ALL,<KEY>` 仅传变量名、剥离 Hub 进程密钥；支持按机器（`-w`）、排除节点（`-x`）、卡型（`--gres=gpu:<type>:<n>`）、精度/互联特征（`--constraint`）、三类作业（`command`/`interactive` 含 `--overlap` 与真实 OS 用户/`experiment` 走前台 `rexp exec`）与单卡 `Drain`/`Resume`；`SingleGpuDrainGuard` 彻底弃用易误报的设备级 NVML `GPU-Util` 与 `POWER`，改用免 DCGM 的真实计算信号（非豁免计算进程、显存占用 `mem > 500 MiB` 及 `nvidia-smi pmon -c 1 -s u` 进程级 `smPct` / `memPct`，即 `SM_ACTIVE` + `DRAM_ACTIVE`）判定非 Slurm 外部占用，再按**外部进程可用阈值**（`plugins.modules.jobs.externalFreeMemMiB` 默认 `16384`、`externalFreeMemPct` 默认 `75`、`externalMaxSmPct` / `externalMaxMemPct` 默认 `5` 且向后兼容旧 `externalMaxUtil` 键，可用 `externalThresholdOverrides` 按 Slurm 节点名或 Hub 节点 id 覆盖；判定函数为 `kernel/contracts.py` 的 `evaluate_external_gpu_threshold`）分为两类：**轻占用**（`light_occupied`：剩余显存 ≥ `externalFreeMemMiB`——总显存不超过该值的卡改按剩余 ≥ `externalFreeMemPct`%——且非豁免进程 `pmon` `smPct` 与 `memPct` 均 ≤ 上限）不 Drain，`gpuOwners[idx].source = "external_light"`，Slurm 照常调度，`rexp-preemptd` 将该卡标为 `DISABLED`（`external_process:<user>_pid<pid>`）不参与无感借卡；**重占用**（`external`）照旧单卡 Drain；显存或进程计算读数缺失、非法或总显存未知一律按重占用处理，两个显存阈值都设为 `null`/`0` 即关闭轻占用判定；配合 `gpuUpdatedAt`/`processesUpdatedAt` 独立时间戳、2-tick 释放防抖及待机单次 `pmon` 安全探针保护非 Slurm 野进程，支持豁免 `rexp-preemptd` 管理的借卡 PID，且严格保护 `manual_exclude:` / `hardware_fault:` 绝不自动恢复。
  - `collectors/{nvidia_smi,hygon_dcu,linux_cpu,win_cpu,health_probe}`：零代理采集与只读体检；`nvidia_smi` 对 `excludedGpus` 输出屏蔽槽位而不丢失计数，`hygon_dcu`（`id="hygon-dcu"`）支持 `accelerator in ("dcu", "amd", "rocm")` 节点，自动加载 `/opt/dtk/env.sh` 并优先调用 `/opt/hyhal/bin/hy-smi`（兼容 `hy-smi` 与 `rocm-smi --json` 回退）执行 `--showuse --showmeminfo vram --showtemp --showpower --showpids --json` + `ps` 解析海光 BW1000（`gfx936` 64GB）与 ROCm 卡指标、进程归属及故障卡屏蔽，写入 `TelemetryStore.update_gpus` / `update_processes`；`health_probe` 同步查询 `pstate`（空载 `P8` PCIe Gen1 正常节能不误报、限频掩码 `0xE8`、兼容 4/8 位 PCIe 域与 V100 Page Blacklist / SRAM Uncorrectable），且对含坏卡节点通过 `-i <healthy>` 避免触发坏卡 NVML 异常。
  - `providers/{static_ssh,slurm_nodes,mock,autodl,scnet,mornai,colab}`：支持本地/SSH 静态节点、Slurm 叠加层、4 节点异构 Mock 与标准库轻封装云算力（AutoDL Standard+Pro 分流、SCNet HMAC + HPC/Slurm 与 `efile` 扩展、MornAI、Google Colab 官方 `google-colab-cli` 封装，全员防 SSRF / 凭据脱敏，无凭据静默降级；`--mock` 模式自动禁用 `colab` 与其余云 Provider）。其中 `SCNetProvider` 提供 `list_regions`（仅返回授权非 `0` 区域 ID/名称，不泄露 token）、`default_efile_home`、`list_hpc_clusters` / `list_hpc_queues` / `list_hpc_jobs` / `submit_hpc_job` / `cancel_hpc_job` 与 `efile_ls` / `efile_mkdir`（路径防 `..` 穿越），`submit_hpc_job` 对 BW1000/DCU 目标默认强制 `ppn >= 15` 防止 4 核 cgroup OOM（除非显式传 `allow_low_ppn=True`）并禁止 `extra_job_info` 覆盖受保护 `GAP_*` 键（`GAP_PPN`/`GAP_DCU`/`GAP_QUEUE`/`GAP_NNODE`/`GAP_WORK_DIR`/`GAP_STD_OUT_FILE`/`GAP_STD_ERR_FILE`/`GAP_ENV_FILE`）。`ColabProvider` 支持可配置 CLI 路径、HTTP/SOCKS 代理注入（`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`）、多账号隔离配置目录（`XDG_CONFIG_HOME`/`COLAB_CONFIG_DIR`）、CCU 余额/消耗率守卫（`colab usage`，`maxBurnRate` 取服务端与请求端最严下界）、每账号单会话并发锁、创建会话最小 `210s` 超时下限（`timeout_s=max(self.timeout_s, 210.0)` 防止截断 `google-colab-cli` 的 503 指数退避重试）及 OpenSSH `ProxyCommand` 生成。
  - `modules/{monitor,health,jobs,nodes_admin,cloud,ai_mcp,colab,account_bindings,preemption,zones}`：统一挂载 `/api/me`、`/api/plugins`、`/api/stream`（`HTTP/1.1` + `Connection: close` + `event: ping`；`/events` 为同一 SSE 流的别名）、`/api/plugins/*`（含 `GET /api/plugins/jobs/:jobId/logs`、`GET /api/plugins/zones/storage`、`/api/plugins/auth/bindings*`、`/api/plugins/auth/link-legacy`、`/api/plugins/cloud/slurm-attachments`、`/api/plugins/cloud/:provider/instances/:instanceId/slurm-{attach,detach}`、`/api/plugins/cloud/scnet/{hpc/*,efile/*}`、`/api/plugins/colab/*`）、`/api/preemption/*`、`/api/ai/{skill,config}` 与原生 Streamable HTTP `/mcp` 路由至 `rexp/hub/http_api.py`（`POST /api/plugins/reload`、`PluginHost.set_enabled(..., False)` 与 `PluginHost.stop_all()` 实时启停并在锁外调用模块 `stop()` 清理后台线程与 SQLite），并同步在 `rexp/hub/mcp.py` 保留 stdio MCP 入口。
  - **自动化云实例接入 Slurm 26.11（`rexp/hub/slurm_cloud.py`，`CloudSlurmManager` + SQLite `cloud_slurm_attachments`）**：将无 `/dev/net/tun`、无 `systemd`、无 `munged` 的容器 Slurm 工作流收敛为 Hub 一等能力。远程容器使用 `AuthType=auth/slurm` + `CredType=cred/slurm`（`/etc/slurm/slurm.key` `0600 slurm:slurm`）、`cgroup.conf` 强制 `CgroupPlugin=disabled`、`slurm.conf` 采用 `proctrack/linuxproc` + `task/none` + `jobacct_gather/none` + `SlurmctldHost=<controllerHost>(127.0.0.1)` 与 `/usr/sbin/slurmd -C` 精确拓扑（`RealMemory * 0.92` 下限 `1024 MiB`），同时自动探测容器实际挂载的 `/dev/nvidia<N>` 渲染双端 `gres.conf` 并写入 `SlurmdLogFile=/var/log/slurmd.log` 启动快速失败校验，保证 `/run/slurm` 与 `/var/spool/slurmd` 归属 `root:root (0755)`，写入 fail-open 钩子桩 `/usr/local/lib/rexp/{prolog,epilog,task_prolog}.sh` 并同步 `syncUsers` 与 Hub `user_node_bindings` 中的 `uid >= 1000` 执行账号；默认 `grantContainerRoot: false`（安全优先：防止多租户容器借助 `sudo` 读取全集群共享 `/etc/slurm/slurm.key`），仅在单租户/受控环境下由管理员显式开启 `grantContainerRoot: true` 并通过 `containerRootUsers` 指定白名单账号授予容器内免密 `sudo`（内核强制 `NoNewPrivs=1` 的容器如 AutoDL 会跳过 `apt-get install sudo` 并为各同步账号自动准备隔离的 `/root/autodl-tmp/rexp-users/<user>` `0700` 本地 NVMe 工作区与软链；Colab 与 SCNet BW1000 严格直接使用平台分配的原始用户，不嵌套 Slurm 用户）；通过 `shell=False` 双向 SSH 隧道（`-L <controllerIp>:<localPort>:127.0.0.1:6818` 与 `-R 127.0.0.1:6817:<controllerIp>:6817`，支持先探直连 TCP 再回退可选 `jumpHost`，或配置 `forceJumpHost: true` 配合必填 `jumpHost` 强制走跳板；启用作业暂存反向转发时，隧道 `-R 127.0.0.1:<hubStageForwardPort>:127.0.0.1:<stageListenPort>` 仅指向隔离的纯暂存下载监听器 `StageDownloadServer`，绝不向容器暴露 Hub 主管理 API）联通控制面，并自动登记 Hub `sshConfigPath`、`slurm.conf`、`gres.conf`、通配 `*` 复制出的 `user_node_bindings` 与 `static-ssh` 遥测主机；重配置前先 `DRAIN` 节点并二次复检活跃作业（查询失败 Fail-Closed 返回 503），bootstrap 异常时通过 `trap` 自动清除容器内 `/etc/slurm/slurm.key`；手动 `slurm-detach` 或后台调和线程检测到云实例 `shutdown`/`stopped`/`terminated`/`missing`（仅在对应云 Provider 无拉取报错时）自动停止隧道并完整清理全部配置、账号绑定与仪表盘节点后重载 `slurmctld`，确保零 `NOT_RESPONDING` 幽灵节点残留。
  - **跨区 Slurm 作业代码/文件暂存与自动分发（`rexp/hub/job_staging.py` + `modules/jobs`）**：针对跨区异构集群与无共享盘/共享盘 Inode 满等场景，融合 SkyPilot 内容寻址引用计数、dstack 解耦拉取与 Ray `.gitignore` + `flock` 并发缓存锁机制。客户端通过 `HEAD/GET /api/plugins/jobs/stages/:stageId` 零上传查重、`POST /api/plugins/jobs/stage` 上传 JSON `files` 或流式 `.tar.gz`（上限 256 MiB 压缩 / 1 GiB 解压 / 10000 文件，带解压字节计数防 pax 内存炸弹、校验后规范重打包防 tar 解析差异并剥离 setuid/setgid 位、严格拦截 Tar Slip / 符号链接 / 硬链接 / 设备节点，同盘 `.tmp` 原子落位）；通过 `stage_owners(stage_id, owner)` 多属主表消除跨用户去重串号与存在性探测，通过 `stage_job_refs` 表 Pin 排队/运行中 Slurm 作业（有 Pin 时拒绝删除返回 `409 STAGE_IN_USE`，GC 绝不提前删除活跃作业暂存包）；`POST /api/plugins/jobs/submit`（及三端一致的 MCP `slurm_submit_job` `stage_id`/`stage_target_dir`/`inline_files` 与 `slurm_stage_files`、CLI `rexp hub slurm stage` / `submit --stage-dir`）签发单作业短时 HMAC-SHA256 下载令牌（仅认 `Authorization: Bearer` 请求头、拒 `?token=` 查询串、经独立 `StageDownloadServer` 隔离监听器提供下载），节点启动脚本以 `umask 077` + 属主/0700 强校验缓存目录 + `mktemp -d` 随机 0700 工作目录 + 私有副本二次 `sha256sum` 校验执行，彻底杜绝 `/tmp` 跨用户代码注入与 TOCTOU；`modules/zones` 同步增加 `df -i` / `statvfs` Inode 探针（跳过只读挂载，结合余量与比例双条件判定 `inodeExhausted`）。
  - `modules/account_bindings`（外部认证多节点账号绑定、旧账号关联与个人 API Key）：复用 `HubStore`（`hub.db`）的 `user_node_bindings` 与 `user_api_keys` 表暴露 `GET /api/plugins/auth/bindings/me`（`viewer+`）、`GET/PUT/DELETE /api/plugins/auth/bindings`（`admin`，含 `hubStatus`/`createCommand` 占位号状态检查：动态识别 Hub 当前运行用户，仅当其非受保护账号且绑定者为管理员时自绑定返回 `ok`，拦截非管理员或他人的同 UID 冲突及 `<1000` 系统账号为 `conflict`）、`POST /api/plugins/auth/bindings/probe-uid`（`admin`，经 SSH/本机探测节点 `id -u`）、`POST /api/plugins/auth/link-legacy`（`viewer+`）与 `GET/POST/DELETE /api/plugins/account-bindings/api-keys`（MCP / REST API 认证；支持 `?all=1` 管理员全量视图与可选 `expiresInDays` 1..365；禁止在 `strategy="none"` 或未认证会话下签发、禁止 `strategy="api-key"` 嵌套签发或吊销，签发/吊销与 `audit_log` 同事务原子提交，校验前以 `^rexp_[0-9a-f]{48}$` 预过滤并强制 `auth_provider == active_auth_id` 与 `account-bindings` 模块启用隔离，`last_used_at` 在释放 `HubStore._lock` 后通过独立短超时连接解耦更新，避免阻塞锁）。`link_legacy_account` 在锁外执行 20 万次 PBKDF2-SHA256 口令校验，加锁后复验 `password_hash`/`enabled` 防 TOCTOU，按 `COALESCE(NULLIF(server_username,''), username) = legacy_server_user` 仅领养该旧用户自有 Linux 账号绑定，强制 1:1 不可变关联及特权账号提权拦截。
  - `modules/colab`（Google Colab 调度与会话管理，`ColabScheduler` + SQLite 持久化）：挂载 `/api/plugins/colab/{status,sessions,sessions/:name/stop,jobs,jobs/submit,jobs/:jobId/logs,jobs/:jobId/cancel}`；支持 `ephemeral`（`colab run -- <script>`）与 `pooled`（`colab ssh -s <session> -- <cmd>` 会话复用 + 后台空闲自动 `stop`）、`allowedScriptRoots` 服务端脚本路径白名单（未配置或越界返回 `403 FORBIDDEN_SCRIPT_PATH`）、严格单账号单会话不变式（异形池化或 `ephemeral` 启动前先停止空闲池化会话；停止失败恢复 `ready` 供重试；启动恢复同时重置 `busy` 与 `stopping`）、会话停止与作业取消均强制 `confirm: true`（停止会话同时校验管理员或创建者且非 `busy`）。
  - `modules/zones`（Zone 共享目录只读探针，`viewer+`）：`GET /api/plugins/zones/storage[?zone=<id>&refresh=1]` 返回每个 Zone 自动挂载的共享目录（默认 `/mnt/zone-shared`，存放模型、数据集、检查点与公共数据）、实时挂载健康（`healthy` 独立挂载点 / `directory_only` 目录存在但非挂载点 / `unmounted` 目录不存在 / `error` 探测失败）、一级只读目录列表（隐藏点文件，最多 `maxEntries` 项）与离线加载环境变量（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`REXP_ZONE_SHARED_DIR=<mountPath>`）。Zone 来源依次为清单 `plugins.modules.zones.zones` 显式配置、节点 `zone` 字段与 Slurm `zone-*` 特征（`cloud` 仅在显式配置时出现）；探测节点优先本地节点，其次运行中且配置了 SSH 的节点（复用 `SshRunner`，`mountpoint -q` + `ls -1F`，全部参数 `shlex.quote`），结果按 `cacheTtlSeconds`（默认 30s）缓存，`refresh=1` 绕过缓存。非法 `zone` 返回 `400 INVALID_ZONE`，未知 Zone 返回 `404 ZONE_NOT_FOUND`，非法 `refresh` 返回 `400 INVALID_PARAMETER`；模块未启用时路由不存在（`404 NOT_FOUND`），前端据此隐藏相关区块。
  - **FastAPI / FastMCP ASGI 适配层（`rexp/hub/asgi.py`，`rexp hub serve --asgi` 可选部署形态）**：`create_hub_asgi_app(...)` 返回 FastAPI 应用，把官方 `mcp.server.fastmcp.FastMCP`（`stateless_http=True`、`json_response=True`）挂在 `/mcp` 与 `/mcp/`（无 307 跳转），工具集与内置 `/mcp` 及 `rexp/hub/mcp.py` stdio MCP 三端共用 `MCP_TOOL_SPECS` 元数据（32 个统一工具，名称/描述/参数键/`ToolAnnotations`/逐请求 `AuthContext` 角色校验与护栏完全对齐）；`_McpAsgiBridge` 入口严格预校验 UTF-8 JSON 并拒绝 `NaN`/`Infinity`/`1e999`（返回 JSON-RPC `-32700` HTTP 400）；`serve_hub_asgi` 强制 `proxy_headers=False` 保留 Hub 自身 `_is_peer_trusted` 判定；ASGI 与标准库 `HubHTTPServer` 对重复 ForwardAuth 身份头及 `X-Forwarded-Proto` 均执行 Fail-Closed 拦截（400/401），非 `/mcp` 路径的 404/405 统一输出 REXP `err_envelope`；`/api/*`（含旧版 `/api/v1/hub/*`）在线程池中委托给同一 `HubKernel` / `HubApi`，`/api/stream` 与 `/events` 输出同一 SSE 流并与 `OnDemandController` 同步访客数，其余路径托管 `web/dist`（防路径穿越、静态资源长缓存）。`serve_hub_asgi(...)` 用 Uvicorn 运行该应用，非回环地址同样要求 TLS 或显式 `allow_http`。依赖 `fastapi>=0.115`、`uvicorn>=0.32`、`mcp>=1.23,<2`；`rexp hub serve` 默认使用标准库 `HubHTTPServer`（`make_hub_server`），传 `--asgi` 切换至 ASGI/Uvicorn。
  - **跨模块权限、日志沙箱、排队改参/等待与无感借卡安全边界**：`rexp/hub/kernel/ownership.py` 统一 `jobs`（`cancel`/`update`/`wait`/`report`）、`colab`（`pooled` 会话复用、`stop_session`、`cancel_job` 锁内校验）与 `preemption`（`submit_borrow` 绑定账号解析、`cancel_borrow` 节点别名归一化）的身份与资源归属判定；`POST /api/plugins/jobs/:jobId/cancel` 的 `onlyIfOwnPending: true` 作为三端 MCP 唯一真源，在服务端核验本人归属与严格 `PENDING` 状态并原子执行 `scancel --state=PENDING`；`POST /api/plugins/jobs/wait` 经共享 `JobWaitBroker` 提供并发限流（每用户 8 / 全局 32 -> `429`）、0.5s 单飞 `squeue` 缓存、批量 `sacct` 终态回收与 ASGI 原生异步等待；显式 `outputPath`/`errorPath` 严禁将用户输入 `workdir` 提升为可信日志根，仅接受管理员配置白名单（`log_dir`、`/scratch`、`/tmp`、`extraLogRoots`），`submitAsUser` 自动生成的默认 `rexp-slurm-<jobId>.(out|err)` 经安全边界校验（含云节点受限 `0700` 目录容错与 `rexp_u<uid>` 属主映射）后读写；`GET /api/plugins/nodes-admin/hosts` 收紧为严格 `admin`-only 且前端 `SystemPage` 仅对管理员发起拉取；Slurm 无感借卡 `prolog.sh` 区分 `TIMEOUT_ERROR` 与 `TRANSPORT_ERROR`（守护进程超时 fail-closed 退出而不盲杀借卡，多卡部分成功自动回滚），`PreemptDaemon.stop()` 停机前同步恢复 `BORROWED_FROM_OWNER` 的 State B Owner 并回收 `env-pgid` 模式下 `setsid` 子进程树，`install-preempt-node.sh` 支持 `--hook-dir`/自动识别 `Prolog=` 目录并先校验 CLI 能力后原子替换钩子。
- **原生 Streamable HTTP MCP 与动态集群 Skill（Stage 2c，`ai-mcp` 模块）**：
  - `rexp/hub/plugins/modules/ai_mcp.py` 仅使用 Python 标准库实现 MCP `2025-03-26` Streamable HTTP（`HTTP/1.1` 持久连接、`POST /mcp` JSON-RPC 2.0 + `protocolVersion` 协商 + `Mcp-Session-Id` 会话、`notifications/initialized` 与 JSON-RPC Response 返回无 `Content-Type` 的 `202` 空体、`GET /mcp` 返回 `405 Allow: POST, DELETE`、`DELETE /mcp` 返回 `204`），默认启用且可通过 `plugins.yaml` 中 `plugins.modules.ai-mcp.enabled: false` 实时热禁用。
  - 进程内直接路由 32 个统一工具（只读 15 项 `viewer`+ 含 `slurm_job_logs`、`slurm_container_images`、`slurm_wait_jobs`、`preemption_status`、`zone_storage_info` 及 `scnet_hpc_queues`/`scnet_hpc_jobs`/`scnet_efile_ls`；写入 11 项 `writer`/`admin` 含 `slurm_stage_files`、`slurm_import_container_image`、`slurm_update_job`、`slurm_reserve_node`、`preemption_submit_borrow`/`preemption_cancel_borrow` 及 `scnet_hpc_submit`/`scnet_hpc_cancel`；管理员 6 项 `admin` 含单卡 Drain/Resume、`zone_storage_update`/`zone_storage_reset` 及 `cloud_slurm_attach`/`cloud_slurm_detach`）；所有 MCP 工具在校验前经 `normalize_tool_arguments` 自动完成 schema 驱动的 `camelCase <-> snake_case` 双向参数别名归一化（冲突重复参数与未知参数均按 JSON-RPC `-32602` 拒绝，标准库 HTTP、FastMCP ASGI 与 stdio 三端行为一致）；`slurm_cancel_job` 对本人且状态为 `PENDING` 的作业支持直接取消（无需 `confirm=true`），对运行中或他人作业仍强制 `confirm: true`；`slurm_submit_job` 支持多节点候选集合 `candidate_nodes`（自动翻译为分区 `--exclude` 实现任一空闲即跑）、`project` 项目标签（配合 `slurm_reserve_node` 防止多项目抢卡）以及 Enroot + Pyxis（`spank_pyxis.so`）容器参数（`container_image`、`container_mounts`、`container_workdir`、`container_writable`、`container_remap_root`、`container_name`、`container_save`、`container_mount_home`），并与 `stage_id`/`inline_files` 无缝组合（宿主机先拉取并校验 SHA-256 解压到 `$REXP_STAGE_DIR`，再通过 `srun --container-mounts=...` 读写挂载进容器并以 `env -u LD_PRELOAD bash -lc` 隔离宿主预加载库；当 `workdir` 位于尚未创建的 `stage_target_dir` 内时 `sbatch` 自动降级 `--chdir=/tmp` 与默认 `--output=/tmp/rexp-slurm-%j.out`）；`slurm_jobs` 附带 `project`、`container` 与每作业实时 GPU `gpuSmPct`/`gpuPowerW`/`gpuMemUsedMiB`/`gpuMetrics`；`slurm_capabilities` 暴露节点 `reservedProject`、`envProfile` 及 `containerSupported`/`containerRuntime`（云嵌套容器与 Windows/WSL2 节点自动标记为不支持，提交时快速返回 `400 CONTAINER_UNSUPPORTED_ON_NODE`）；`slurm_stage_files` 逐文件返回 `md5` 与 `sha256`；`zone_storage_info(zone?, refresh=false)` 为只读工具（`readOnlyHint`），返回与 `GET /api/plugins/zones/storage` 相同的报告，动态 `SKILL.md` 同时渲染 Zone 共享目录表并要求作业优先以 `HF_HUB_OFFLINE=1` 从共享目录离线加载；`scnet_hpc_submit` 保留 BW1000 `ppn >= 15` cgroup OOM 防护；`preemption_cancel_borrow`、`scnet_hpc_cancel`、`zone_storage_reset` 与 `cloud_slurm_detach` 强制要求 `confirm: true`；严禁向 MCP 暴露云实例释放（`release`）或云电源破坏操作；`/mcp` 与 `/api/ai/*` 统一走 `PluginHost.authenticate`（与 `none` / `forward-auth` Fail-Closed 策略一致）。
- **事件触发式透明单卡借还子系统（`rexp/preempt/` + `tools/slurm-preempt/`）**：
  - **零 Slurm C 源码补丁与云容器可选支持（默认关闭）**：保持上游 Slurm 26.11 + `cgroup/v2` 原样，通过 `Prolog` / `Epilog` / `TaskProlog` 钩子与节点级守护进程 `rexp-preemptd`（SQLite WAL 持久化与启动崩溃恢复）实现透明借卡；`CheckpointExecutor` 在缺少 `CAP_SYS_PTRACE` 的容器环境下自动按目标 PID 的 `(uid, gid)` 同 UID 降权执行 `cuda-checkpoint`（`extra_groups=[]`），使无 `CAP_SYS_PTRACE` 的 AutoDL 等云容器也能原生完成 State B 显存卸载与恢复；`slurmCloud.enablePreemption` **默认严格为 `false`**，仅在显式开启时才通过零外网离线包与纯标准库 `rexp.preempt.standalone_cli` 自动装配云容器 `rexp-preemptd`（`env-pgid` 模式 + 非零 `/dev/nvidia<N>` 映射）并在卸载时先优雅恢复 Owner 再停机。
  - **`LD_PRELOAD` CUDA Driver 拦截门（`rexp/preempt/c/librexp_gpu_gate.c`）**：进程以严格只读方式映射 64 字节 `RexpGateShm`（`0=ACTIVE`、`1=LENT_OWNER`、`2=FROZEN_BORROWER`）；x86_64 下使用编译期只读 `.text` 静态跳板表（2048 槽位，快路径 ~1.5ns 且零寄存器破坏，支持 `dlsym` + 递归 `cuGetProcAddress`/`cuGetProcAddress_v2` 拦截及 `flags=0`/`flags=2` 去重，内置 `pthread_atfork`）；仅在实际调用 `cuMemAllocManaged`/`cuIpc*`/`cuCtxEnablePeerAccess`/`ncclCommInit*` 时一次性上报 `UNSUPPORTED` 禁用 State B 借出（绝不在符号解析期误报）。
  - **严格事件触发归还**：`IdleCycleTracker` 仅用于借出侧防 DataLoader 抖动与周期自适应阈值（永不主动提前归还）；归还仅由 Owner CUDA 调用（`gate.sock` + 内核 `SO_PEERCRED` 校验）、Slurm `Prolog` 或管理员 `/api/preemption/reclaim` 触发；强制执行 Host `MemAvailable` 安全裕量、WSL2 熔断、NVIDIA `#53` suspend-before-kill 与 `#66` `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`，冻结恢复严格遵守 `SIGCONT -> restore -> unlock -> borr_shm=0`。
  - **Enroot + Pyxis 裸金属容器化执行（`slurm.py` + `jobs.py` + `tools/slurm-preempt/50-rexp-task-prolog.fstab`）**：通过 `env -u LD_PRELOAD NVIDIA_VISIBLE_DEVICES="${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-void}}" srun --ntasks=1 --container-image=... -- env -u LD_PRELOAD -u CUDA_VISIBLE_DEVICES sh -c ...` 防止超线程 `CR_Core_Memory` 节点重复拉起任务、按 `gpuCount` 精确隔离/透传 GPU 设备、消除非零物理卡 `CUDA_VISIBLE_DEVICES` 错位与宿主 `LD_PRELOAD` glibc 冲突并兼容无 `bash` 极简 OCI 镜像；用户 `extra_env` 与 Hub 内部 `_internal_env` 严格分离（拦截 `ENROOT_*`/`PYXIS_*`/`REXP_STAGE_*`/`REXP_PREEMPT_*`/`REXP_GATE_*`/`NVIDIA_*`/`CUDA_VISIBLE_DEVICES`），且 `task_prolog.sh` 仅读取 root 拥有的 `/etc/rexp/preempt.env` 绝不信任作业环境变量；容器作业 Slurm `--comment` 自动携带 `:container=1`，`prolog.sh` 识别后以 `--reserved-only` 注册（`lending_eligible=False`），杜绝单卡容器与 `rexp-preemptd` 无门控 VRAM 撞车；在启用 `TaskProlog` 的节点通过 Enroot fstab 只读挂载最小 POSIX no-op `task_prolog_container.sh`，配套集群无关的真实硬件验收套件 `tools/live_hardware_test.py`。
  - **三端单一事实源 MCP、采集与云算力加固**：`ai_mcp.py` 的 `MCP_TOOL_SPECS` 作为唯一真相源，动态生成 FastMCP ASGI（`asgi.py`）与 Stdio（`mcp.py`）工具注册；32 个工具对外暴露干净单命名 `inputSchema`（与 `required` 1:1 对齐，零别名冲突），服务端前置统一执行 `validate_mcp_tool_arguments`（透明兼容 `camelCase <-> snake_case`、严禁 `bool -> int` 强转、三端统一返回 JSON-RPC `-32602` 且 ASGI 完整逐项处理 JSON-RPC batch 不丢请求）；NVIDIA 采集/体检/DrainGuard 共享 `_nvidia_cmd.py`（支持 `/opt/bin/nvidia-smi`、Windows `cmd.exe /d /c` 与 `-i <healthy_csv>`）；`hygon_dcu.py` 增加引号感知 JSON 缺逗号自愈与根对象强校验；`SingleGpuDrainGuard` 恢复前执行 CAS 二次校验（`resume_gpu(..., expected_reason_prefix="external_process:")`）保护 `hardware_fault:`/`manual_exclude:`，Windows WDDM 在 `pmonAvailable=False` 或显存未知时 Fail-Closed；`rexp-preemptd` 跨所有状态清理死 Owner、提供有界停服 `stop()`、原子 `prolog-claim`/`release-by-job-id` 与 64 槽位 `REXP_UNSUP_SLOTS`；`CloudSlurmManager` 引入 `SshTransportSpec`（含 `0700` `ProxyCommand` 包装脚本与 `capabilities.slurmAttachable` 能力发现吸纳 Google Colab 一等公民接入及 `ColabScheduler` `slurm_attached` 租约防误杀）、GPU UUID 多卡映射与代际标签 SWR 缓存防误卸；前端 `web/` 落地三层 `ErrorBoundary`、`telemetryStore` 拆分 + 结构共享恢复 `NodeCard` `React.memo`、统一遵守 `manualPaused` 的 `usePolling`、容器 `.sqsh` 删镜像与导入进度追踪，以及 `ui_smoke.cjs` `MutationObserver` 空闲渲染预算 + 401/503 故障注入测试；CI `build-slurm-debs.yml` 增加干净容器 `apt`/`ldd`/`spank_pyxis.so` 验收，`ci.yml` 与 `publish.yml` 覆盖 Python 3.10 全量分片发现与 `blackbox-e2e`。
  - **Hub 微内核集成**：`CudaCheckpointPreemptionPlugin` / `MockPreemptionPlugin` 实现 `PreemptionHook`（`id="cuda-checkpoint"`），本地节点直连 `control.sock`、远端节点复用 `SshRunner` 调用 `rexp preempt ... --json`（零新增节点 TCP 端口），并在 `TelemetryStore` 上叠加可选 `GpuMetric.preemption` 字段及向 `SingleGpuDrainGuard` 注入借卡 PID 豁免。
  - `GET /api/ai/skill` 依据实时 `slurm_capabilities`（含节点按卡型可用数 `availableGpuTypes` 与 `gpuTypeFeatures`）动态渲染脱敏 `rexp-cluster` `SKILL.md`（零 RFC1918 私网 IP、零凭据），支持 `Accept: text/markdown` 与 `?format=json`；`GET /api/ai/config` 对 `Host` / `X-Forwarded-Proto` 做白名单校验防注入，返回 `authRequired`（`active_auth_id != "none"`）及 `claude` / `codex` / `agy` 接入片段与 Skill 安装命令（当 `authRequired: true` 时自动包含 `Authorization: Bearer <YOUR_REXP_API_KEY>` 引导）。

### 统一 Web 前端（Stage 2b：`web/` 插件化页面，移除过渡期 Node `monitor/`）

`web/`（React 19 + Tailwind v4 + motion/react）是唯一前端，由 `rexp hub serve` 直接托管（`REXP_WEB_DIST` → 包内 `rexp/hub/web` → 仓库 `web/dist` 依次查找），支持哈希路由（`#/monitor`、`#/jobs`、`#/storage`、`#/cloud`、`#/system`）与 `npm --prefix web test`（Node 22 内置 `node:test` 白盒单测）。过渡期的 Node.js `monitor/` 服务端与其旧用例已整体删除，全部接口由 Python 微内核提供（`/api/me`、`/api/plugins`、`/api/stream`、`/api/plugins/*`）。

- **前端插件注册表**（`web/src/lib/plugin-registry.tsx`）：每个页面是一个 `UiPlugin`，注册顶层导航（`NavItemDef`，可带手机端短标签 `shortLabel`）或插槽（`node-card-badges` / `node-card-actions` / `node-detail-tabs`），壳层（`web/src/shell/AppShell.tsx`）不感知具体业务，并以服务端时间戳对齐时钟偏移、监听 `event: ping` 心跳及标签页隐藏时暂停轮询定时器。内置：`monitor`（节点监控）、`health`（节点抽屉「硬件体检」页签）、`jobs`（作业与选卡 + 实时日志弹窗 `JobLogsDialog`）、`storage`（共享存储，支持多级只读目录浏览、HF 缓存分组、磁盘容量与管理员在线配置编辑）、`cloud`（云算力 + Google Colab 调度面板）、`system`（插件与节点，含个人 API Key 生成/吊销与 MCP 接入配置）。
- **复用的成熟前端库**：趋势图 `web/src/components/HistoryChart.tsx` 封装 `uplot`（Canvas 2D；固定高度外框先占位，ResizeObserver 驱动 `setSize`，无布局跳动；画布只在新数据、尺寸变化、悬停与主题切换时重绘，无动画循环；主题色由 `getComputedStyle` 读取 `--gh-*` 变量并在 `data-theme` 切换时重绘；十字线吸附最近采样点，`←/→` 键逐点查看，悬停时间戳固定、实时数据滚动不移位）；弹窗 `web/src/components/ui/Dialog.tsx` 封装 `@radix-ui/react-dialog`（焦点锁定与关闭后焦点归还、其余页面 `aria-hidden`、`Esc` / 点按遮罩关闭、`react-remove-scroll` 锁定滚动；标题统一用 `DialogTitle` 绑定 `aria-labelledby`；遮罩本身为滚动容器、面板 `my-auto`，超高面板从顶部开始滚动不被裁切；遮罩为纯色半透明，无 `backdrop-filter`）。
- **共享词汇**（`web/src/lib/fleet.ts`）：区域（Zone A / Zone B / Zone C 独立网（独立隔离网络区域，仅在有节点归属时出现在监控区域筛选中）/ 云端；具体区域显示名可通过本地配置 `plugins.modules.monitor.zoneLabels` 动态下发至快照 `zoneLabels` 覆盖，不将物理位置硬编码入公开仓库）、能力标签（FP16/BF16/FP8/FP4/NVLink/P2P、显存档位，支持异构节点按卡型 `gpuTypeFeatures` 精准过滤）与每卡调度角色 `gpuRole()`（空闲 / 轻占用 / Slurm 作业 / 野进程 / 僵尸卡 / 已排除 / 故障屏蔽；轻占用 = 外部进程在可用阈值内，计为可调度但不算空闲，不判野进程也不判僵尸卡），节点监控、悬停卡片、抽屉与选卡器对同一张卡给出同一结论，规则与 `store.py` / `drain_guard.py` 一致；故障屏蔽卡与 `*_faulty` 卡型永不计为空闲或容量。
- **节点监控**：区域 × 状态（全部 / 有空闲 / 满载 / 需关注，含硬件严重告警与 Slurm DOWN/DRAIN）组合筛选；GPU 显存条（色块高度 = 已用显存 / 总显存，颜色深浅 = 算力）叠加轻占用（灰色虚线框 + 真实显存填充 + 中性文字「轻占用」，`data-gpu-state="light"`；悬停卡片与抽屉写明「轻占用，剩 XX.X GiB，进程 (PID …)，达可用阈值，允许 Slurm 调度（不触发无感借卡）」，图例悬停显示当前可用阈值）、野进程、僵尸卡、已排除（斜纹 + 禁止图标）与故障屏蔽（红色交叉斜纹 + 扳手、无显存填充）；「有空闲」把轻占用卡计为可调度，主机无空闲卡但有轻占用卡时卡片显示「N/总数 轻占用」；「可用显存」筛选（不限 / ≥8G / ≥12G / ≥16G / ≥24G / 自定义 GiB）只保留至少一张可调度卡（未屏蔽、未排除、未撤下）实时剩余显存达标的主机，离线、待机、仅 Slurm 计数与读数过期的主机一律按不满足处理，并在筛选说明中写明「实时可用显存 ≥ X GiB，已排除无实时遥测的待机节点」；节点抽屉展示能力标签、每卡「物理 # / Slurm #」编号与归属作业进度，并可就地「手动排除 / 恢复调度」（调用 `POST /api/plugins/jobs/nodes/:node/gpus/:idx/drain|resume`，`indexSpace=physical`，toast 撤销；非静态 `hardware_fault` 卡支持管理员二次确认强制恢复，静态 `excludedGpus` 需在主机配置中解除）；抽屉概览另有「Zone 公共目录」区块：该节点所属 Zone 的共享目录路径（一键复制）、挂载健康徽章、一级目录（点按复制完整路径）、探测节点与「复制离线变量」（`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 REXP_ZONE_SHARED_DIR=…`）；不属于任何带共享目录 Zone 的节点（如云实例与 `zone-cloud` 节点）不显示该区块。
- **作业与选卡**：候选机器按共享 GPU 轴对齐成条，需求卡数为分界线；硬条件不满足的机器进入带原因的收纳区（一键放宽）；「实时显存」条件（不限 / ≥8G / ≥12G / ≥16G / ≥24G / ≥30G / 自定义 GiB，位于「显存档位」下方）只计实时剩余显存达标的空闲 / 轻占用卡：无实时遥测的机器以「无实时显存遥测（待机/仅 Slurm 计数）」、单卡总显存都不够的机器以「单卡显存最多 N GiB」进入收纳区，两者一键放宽即去掉该条件；Slurm 没有按剩余显存调度的参数，这些机器在预览与提交时合并进 `--exclude`（已指定的机器不排除），命中机器另有低于阈值的轻占用卡时启动面板单行提示「Slurm 仍可能分到它」；排序为 已指定 → 可用卡数 → 单卡最大剩余显存；实时显示与后端 `build_sbatch_argv` 同序的 `--partition/--nodelist/--exclude/--gres/--constraint`；三种模式（任意命令 / 交互开发卡 / 规范实验）显式提交；队列按 运行中 / 排队中 / 已结束 分栏，展示通过 `POST /api/plugins/jobs/<job_id>/report` 或 `scontrol update JobId=$SLURM_JOB_ID Extra=...` 上报的进度与指标，取消需二次确认。可用卡数 = Slurm 未分配 ∩ 遥测空闲：异构节点（如 2×4090 + 2×5090）按 `/api/plugins/jobs/capabilities` 的 `availableGpuTypes[卡型]` 精确计数，卡型按规范化全等匹配（`4090` = `rtx4090` ≠ `rtx4090d`）；「野进程 −N」只在该卡型上真实存在野进程时出现；无逐卡遥测（待机 / 纯 Slurm 节点 / 型号名对不上 GRES 类型）时回退到 Slurm 计数而非归零；整机 `DRAIN` / `DRAINING` / `DRAINED` 进入收纳区（单卡排空的 `DEGRADED` 仍可调度）；卡数减到 0 时同时清空卡型（仅 CPU 作业）。候选图下方的「Zone 公共目录」条读取 `GET /api/plugins/zones/storage`（各页面共享一次请求、60s 内复用、无轮询，「刷新」带 `refresh=1`），每个 Zone 一行：挂载健康徽章、共享目录路径与复制、一级目录（最多 6 个，余数显示 `+N`）、「复制离线变量」，并标出当前候选节点所在的 Zone；旧 Hub 无该模块（404 / 405 / 501）时整条隐藏。
- **云算力**：AutoDL / SCNet（含 BW1000 HPC 与 `efile`）/ MornAI / Google Colab 状态与余额（仅对已配置账户请求钱包）、按计费状态分栏的实例（AutoDL `non_gpu` 归为无卡运行不计入 GPU 计费）、SSH 复制；开机 / 无卡开机 / 关机立即生效带撤销，释放需输入实例名确认；管理员可对运行中的云 GPU 实例一键「接入 Slurm」并展示节点名 / 分区 / 隧道端口状态条，或经弹窗二次确认「移出 Slurm」（`confirm: true`）。
- **插件与节点 / AI CLI 集成**：页面顶部的「AI CLI 集成」卡片读取 `GET /api/ai/config`，常显 MCP 接入地址（一键复制），把 32 个工具（只读 15 / 写入 11 / 管理员 6）按 只读 / 写入需确认 / 管理员 画成一格一工具的分层条与泳道（按当前账号角色标出不可用的层，点按工具名看用途），并单列「已禁止 AI 触发」（云实例释放 / 开关机）；Claude Code / Codex CLI / Antigravity / 动态 Skill 分段切换真实接入命令或 `mcpServers` JSON；展开时才请求 `GET /api/ai/skill?format=json` 预览并复制当前集群的脱敏 `SKILL.md`。模块未启用（404）时显示待机说明。插件徽章同时认 `running` / `active`，状态全部中文化；主机保存仅当前会话热重载（`persist=False`）。
- **零空闲 GPU 红线**：无常驻 `backdrop-filter`、无 `background-attachment: fixed`、无无限动画（状态点静态）；实时数值只用 CSS `transform` + `React.memo`，弹簧动效只在交互瞬间；uPlot 画布无动画循环，只在数据 / 尺寸 / 悬停 / 主题变化时重绘；Radix 遮罩为纯色半透明。
- **CI**：`frontend-build` 产出 `web/dist`；`ui-smoke` 复用 `python-tests` 的 `.venv` 缓存，以 `python -m rexp hub serve --mock --monitoring-mode always` 托管该产物，运行 `tools/ui_smoke.cjs`（Playwright）采集桌面（1440px）与移动端（390px）截图并断言 0 console error、0 page error、0 个 4xx/5xx 请求、v2 排版修复项、异构节点按 `rtx5090` 筛选不误报野进程、外部进程轻占用、「可用显存」与「实时显存」筛选（含 `--exclude` 映射、390px 无横向溢出与零空闲 GPU 违规）、AI 集成卡片（32 工具 15/11/6 分层、接入片段、SKILL.md 预览「Available MCP Tools (32)」且无私网 IP、390px 代码框不溢出）、容器环境（Enroot / Pyxis）面板与镜像导入闭环、云卡接入 / 移出 Slurm 闭环（含监控页归属「云端」验证）、「Zone 公共目录」（`#/storage` 与节点抽屉/作业页条带）、uPlot 趋势图与 Radix 弹窗；`package-verify` 与 `ui-smoke` 并行执行不互相阻塞。`frontend-build` 先校验 `web/package-lock.json` 是否锁定了 `web/package.json` 的全部依赖：一致时 `npm ci`；不一致时发出 `::warning`、改用 `npm install` 并上传重新生成的 `web-package-lock-<sha>` 产物（发布工作流 `publish.yml` 仍严格 `npm ci`，发布前需提交该锁文件）。
