# Schema 说明

### 终端展示时间与资产占用

原始数据库、manifest、MCP 和 --json 仍用带时区偏移的 ISO 时间。
终端递归转换记录中的 *_at、at、timestamp 字符串，按 platform.yaml 的 timezone 输出
YYYY-MM-DD HH:MM:SS；原对象与文件不修改，无时区旧数据不猜测偏移。
资产读取的 size_bytes 表示当前已记录的占用：downloading/failed 从 size_bytes 和
 download.downloaded_bytes 取较大值，兼容旧 manifest 的 size_bytes=0；不扫描目录。
进度监测及最终成功/失败均更新 size_bytes 与 download.downloaded_bytes。
资产 description 是跨项目属性，不绑定 run；CLI 改说明不触发下载。


0.2.1：节点新增可空 `accelerator_probe_error`，SQLite 使用增量迁移。Tune counts/trials 新增 CANCELLED 展示状态；父任务终止且实际进程退出后，从旧快照投影终态，不改写 Ray checkpoint。CPU-only runtime 的 `accelerator_backend` 为 cpu。

Handfree REXP 插件通过 SSH 调用被控端 `rexp platform info --json`。返回值中的
`platform_root` 必须与该连接配置的绝对 `platformRoot` 一致；否则插件拒绝上传。
`connectionName` 只由 Handfree 的 SSH 主机配置解析，不是平台事实 schema 的字段。
本分支不使用 HTTP 监听配置。旧 `~/.rexp/config.yaml` 中的 `server`
会在首次读取时移除；旧 `configs/platform.yaml` 中的 `server` 也会在加载时移除。
新初始化不再生成这些字段；旧 `platform_repo` 字段也会在加载时清除。

## 平台事实（`rexp platform info --json`，schema_version 0.2）

```json
{
  "schema_version": "0.2",
  "platform_runtime": {"python_version": "3.14.7", "python_executable": "/path/to/base/bin/python"},
  "node": {"hostname": "host", "gpu_name": "GPU", "gpu_count": 1, "gpu_driver": "595.91", "gpu_devices": [{"index": 0, "uuid": "GPU-...", "name": "GPU", "memory_mb": 22528}]},
  "auto_evaluate": false,
  "node_policy": {"max_gpus_per_run": 1},
  "default_experiment_environment": {"name": "default", "registered": false, "uses_platform_runtime": true},
  "environments": [{"name": "py312", "python": "/path/to/py312/bin/python", "python_version": "3.12.14", "torch": "2.x", "cuda": "13.0", "cuda_available": true}]
}
```

示例省略了其余硬件、调度和资产字段。`node` 不含 Python/PyTorch/CUDA 运行时字段；
`environments[].cuda` 是该环境中 PyTorch 的编译 CUDA 版本，`cuda_available` 是实际探测结果，
未知时为 `null`。平台 Python 不需要 PyTorch。未注册名为 `default` 的实验环境时，
未指定 `environment:` 的实验使用平台 Python。
`gpu_devices[]` 给出每张卡的编号和显存；平台调度器按单卡独占分配，
`run show` 的 `allocated_gpu_ids` 显示本次分到的物理编号。声明 `gpu_count: 0`
的 CPU 实验不可见 GPU。`min_vram_gb` 是每张所需卡的最低显存，
不是多卡显存相加。`node_policy.max_gpus_per_run` 为普通单 run 的 GPU 上限（Ray 搜索按每 trial 检查）；`null`
表示不设上限。超过上限的 run 等待资源并显示原因，不会占用多张卡。
如果已注册 `default`，但它的解释器无法解析，实验会等待资源修复，不会回退到平台 Python。

项目名与版本名必须是单个目录名，不能包含路径分隔符；项目上传文件的相对路径必须留在该项目目录内。

## 平台配置 configs/platform.yaml

```yaml
platform_root: D:\ResearchPlatform
node_id: dorm-5060ti
timezone: Asia/Shanghai
poll_interval_seconds: 2.0
heartbeat_timeout_seconds: 30.0
stop_timeout_seconds: 120.0
default_estimate_minutes: 30.0
auto_evaluate: true
platform_version: 0.1.0  # 写入时为安装包版本；加载时若与当前安装版本不一致会自动同步（升级后无需手改）
git_commit: abc1234
```

## 资产清单 models_store/<name>/asset.yaml、datasets_store/<name>/asset.yaml

```yaml
kind: model            # model | dataset
name: llada-8b
source: local          # local | modelscope | huggingface
repo_id: GSAI-ML/LLaDA-8B-Instruct   # 下载来源；local 时为空
description: ""
added_at: "2026-08-31T09:00:00+00:00"
updated_at: "2026-08-31T09:00:00+00:00"
status: ready          # ready | downloading | failed
download:              # 仅 --repo-id 下载期间/之后有值
  started_at: "..."
  finished_at: "..."   # 完成后
  downloaded_bytes: 0  # 进度（字节）
  total_bytes: null
  message: "downloaded 123 bytes"
  error: null          # failed 时带原因
  endpoint: https://hf-mirror.com  # Hugging Face 下载时实际选择的端点
attempts: []          # 原名 retry 前各次失败的下载记录（含原 error）
size_bytes: 17179869184
file_count: 6
```

`platform_facts` 顶层新增 `models[]` 与 `datasets[]`（每项含上述字段 + 绝对 `path`）。

## 项目依赖清单

`research/<project>/<version>/requirements.txt` 可声明普通 PEP 508 包及版本约束。
`rexp project deps check ... --environment <name>` 返回目标 `python`、清单 `sha256`、
逐项 `satisfied/missing/version_conflict/skipped`、
`active_runs` 和 `scheduler_status`。`install` 必须携带相同 SHA-256 与 `--yes`；
调度器运行时或目标是平台 Python 时拒绝安装。安装记录保存在
`PLATFORM_ROOT/.platform/dependency-installs/`。

## 节点配置 configs/nodes.yaml

```yaml
node_id: dorm-5060ti
max_gpus_per_run: 1   # 可选；这台机器一个 run 只能使用一张卡
schedule:
  enabled: true             # 每日时间限制开关，不是实验调度器启停状态
  timezone: Asia/Shanghai
  latest_run_time: "23:00"     # 每日运行截止时刻，不是上次执行时间，属节点配置
  pause_before_minutes: 5      # 23:00 前 5 分钟开始优雅暂停
environments:
  default:
    conda_env: llm-platform
    description: 文本模型推理与评测；标准 attention；按项目依赖检查兼容性
  dream-env:
    conda_env: dream
```

`conda_env` 与 `python`（显式解释器路径）二选一或都给；`python` 优先。
`description` 是可选的人工用途说明；Agent 登记新环境时应填写简短中文用途、适用场景和已知限制。
旧环境缺失为 `null`，终端显示 `—`；`env update` 仅修改此字段。

环境事实（`platform info`、`env list --json`）在 schema 0.2 上兼容增加：
- `key_packages`：实测常用依赖 `{规范化包名: 版本}` 摘要，含已安装的 torch、transformers、numpy、
  accelerate、datasets、huggingface-hub、safetensors、peft、bitsandbytes、flash-attn、vllm。
  `null` 表示尚无可用清单，`{}` 表示清单中无这些包；不能据摘要推断其他包未安装。
- `detected_at`：最近一次探测尝试时间（UTC ISO），旧数据可能为 `null`。
- `package_inventory_error`：解释器或包清单探测错误，无错误时为 `null`。
- `env show --json` 额外提供 `packages` 完整 Python 发行包版本映射，未知时为 `null`。

SQLite `env_cache` 自动增加 `packages`（JSON TEXT）和 `package_inventory_error`（TEXT）两列，
保留已有记录。实测版本存缓存，不将整份包清单写入 `nodes.yaml`；`--refresh` 同步更新探测。
Python 包清单不包含 Conda 非 Python 库、驱动或系统依赖，兼容性仍须按项目要求验证。
同名包在多个搜索路径中出现时，清单与依赖检查按解释器搜索顺序取优先版本；不会被继承环境的版本覆盖。
`max_gpus_per_run` 可用 `rexp node gpu-limit --max-per-run 1` 设置；默认 `null`。
运行时间在 SQLite 和 `rexp runs --json` 中是带偏移的 UTC ISO 时间；
`rexp runs` 终端默认最近 30 条，可用 `--limit N` / `-n N` 指定数量或 `--all` 查看全部。
`rexp runs` 的终端与 JSON 列表均按提交时间从新到旧排序，同一秒按实际提交顺序倒排。
`rexp runs --json` 默认完整历史；显式 `--limit N` 时仅返回最近 N 条匹配记录，JSON 结构不变。
CLI `rexp runs`、`rexp run show` 及 JSON 的 `submitted_display` 按 `configs/platform.yaml` 的时区转换，显示为
`YYYY-MM-DD HH:MM:SS`。

## 实验配置（YAML，顶层 `experiment:` 可选）

```yaml
experiment:
  description: "测试缓存进入休眠的时机，比较第 8/16/24 层的状态信号。"
  total_samples: 1000            # 预计处理的样本数；与进度计数单位一致
  name: kv_temporal_locality
  version: 1
  seed: 42
  domain: [dlm, kv-cache]
  environment: llm-platform      # 可选；省略则用节点 default 环境
  estimated_minutes: 120          # 可选，调度窗口判断用
  target:
    node: dorm-5060ti             # 或 auto；默认 auto，且默认不迁移
  resources:
    gpu_count: 1
    min_vram_gb: 16
    cpu_cores: 4
    ram_gb: 16
  model: {provider: llada, name: LLaDA-8B, checkpoint: models_store/llada}
  dataset: {provider: local_jsonl, path: datasets/example.jsonl, max_samples: 100}
  generation:
    steps: 20
    batch_size: 1
    max_length: 512
  checkpoint:
    enabled: true
    interval_samples: 10        # 示例间隔，按保存开销和重算成本设计；由实验脚本触发
  save:
    kv:
      enabled: true
      mode: selected             # none | summary | selected | full
      layers: [0, 8, 16, 24]
      steps: all
  evaluation: [kv_error, accuracy]
  analysis: [analyze]
```

`experiment:` 顶层键存在时自动解包；字段允许 extra，实验代码通过 `config.generation` 等读自定义项。
新提交必须提供非空 `description`（最多 500 字符）和正整数 `total_samples`；
它们分别描述本次运行的目的及预计样本数。脚本的 `ctx.checkpoint(progress, ...)`
应以已处理样本数为 `progress`，才能显示准确的剩余数。旧配置快照仍可读取，
缺失字段的历史 run 保持为空，不推测其样本数。

## Run 记录（SQLite runs 表）

run_id / project / version / experiment_name / description / total_samples / status / target_node / environment / seed /
config_snapshot / resources(JSON) / submitted_at / started_at / finished_at / pid / exit_code /
error_message / wait_reason / git_commit / prev_run_id / progress / checkpoint_meta /
heartbeat_at / python_executable / evaluation_results / resume_requested。

## Run 目录

```
runs/<project>/<version>/<run_id>/
├── metadata/    config.yaml + provenance.json + environment.json
├── logs/        experiment.log + runner.out/err
├── checkpoints/ ckpt_<progress>.json/.pt + manifest.jsonl
├── artifacts/   *.json / *.pt / 其他实验产物
├── evaluation/  metrics.json
└── analysis/    summary.json + plots/
```

## Run 存储清理

`rexp run clean ID [--yes] [--json]` 与原生 MCP `clean_run(run_id, confirm=false)` 共用服务。
`checkpoints/`、`artifacts/` 的全部内容是固定清理范围，保留目录外壳；不新增实验 YAML 字段，
旧 run 也可清理。数据库记录、研究项目脚本/配置及 metadata/logs/evaluation/analysis 保留。
实验设计约定原始采集/临时中间数据在 artifacts、断点在 checkpoints，需保留的指标与报告在
evaluation/analysis，不得把大体积原始数据放入保留目录。

返回 `{schema_version:1,run_id,run_dir,dry_run,eligible,blocked_reason,entries,bytes,
disk_bytes_estimate,preserved,warning}`。entries 固定为 checkpoints 与 artifacts 两项，各有
`path,exists,bytes,disk_bytes_estimate,files`。统计不读取文件内容；磁盘估计不承诺实际释放量。
执行成功额外返回 `cleared_directories,audit_log`；缺失任务、非法状态或删除失败报错。
`run show --json` 增加 `storage_cleanup`，返回最近 20 条清理事件，无记录为空数组。
事件存于 `metadata/storage-cleanup.jsonl`，含 `operation_id,at,state,run_id,entries`；
state 为 started/completed/failed，后两者有 `cleared_directories`，失败还含 error。
失败可能已经部分删除，cleared_directories 仅列完全清空的目录；失败目录不保证完整保留。

仅允许 COMPLETED/FAILED/CANCELLED 且 runner 进程组已退出的任务；清理、评测、分析对同一
run 互斥。清理后实际 checkpoint 文件不存在，查询不得再声称有有效断点；历史进度仍保留。

## 进度与启动恢复

`ctx.report_progress(progress)` 只更新 run 的 `progress` 和 `heartbeat_at`，
不会生成 checkpoint 文件或修改 `checkpoint_meta`。
`ctx.checkpoint(progress, payload)` 才保存断点；恢复依赖完整 payload 和实验 `resume` 实现。
频率由 Agent 设计，按样本/批次/时间/阶段取舍，不默认逐样本保存。
启动恢复将有有效断点的 PAUSED/RECOVERABLE 原子置为 PENDING、`resume_requested=1`，
显示进度回退到断点位置；清除旧 PID、分配 GPU、开始/结束时间及退出错误。
实际 GPU 在正常调度时重新分配，失败、取消、完成的任务不自动恢复。


## 插件查询接口（2026-10-16）

- skill catalog: `{schema_version:1,platform_version,skills:[{name,description,sha256}]}`；
  skill detail 增加 `content`，哈希为正文 UTF-8 的 SHA256。缺少名称报错，不返回空成功。
- status: `{schema_version:1,platform_version,platform_root,node_id,auto_evaluate,node,
  scheduler,runs_by_status}`。scheduler 含 `status`（有效状态）、`recorded_status`、`pid`、
  `alive`、`stale`、`accepting_work`；SCHEDULE_BLOCKED 表示进程可接收队列但受每日窗口限制。
- queue JSON: `{schema_version:1,scheduler,runs}`。run show JSON 返回数据库记录，加 `schema_version:1` 与 `checkpoint`。
  原始 `resources` / `allocated_gpu_ids` / `config_snapshot` 保留数据库字符串类型以兼容旧使用者；
  `rexp runs --json` 的 schema_version=1、字段及 GPU 数组保持原样，默认不截断历史。
- checkpoint: `{latest,can_resume,resume_blocked_reason,progress_since_checkpoint}`；latest 缺失为 null，
  存在时含 file/progress/saved_at/size/tag，不包含 payload；差值未知为 null，不代表恢复后必定成功。
  恢复还受后续调度时的环境/资源等条件约束。损坏记录/路径越界/校验失败的断点被跳过。
- logs: `{schema_version:1,run_id,status,path,exists,text}`；1–1000 行，尚无文件时 exists=false、text=""。
- submit 增加 scheduler；cancel 增加 `{cancellation:{requested:true,process_alive:boolean}}`，
  不改变 CANCELLED 状态语义。缺失任务/非法操作仍报错。机器时间保留原始 UTC，终端显示平台时区。
- 新结构采用整数 schema_version=1，不修改既有 platform info 的字符串版本 "0.2"。
# Experiment setup readiness

`rexp doctor --json` and `rexp platform info --json` include `experiment_setup`:
`status` (`needs_environment` or `registered`), `registered_count`,
`environment_required`, `default_registered`, and `next_step`.
This reports registration only; it does not certify project dependencies or GPU compatibility.
`rexp run show --json` also includes absolute `run_dir`, `log` and `results` (directory array),
so consumers do not reconstruct remote Windows/POSIX paths locally.

## Initialization and default analysis environment

Initialization reuses an existing root and preserves runs and registered environments. `NodeConfig.environment_manager` stores kind (uv/conda/venv), manager executable and runtime_python. First-time automatic selection prefers uv, then Conda; no installed manager triggers an interactive installation choice. Non-interactive --yes falls back to venv without installing a manager; --install-manager grants explicit installation permission. An existing binding is retained unless explicitly changed.

Managed interpreters live in PLATFORM_ROOT/env/NAME, including platform and default. An existing isolated platform runtime is reused; system/base installations bootstrap a private runtime and the global CLI forwards to its interpreter. `node env create` creates an isolated environment, installs lightweight runner/analysis dependencies, then registers its absolute Python path and manager. Registered environments are never overwritten. uv venv uses --seed to retain compatibility with pip-based dependency APIs. Existing Conda named environments and explicit interpreter registrations remain supported. --skip-default-env skips all environment provisioning. Failures preserve storage and do not register an unusable environment.


## 昇腾 NPU 兼容扩展

schema 0.2 兼容增加以下可选事实字段：

- `node.accelerator_backend`：cuda / npu / null；旧节点数据库缺失时沿用 CUDA 语义。
- `node.gpu_devices[]`：NPU 增加 `backend: npu`、`card_id`、`chip_id`；`index` 为
  `npu-smi info -m` 的 Chip Logic ID（运行时逻辑编号），不是板卡号；`uuid` 为 null。设备名称不包含可选的 Chip Phy-ID 列。
- `environments[]`：`torch_npu`、`npu_available`、`npu_device_count`、`npu_error`。
  新字段 null 表示未探测或旧缓存；探测完成但不可用时 `npu_available=false`。
  `cuda_available=false` 不阻止可用 NPU 环境调度。
- `experiment.resources.accelerator_backend`：auto（默认）/ cuda / npu；显式后端与节点不符则等待资源。
  原 `gpu_count` / `min_vram_gb` / `allocated_gpu_ids` / `max_gpus_per_run` 在 NPU 节点
  分别表示 NPU 数量、每卡显存、已分配逻辑编号、单任务最多 NPU 数，保留原字段名兼容旧接口。

NPU 任务只在环境探测可用且可见数量足够时启动。未知拓扑不推测连续卡号；内存未知记 0，
不能满足正数 min_vram_gb 请求。runner 在导入计算框架前设置 ASCEND_RT_VISIBLE_DEVICES，
分配卡号不能超出父进程的可见范围；CPU 任务设置 -1 隐藏 NPU。容器用的
ASCEND_VISIBLE_DEVICES 不重写。当前仅面向同构、未切分的 Linux 昇腾整卡节点。

## Ray Tune 搜索扩展

`ExperimentConfig.tune` 为可选对象（未知字段拒绝），不填时普通实验行为不变。
`space`、`metrics` 必须非空；参数名 `_rexp` 保留。choice/grid values 必须是有限 JSON 值，
数值范围 low < high（loguniform low > 0，randint 为整数且 high 不含）。
字段与完整例子见使用说明书的 Ray Tune 章节。

SQLite runs 新增 `run_kind TEXT NOT NULL DEFAULT 'experiment'`，既有行自动保留为普通实验。
搜索行为由 config_snapshot.tune 驱动。搜索行 total_samples 存计划 trial 上限（无限搜索为 null）；
config_snapshot 内的 total_samples 仍是每个 trial 的样本计划。
`rexp runs --json` / run show 增加 run_kind、progress_unit（trials/samples），schema_version 保持 1，属新增兼容字段。

- `rexp tune list --json` / MCP parameter_searches：`{schema_version:1, searches:[...]}`。
- `rexp tune show run_XXX --json` / parameter_search：搜索配置 search、total_trials、counts、
  pareto_trial_ids、trials，以及 parent status、GPU 分配、environment、时间、错误/等待原因。
- trial：trial_id、parameters、status（Ray 原生 PENDING/RUNNING/PAUSED/TERMINATED/ERROR）、
  metrics（有限数值）、history（最多最近 128 条目标指标）、visible_devices、allocated_gpu_ids、pid、error、priority、wait_reason。
  未获平台租约的 actor 状态显示 PENDING，而非直接沿用 Ray 的 RUNNING。
- `metadata/tune.json` 原子替换；不含大型采集数据，清理 checkpoints/artifacts 不删除此摘要。
  多目标 Pareto 仅包含已结束且具备全部目标指标的 trial；不把缺失/非有限值算作优选。

资源池由 resources 声明，单 trial 不得超过该池；节点 max_gpus_per_run 对搜索按单 trial 限制。
并发同时受 max_concurrent_trials、平台空闲资源与搜索资源池上限约束；父 run 不占整池。
每 trial 的 ram_gb_per_trial 默认 1GB；GPU/CPU/RAM 请求均不能超过父池。时间预算包含队列等待。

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

新增字段：TuneConfig.yield_to_normal(bool=false)、ram_gb_per_trial(float>=0=1)、num_samples(-1 或 1..10000)。
num_samples=-1 时 trial_count/total_trials 为 null；有界搜索仍限制网格乘积 <=10000。
Resources.gpu_ids 是可选的非负、唯一物理设备 ID 列表，至少容纳 gpu_count 张卡；不填自动分配。
SQLite runs.queue_order INTEGER / tune_yield INTEGER（旧库自动迁移），dispatch_clock.sequence 全局递增。
tune_leases 字段 lease_id、run_id、trial_id、pid、controller_pid、status、queue_order、resources、allocated_gpu_ids、wait_reason、created_at。
状态 REQUESTED -> GRANTED -> RELEASING -> RELEASED；进程异常退出也可转 RELEASED。
搜索查询返回 trial_priority 与 search.yield_to_normal 当前值；allocated_gpu_ids 是活跃租约设备的并集。
策略更新 JSON 为 {run_id,yield_to_normal,trial_priority,effective:"next_dispatch"}。

## 研究分类、检索与 Tune 可读说明

研究方向是跨代码项目的可选分类，不移动目录、不改变调度。相近模型、数据和评测流程优先
复用项目，通过配置/run 区分尝试，通过 study 区分问题，不为每个新想法新建 project。

```yaml
experiment:
  research_topic: 缓存唤醒
  study: 连续三步判稳是否减少误唤醒
  stage: smoke
  # name/description/total_samples/resources 等仍按原要求填写
```

`rexp runs --search "判稳" --topic "缓存唤醒" --stage smoke --json` 按全部历史筛选，
多关键词同时匹配；终端默认 30 条，JSON 默认全部。旧记录分类为空，不猜测补齐。
Web 工作台只展示当前任务和最近 12 条结束记录，搜索覆盖全部历史；方向视图跨项目汇总，
缺分类的旧记录统一显示未分类，仍可按说明、项目、实验名、环境和编号检索。

Tune 可以配置中文参数标签和按参数生成的说明：

```yaml
experiment:
  tune:
    parameter_labels: {layer: 层位, threshold: 唤醒阈值}
    trial_description: "第 {layer} 层，唤醒阈值 {threshold}"
    # space 中必须存在 layer/threshold；其余搜索配置按原要求填写
```

仅支持参数名占位，不接受格式/转换或属性/下标访问。未配置时自动展示真实参数；
完整参数保留在 JSON，显示小数可缩短。number/display_name 按快照创建顺序产生，
不会更改原始 trial_id、排序目标、恢复或排队行为。旧快照查询时同样生成说明。
Web 在节点升级前仍可从 parameters 生成摘要，缺中文标签时显示原名。

Web 图表提供每次尝试结果和累计最优、指标分布、参数效果、平行坐标及多目标权衡。
每张图的问号支持悬停/键盘聚焦/点击查看说明。图表在浏览器计算，读取现有小型快照，
不启动远端 Dashboard 或重复扫描日志；大样本绘图抽样并标明范围，表格保留全部记录。
关联图不是参数重要性/因果证据；Ray duration_seconds 可能含等待，不是纯 GPU 耗时。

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

`run show --json` 增加 `management: {schema_version: 1, actions: {pause,resume,cancel,clean}, process_alive}`，每个 action 含 enabled/reason；另含 scheduler 有效进程状态。能力为采样时刻的建议，实际操作重新校验。`run pause --json` 返回 run 和 `pause: {requested:true, cooperative:true}`，`run resume --json` 返回重新入队的 run 和 scheduler。

CLI 0.1.66 使用 rexp；SSH 插件 registry 的路径设置为 rexpPath，值为所选节点的
rexp/rexp.exe 绝对路径。platformRoot 与 platformPython 的意义不变。Web/API 的
run/tune JSON 与 URL 不改名，也不将 rexp 前缀加入 plugin-run 的 args。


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
### Tune 按需查询视图（query_version 1）

`show --summary --json` 返回搜索元数据和 query_version:1，省略 trials。
`trials --page N --page-size K` 返回 `{schema_version:1,run_id,page,page_size,total,active,updated_at,trials}`。
page 从 1 开始，超过末页回落末页，空结果 page=1；total 为筛选后的总数。
trials 只含列表字段和目标指标，parameters={}、history=[]；完整参数和历史由
`trial RUN TRIAL_ID` 的 `{schema_version:1,run_id,trial,updated_at}` 提供。
`charts RUN --metric KEY` 返回搜索元数据、最多 320 条精简成功样本 trials 和 analytics：
metric、successful、sampled、histogram（全体计数）、optimization（先用全体成功结果
计算累计最优，再等距抽样至 350 点）、best（当前指标最优尝试的列表字段）。
参数图明确标记抽样范围。不新增数据库表，不改变实验或调度存储格式，不导入 Ray。


### Device access and allocation identities

`NodeConfig.allowed_device_uuids: list[str] | null` in `configs/nodes.yaml`: null permits all visible accelerators (legacy default); [] prevents new accelerator allocations; a nonempty list permits only matching driver UUIDs. Missing UUIDs remain configured but unavailable. `node devices --json` schema_version=1 returns mode, allowed_device_uuids, missing_device_uuids and devices (current index, stable_id, allowed). Current NPU probes have no verified stable IDs and cannot be selected by index for persistent access.

SQLite `runs.allocated_device_uuids` and `tune_leases.allocated_device_uuids` are nullable JSON arrays, migrated additively. New NVIDIA allocations persist UUIDs atomically with legacy allocated_gpu_ids. Busy-device comparisons and trial masks use these identities even after indices change. Null retains legacy allocations; [] is a known empty allocation. Existing run IDs and numeric allocation fields are preserved.


## 调度器开机服务与恢复意图

runs 表增量迁移 `resume_on_start INTEGER NOT NULL DEFAULT 0`：调度器停止时对其暂停的
任务置 1，用户主动暂停置 0，恢复入队后清零；旧暂停记录默认为 0。RUNNING 崩溃且有断点
时可标记为 1。该字段与 `resume_requested`（runner 本次从断点启动）不同。

`rexp autostart --json` / MCP `scheduler_autostart` 返回 `supported`、`installed`、`enabled`、
`active`、`boot_ready`、`manager`、`platform_root`、`log_path`，支持的系统附加 `unit_name`、
`unit_path`、`scope`，不可用原因在 `message`。`status --json` 增加 `autostart` 对象。
自启动开关存储于 systemd enable 状态，不增加重复的 YAML 开关。关闭不发送 stop。


### 参数搜索运行与等待计数

搜索父 run 的 RUNNING 表示控制器仍在推进搜索，不表示此搜索当前占有算力卡。
`counts.RUNNING` 是执行中的尝试数，`waiting_trials` 是等待平台资源分配的尝试数。
摘要按 trial ID 协调快照与资源租约，已计入 PENDING 的请求不会重复累计。
`tune-summary.json` 的内部 `_trial_states` 保存非终态尝试状态，用于轻量协调；
该索引不通过 API 输出。旧摘要在计算节点本地读取完整快照兼容，网页仍只接收摘要或当前页。


### MUSA backend

`resources.accelerator_backend` accepts `musa`. Vendor JSON inventory supplies numeric runtime indices, immutable GPU UUIDs, per-card MiB and backend=musa. env_cache adds nullable torch_musa, musa_available, musa_device_count and musa_error columns through additive migration. Environment probes run in the registered experiment interpreter. Missing/false MUSA capability blocks admission even if CUDA is available. GPU access policy and lease identity retain vendor UUIDs; runtime masks use numeric MUSA_VISIBLE_DEVICES resolved from current inventory. Invalid inherited masks grant no devices; container MTHREADS_VISIBLE_DEVICES is preserved. Ray advertises musa capability while platform leases, not Ray GPU slots, govern each trial. MPC partitions and mixed-vendor topology are outside this initial mapping contract.

### 当前用户的安装登记（~/.rexp/config.yaml）

新增可选字符串 `runtime_python`（平台解释器绝对路径）、`command_entry`（用户命令绝对路径）。
现有 `platform_root`、`node_id` 保留；旧文件只记录根目录仍可用，发现可回读 nodes.yaml。
这些字段属于远端用户，不保存管理电脑身份或 SSH 凭据。切换默认根目录时清除旧入口绑定，
初始化环境后更新；不改数据库 schema，不通过系统环境变量发布。


## 实验室 HTTP 分支补充

实验室采用中央Web管理、各节点独立调度。新成员提交由 Linux Unix socket peer UID 鉴权，节点 HTTP 的全权限 bearer 只存在中央后端。Web角色/归属检查不能由前端代替，SSH成员接口不允许调整 priority。节点服务和调度器分别维护生命周期，Web掉线不影响队列，节点API/broker仍需持续运行。详情见 docs/lab-http-plan.md。

`runs` 增加 `priority INTEGER NOT NULL DEFAULT 0`、`owner_uid INTEGER`、`owner_name TEXT`、`yield_resume INTEGER NOT NULL DEFAULT 0`、`source_directory TEXT`、`run_dir TEXT`；旧记录不自动分配 owner。多用户节点默认将成员实验写入成员家目录下的 `~/rexp/runs/<project>/<version>/<run_id>/`（记录在 `runs.run_dir`，首次提交自动创建、已存在则复用，支持 `rexp workspace` 查看/设置或顶层 `~/rexp` 软链接）；`--cloud-container` 云租卡容器节点记录逻辑 `owner_name`（`owner_uid` 为 `null`），无需容器内预建 Linux 子账号，产物位于 `PLATFORM_ROOT/users/<owner_name>/rexp/runs/...`。priority越小越先，Tune lease继承父级priority并叠加让位值。`lab_workers(run_id PRIMARY KEY, token_hash, uid)` 保存每次启动的 run capability，成员worker不能更新归属/优先级/资源。`.platform/lab-control.json` 保存安装UUID、socket、multi_user、cloud_container、token_hash，raw token仅在创建/轮换时返回；`.platform/sources/<run>`保存受保护源码，成员运行副本在run metadata/source；`.platform/lab-environments.json` 保存成员环境归属。控制目录仅服务账号可写。

`api` 命令负责节点凭据与前台服务；`lab` 命令负责成员连接、环境登记、分页、提交及自己run管理。GET /runs 分页在SQLite执行，page_size最大100；Web SSE只在有订阅时采样，普通轮询不延长管理员会话。


### 实验室调度状态

- `runs.queue_order` 与 `tune_leases.queue_order` 共用本机入队序号。普通恢复产生新序号，管理员让位后的恢复保留原序号。
- `runs.yield_target` 与 `yield_resume` 一起记录协作暂停的目标及自动续跑意图，重新入队时一起清除。
- `lab_dispatch` 单行表保存当前已确认的优先运行方案与最近一次派发的设备留位。方案包括目标、设备索引及可用的稳定设备标识、需让位的进程和等待截止时间。调度器复核状态后使用该方案。
- 队列读取根据角色分页，使用 `queue_position`、`requested_gpu_count`、`requested_gpu_ids`、`requested_gpu_model` 和 `reserved_gpu_ids` 展示顺位、设备需求（含可选显卡型号）和已留设备。成员范围同时匹配 `owner_uid` 和 `owner_name`。
- `resources.gpu_model`（可选字符串，最长 120 字符）：按设备型号名称（忽略大小写、按词边界匹配，如 `RTX 4090` 不误匹配 `RTX 4090D`）自动挑选同节点内匹配的卡，无需写死物理 `gpu_ids`。
- `GET /api/v1/resources` 返回 `gpus[]` 与 `processes[]`（含 `gpuIndex`、`gpuUuid`、`pid`、`username`、`processName`、`usedMemory`）及 `processError`（成功时为 `null`）；成员 `wait_reason` 保留 `externally occupied: ...` 提示，不暴露其他成员的平台 `run_id`。
- 个人通知与公共 SMTP 接口：`GET/POST /api/v1/hub/notifications/me`（成员读写自己的通知渠道与事件订阅）、`POST /api/v1/hub/notifications/test`（按渠道即时发送测试消息）、`GET/POST /api/v1/hub/settings/smtp`（管理员配置公共 SMTP 发件箱）。Hub 仅向实验提交者本人推送完成、失败与 30 分钟 0% 算力卡死通知。
- `NodeConfig.shared_roots`（`dict[str, str]`）记录节点挂载的共享存储路径（如 NAS），`NodeConfig.min_free_disk_gb`（默认 `5.0` GiB）设置本地盘低空间暂停派发阈值；`GET /api/v1/info`、`GET /api/v1/assets` 与 `GET /api/v1/resources` 返回 `storage`（含 `local_root`、`disk` 剩余空间统计、`user_usage[]` 按成员统计的实验磁盘占用排行与 `shared_roots[]`）。Hub `GET /api/v1/hub/overview` 的每张 GPU 额外返回 `zeroUtilSeconds` 与 `stalled`（占卡期间连续 30 分钟 `0%` 利用率告警）。

## 开放微内核插件清单与统一 API Schema（v0.3）

### 声明式插件清单（`~/.config/rexp/plugins.yaml`，`schemaVersion: 1`）

```yaml
schemaVersion: 1
allowedHosts: []           # 除回环/IP字面量/绑定host外，额外允许的公开域名（亦可用 REXP_ALLOWED_HOSTS 逗号分隔）
monitoring:
  mode: on-demand          # on-demand (0 viewers -> standby) | always
  standbyGraceSeconds: 15
auth:
  strategy: none           # none (default v1) | forward-auth
plugins:
  auth:
    forward-auth:
      enabled: false
      trustProxyHeaders: false    # 置于可信 TLS 反代（如 Traefik + Authelia）后显式置 true
      trustedProxies: ["127.0.0.1", "::1"]  # 允许携带身份头的对端代理 IP / CIDR（未命中直接 401）
      sharedSecretHeader: ""      # 可选：与反代约定的共享密钥头
      sharedSecret: ""            # 可选：与反代约定的共享密钥值
      userHeader: x-auth-request-user
      fallbackUserHeader: x-forwarded-user
      emailHeader: x-auth-request-email
      groupsHeader: x-auth-request-groups
      adminGroups: [admin]
  schedulers:
    slurm:
      enabled: true
      submitAsUser: true          # 非 none 认证默认开启：按 user_node_bindings 解析成员 Linux 账号（含 partition 范围筛选与按 uid 映射 Hub 本机占位号 rexp_u<uid>）并通过 sudo -n -u 非 root 提交/取消作业（需配置 sudoers；显式 false 可关闭）
      sudoBin: sudo               # 可选 sudo 可执行文件路径
  modules:
    monitor:
      enabled: true
      idleUtilThreshold: 5
      idleMemMiBThreshold: 500
      stallThresholdMinutes: 30
      zoneLabels: {}              # 可选本地自定义区域显示名（如 {"zone-a": "Cluster A", "zone-b": "Cluster B"}），随快照 zoneLabels 下发
    jobs:
      enabled: true
      drainGuardIntervalSec: 30   # 周期单卡 Drain Guard + Slurm 节点叠加层刷新间隔秒数（0 禁用）
      # 外部进程可用阈值（免 DCGM，彻底弃用设备级 GPU-Util 与 POWER）：
      # 非 Slurm 进程占着的卡，同时满足以下条件判为「轻占用」（不 Drain、Slurm 可调度、不参与无感借卡），否则单卡 Drain
      externalFreeMemMiB: 16384   # 剩余显存 ≥ 该值（MiB）；null / 0 = 不按 MiB 判定
      externalFreeMemPct: 75      # 总显存 ≤ externalFreeMemMiB 的卡改按剩余百分比判定；null / 0 = 不按百分比判定（两项都关 = 关闭轻占用）
      externalMaxSmPct: 5         # 非豁免进程 pmon SM 活跃度上限（%）；兼容旧键 externalMaxUtil
      externalMaxMemPct: 5        # 非豁免进程 pmon 显存带宽活跃度上限（%）
      externalMaxUtil: 5          # 向后兼容别名（仅在未显式配置 externalMaxSmPct 时生效）
      externalThresholdOverrides: # 按 Slurm 节点名（其次 Hub 节点 id）覆盖以上配置，未写的键沿用全局值
        node-a: {externalFreeMemMiB: 8192, externalMaxSmPct: 10}
      envProbeTtlSeconds: 300     # 节点环境画像（Python / venv / 模型目录）SSH 探测缓存 TTL（秒；0 禁用缓存）
      nodeEnvironments: {}        # 可选按节点名静态声明/覆盖环境画像（{ recommendedPython, venvs, modelDirs, models, notes }）
    zones:                        # Zone 共享目录多级只读浏览、容量统计与管理员配置管理（/api/plugins/zones/storage* + MCP zone_storage_*）
      enabled: true
      defaultMountPath: /mnt/zone-shared  # 未单独配置的 Zone 使用的共享目录（每个节点上的绝对 POSIX 路径）
      cacheTtlSeconds: 30         # 探测结果缓存秒数（0 = 不缓存；?refresh=1 与 POST .../refresh 始终绕过）
      maxEntries: 100             # 单级列表最多返回项数（上限 500）
      zones:                      # 可选显式配置；值可为路径字符串或对象
        zone-a: /mnt/zone-shared
        zone-c:
          label: Zone C
          mountPath: /data/zone-c-shared
          probeNode: node-c1      # 指定探测节点（须为 Hub 已知节点且有 SSH / 本地执行配置）
          note: "Shared NFS"      # 可选备注（0..200 可打印字符）
          hfOffline: true         # 生成 HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE 提示
          autoMounted: true
          local: false            # true = 在 Hub 本机探测
  providers:
    static-ssh:
      enabled: true
      hosts:
        - id: node-a
          name: Node A
          zone: zone-a
          alias: node-a
          slurmNode: node-a
          features: [fp16, bf16, fp8, vram32g, zone-a]
          excludedGpus: [0]
          excludedGpuReasons:
            "0": hardware_fault
```

- **清单 Fail-Closed 与防降级策略**：单传 `--config` 时 `--config` 为权威可重载文件源（禁止隐式 `~/.config/rexp/plugins.yaml` 覆盖，UI 运行期写入仅持久化非密钥/非鉴权差量至 `runtime-overrides.yaml`，支持 `env:`/`file:` `SecretResolver`）；显式指定 `--plugins-config` / `REXP_PLUGINS_CONFIG` 或 `--config` 文件缺失，或启动加载校验失败（含非法 `trustedProxies` CIDR）时，记录 `manifest.valid = false` 与 `errors`，并强制将 `auth.strategy` 置为 `"__invalid_manifest__"`（全路由含 `/api/plugins/jobs/stages/:stageId/download` 均 Fail-Closed 返回 `401`）；运行期热重载（`POST /api/plugins/reload`）遇到坏清单或已加载清单文件消失时返回 HTTP `422`（`ok: false`）并保留上一次合法清单配置与认证策略绝不降级至 `none`。
- **HTTP 安全与 TLS**：
  - 全部微内核路由（`/api/me`、`/api/plugins`、`/api/plugins/*`、`/api/ai/*`、`/api/preemption/*`、`/mcp`）统一校验 Host 白名单（仅放行回环 `localhost`/`127.0.0.1`/`[::1]`、显式绑定地址或 `REXP_ALLOWED_HOSTS`/`allowedHosts` 声明的主机/IP，通配 `0.0.0.0`/`::` 额外放行私网/链路本地 IP，拒绝任意未白名单公网 IP 字面量，非法 Host 返回 `403`）；`X-Forwarded-Proto` 仅在 `trustProxyHeaders: true` 且对端命中 `trustedProxies` 时用于外部 `Origin` 校验，且不覆盖内部 loopback `runtime_base_url`；`ForwardAuth` 若配置了 `sharedSecretHeader` 而 `sharedSecret` 为空则强制 Fail-Closed，并严格校验 `user_id` 合法性；非 `GET`/`HEAD`/`OPTIONS` 请求额外校验 `Sec-Fetch-Site != cross-site`（否则 `403`）、`Origin` 与 `Host` 同源（否则 `403`）、严格 ASCII `Content-Length`（否则 `400`）及非空请求体 `Content-Type` 必须为 `application/json`（否则 `415`）；`POST /api/plugins/auth/link-legacy` 具备防爆破限流（`429`）与并发上限，`PUT /api/plugins/auth/bindings` 禁止将非本人用户绑定至 Hub 服务 OS 账号/UID（`403`）。
  - 非回环绑定强制要求 `--tls-cert` + `--tls-key` 或显式 `--allow-http`；若非回环绑定且 `auth.strategy` 为 `none`，`serve_hub` 启动时向 `stderr` 打印醒目安全告警横幅。TLS 握手在 Handler 线程内带超时执行，防止半开 TCP 连接阻塞主监听循环。

### 统一快照与 Slurm/云端 API 契约

- `GET /api/healthz`：免认证探针（`ok`、`uptimeSec`、`nodes`、`sseClients`、`activeSshProcesses`、`monitoring`）。
- `GET /api/me`、`GET /api/plugins`、`POST /api/plugins/reload`、`GET /api/stream`（`HTTP/1.1` + `Connection: close` + `X-Accel-Buffering: no`，推送 `snapshot`/`plugins`/`event` 及 20s 命名 `event: ping` 心跳）。
- `GET /api/plugins/monitor/snapshot`：100% 兼容 `web/src/types.ts` `MonitorSnapshot`，每节点新增 `zone`、`features`、`slurmState`、`slurmGpuTypes`、`slurmGpusTotal`、`slurmCpusTotal`、`slurmCpusAlloc`、`slurmMemTotalMiB`、`slurmMemFreeMiB`、`slurmReason`、`drainedGpus`、`excludedGpus`、`excludedGpuReasons`、`physicalToSlurmIndex`、`gpuOwners`、`gpuUpdatedAt`、`processesUpdatedAt`；`accelerator` 合法枚举统一为 `nvidia | amd | rocm | ascend | musa | dcu | none`；每卡新增 `slurmIndex`（屏蔽卡为 `null`）、`pstate`、`excluded`、`excludedReason`、`drained`、`drainReason`、`owner`、`stalled`、`stalledSince`、`stalledMinutes`、`pmonAvailable`、`pmonSmPct`、`pmonMemPct`；`summary` 剔除静态屏蔽与 `hardware_fault:` 故障卡并统计 `excludedGpus`/`drainedGpus`/`stalledGpus`/`lightOccupiedGpus`（轻占用卡数）/`freeVramMiB`（可调度卡剩余显存合计）；每卡新增 `memFreeMiB`（剩余显存）与 `lightOccupied`（外部进程在可用阈值内），快照顶层新增 `externalThreshold: { freeMemMiB, freeMemPct, maxSmPct, maxMemPct, maxUtil }`（当前全局可用阈值，`null` = 该项关闭）与 `zoneLabels: Record<string, string>`（来自 `plugins.modules.monitor.zoneLabels` 的清洗后区域显示名映射，默认 `{}`）。可选查询参数 `?min_free_vram_gb=<0–1024>`（兼容 `minFreeVramGb`；非数字、`NaN`/`Infinity`、负数或超过 1024 返回 `400 INVALID_MIN_FREE_VRAM`）：大于 0 时只返回在线、实时遥测正常且至少一张未屏蔽、未撤下的卡剩余显存达标的节点（待机、离线、GPU 通道未连接或无显存读数的节点一律排除），按 `maxFreeVramMiB` 降序排列；每节点附加 `matchingFreeVramGpus` 与 `maxFreeVramMiB`，`summary` 按筛选后的节点重算，顶层回显 `filter: { minFreeVramGb }`；不传该参数时响应与旧版完全一致。
- `GET /api/plugins/health/report/:nodeId` 与 `POST /api/plugins/health/check/:nodeId`：返回 `HealthReport`，每卡新增 `pstate`、`pciePowerSaving`、`pcieStatus`（`optimal` / `idle_power_saving` / `degraded` / `excluded`）、`excluded`、`excludedReason`；限频告警掩码为 `0xE8`；最新报告持久化在 SQLite `plugin_kv`（`health:report:<nodeId>`），Hub 重启注册节点后自动回填。
- `GET /api/plugins/jobs/{status,nodes,capabilities,list,history}`、`GET /api/plugins/jobs/:jobId/logs?lines=200&stream=stdout|stderr`、`POST /api/plugins/jobs/{submit,interactive}`、`POST /api/plugins/jobs/:jobId/{cancel,report}`、`POST /api/plugins/jobs/nodes/:node/gpus/:gpuIndex/{drain,resume}`、`POST /api/plugins/jobs/drain-guard/reconcile`：统一使用 `ok_envelope`/`err_envelope` 与 10 态 `JOB_STATES`；`jobs/capabilities` 过滤纯故障卡型（`*_faulty` / 全卡 `hardware_fault:`）并额外返回 `gpuTypeFeatures: Record<string, string[]>`；`jobs/history` 运行 `sacct -a -X -S now-<days>days --json` 并在 `sacct` 不可用/超时时优雅降级返回 `historyAvailable: false`；`jobs/:jobId/logs` 按运行中 `squeue` / SQLite `job_meta` / `sacct` 解析路径：本地通过 `O_NOFOLLOW` + `fstat(fd)`（`submitAsUser` 非管理员场景校验 `st_uid` 归属作业用户）有界 `seek`，远端 SSH 优先 `/usr/bin/python3 -I -S`（root 且存在 `/usr/bin/setpriv` 与非 root 作业 UID 时先 `--clear-groups` 降权再启动 Python）并基于 `dir_fd + O_NOFOLLOW + fstat(S_ISREG & st_uid)` 同一 fd 有界读取（远端 `rc=43/44` 直接返 `403 FORBIDDEN_LOG_PATH`，不回退读 Hub 本机盘；未分配节点 `PENDING` 作业不读本机盘，非本地且无 SSH 节点不读本机盘）；`interactive` 使用真实 OS 用户、`srun --overlap` 并在未分配节点时返回 `status: "pending_allocation"`；`experiment` 作业前台执行 `rexp exec`；未注册 Slurm 节点（`UNKNOWN`/`NOT_RESPONDING`）调用单卡 Drain/Resume 返回 `409 SLURM_NODE_UNAVAILABLE`；周期 Drain Guard 支持待机单次 `pmon` 安全探针、2-tick 释放防抖与免 DCGM 真实计算占用判定（彻底弃用设备级 `GPU-Util` 与 `POWER`，仅基于非豁免计算进程、显存 `mem > 500 MiB` 与 `nvidia-smi pmon -i <idxs> -c 1 -s u` 进程级 `smPct` / `memPct`，`pmon` 不可用时对已占用卡 Fail-Closed 返回 `external`），被占用的卡再按外部进程可用阈值（`externalFreeMemMiB`/`externalFreeMemPct`/`externalMaxSmPct`/`externalMaxMemPct`/`externalThresholdOverrides`，兼容旧 `externalMaxUtil`）分为轻占用（不 Drain，`gpuOwners[idx] = { source: "external_light", user, pids, processName, memUsedMiB, memFreeMiB }`）与重占用（单卡 Drain，`source: "external"`）。`jobs/capabilities` 每节点新增 `telemetryAvailable`、`maxFreeVramMiB`（Slurm 未分配、未撤下且非重占用卡中的最大剩余显存）与 `freeVramGpus`（剩余显存达标的可调度卡数，不超过 `availableGpus`），顶层新增 `excludedByFreeVram: [{ name, reason: "node_unavailable" | "no_live_telemetry" | "insufficient_free_vram", maxFreeVramMiB }]`；同样支持 `?min_free_vram_gb=`（校验与错误码同上），大于 0 时只在 `nodes` 中保留达标节点并按 `maxFreeVramMiB` 降序，回显 `filter: { minFreeVramGb }`。
- `POST/GET/DELETE /mcp`、`GET /api/ai/skill`、`GET /api/ai/config`（`ai-mcp` 模块，默认启用，可通过 `plugins.modules.ai-mcp.enabled: false` 热禁用，统一走 `PluginHost.authenticate` 与 CSRF/Host 白名单检查）：
  - `POST /mcp` 实现标准 MCP `2025-03-26` Streamable HTTP JSON-RPC 2.0（`HTTP/1.1` 持久连接、`initialize` 协商 `protocolVersion` 并返回 `Mcp-Session-Id`，会话空闲 TTL `3600s`，未知/已删会话返回 `404`；批量上限 stdlib `64` / ASGI `32` 条且 ASGI 逐项完整分派绝不丢请求，拒绝 `NaN`/`Infinity` 及 `1e999` 浮点溢出；`notifications/initialized` 与 JSON-RPC Response 返回无 `Content-Type` 的 `202` 空体；`ping`、`tools/list`、`tools/call` 进程内调用 **32 个工具**（只读 15 / 写入 11 / 管理员 6），三端（stdlib / FastMCP ASGI / stdio）均以 `MCP_TOOL_SPECS` 动态对齐，对外暴露干净单一规范 `inputSchema`（与 `required` 1:1 匹配、零冲突别名）并在服务端前置 `validate_mcp_tool_arguments` 透明兼容 `camelCase <-> snake_case` 别名且严禁 `bool -> int` / `str -> int` 隐式转换、统一返回 `-32602`），`slurm_cancel_job` 对本人 `PENDING` 作业允许直接取消，其余情况与 `preemption_cancel_borrow`、`scnet_hpc_cancel`、`zone_storage_reset`、`cloud_slurm_detach` 强制 `confirm: true`，`scnet_hpc_submit` 保留 BW1000 `ppn >= 15` OOM 保护，禁暴露云实例释放/电源操作；支持使用管理员 API Key `Authorization: Bearer rexp_...` 调用管理类工具）；`GET /mcp` 返回 `405`（`Allow: POST, DELETE`）；`DELETE /mcp` 清理会话并返回 `204`（未知会话返回 `404`）。
  - `GET /api/ai/skill` 默认返回 `text/markdown; charset=utf-8` 脱敏动态 `SKILL.md`（零私网 IP/凭据，调度器异常时优雅降级返回基础模板），`?format=json` 返回 `{ markdown, version, generatedAt, capabilitiesSummary }`。
  - `GET /api/ai/config` 白名单校验 `Host` 与 `X-Forwarded-Proto`，返回 `{ protocolVersion, supportedProtocolVersions, serverName, serverVersion, authRequired, baseUrl, mcpUrl, skillUrl, toolsCount, tools[], clients: { claude, codex, agy, skillInstall } }`（`toolsCount = 32`；`authRequired = (active_auth_id != "none")`，为 `true` 时各 `clients` 接入片段自动附带 `Authorization: Bearer <YOUR_REXP_API_KEY>` 配置引导）。
- `GET /api/plugins/zones/storage[?zone=<id>&subpath=<rel>&refresh=1]`、`PUT / DELETE /api/plugins/zones/storage/:zone` 与 `POST /api/plugins/zones/storage/:zone/refresh`（`zones` 模块，默认启用；HTTP 与 MCP `zone_storage_info(zone?, refresh=false, subpath="")` / `zone_storage_update` / `zone_storage_reset` 共享校验与持久逻辑）：
  - `GET /api/plugins/zones/storage`（`viewer+`）：响应 `{ zones: ZoneStorageEntry[], defaultMountPath, hfOfflineRecommended: true, checkedAt }`；带 `zone` 时另含 `zone: ZoneStorageEntry` 与 `filter: { zone, subpath? }`。可选 `subpath` 为 `mountPath` 内的相对 POSIX 路径（如 `models/dlm`，仅在指定 `zone` 时允许，否则 `400 INVALID_SUBPATH`），严格拒绝前导 `/`、`..`、反斜杠、NUL/控制/双向控制字符及 `.ssh`/点前缀隐藏路径段；本机校验 `realpath` 留在 `mountPath` 内，远端通过 `shlex.quote` 防注入、以 `cd -P`/`pwd -P` 防符号链接逃逸，并以 `ls -1F -- "$p/"` 正确解引用符号链接目录。
  - `ZoneStorageEntry`：`{ zone, label, mountPath, subpath, diskUsage: { totalBytes, usedBytes, availBytes } | null, inodeUsage: { totalInodes, usedInodes, availInodes, usedPct } | null, inodeExhausted: boolean, warning: string | null, config: { mountPath, probeNode, note, custom }, autoMounted, hfOffline, envHints: { HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, REXP_ZONE_SHARED_DIR }, nodes: string[], probeNode: string | null, probeMode: "local" | "ssh" | "missing_node" | "unprobed", mountCheckMethod, exists, mounted, health: "healthy" | "directory_only" | "unmounted" | "error", entries: [{ name, kind: "dir" | "symlink" | "file" | "other" }], entryCount, truncated, checkedAt, cached, error }`。`probeMode == "local"` 下若 `mountpoint -q` 返回非零，还会只读检查 `/proc/fs/nfsd/exports` 与 `/etc/exports`，命中活跃 NFS 导出时上报 `mounted: true`、`mountCheckMethod: "nfs_export"`、`health: "healthy"`。`diskUsage` 本机通过 `shutil.disk_usage`、远端通过 `df -B1 -P -- "$p/"` 获取，`inodeUsage` 本机通过 `os.statvfs`、远端通过 `df -i -P` 获取（不可用时为 `null`；剩余 Inode 为 0 或使用率 >= 99.5% 时 `inodeExhausted: true` 并附带 `warning`）；`entries` 为当前目录只读列表（隐藏点文件，目录优先、按名称排序，最多 `maxEntries` 项），`entryCount` 为非隐藏项总数，`truncated` 表示超出 `maxEntries`；时间戳均为 Hub 时钟毫秒。
  - `PUT /api/plugins/zones/storage/:zone`（`admin`，非管理员返回 `403 FORBIDDEN`，支持管理员 API Key 与 MCP `zone_storage_update(zone, mount_path, probe_node?, note?)`）：请求体 `{ mountPath, probeNode?, note? }`，校验 `zone`（`^[a-z0-9][a-z0-9_-]{0,31}$` 且不能为 `all`，否则 `400 INVALID_ZONE`）、`mountPath`（`validate_mount_path(..., require_posix=True)` 拒绝 `/`、裸 `/home`、`/etc`、`/proc`、`/sys`、`/dev`、`/boot`、`/root`、`/usr`、`/var`、`/run` 及 `.ssh` 等危险系统路径，允许 `/home/<user>/...`、`/mnt/...`、`/srv/...`、`/data/...`，探测阶段另校验规范解析真实根路径，否则 `400 INVALID_MOUNT_PATH` 或 `health: "error"`）、可选 `probeNode`（合法节点 ID 或空/`null`，否则 `400 INVALID_PROBE_NODE`）与 `note`（0..200 可打印字符，禁止控制/双向控制字符，否则 `400 INVALID_NOTE`）；通过 `registry.set_plugin_config("modules", "zones", ..., persist=True, replace=True)` 在锁内原子持久化（清单存在校验错误时拒绝并返 `409 MANIFEST_INVALID`），清除该 Zone 缓存，先经 `HubStore` 记录含 `before`/`after` 差异的 `zones.storage.update` 审计日志再立即重探，返回 `{ ok: true, zone, persisted }`。
  - `DELETE /api/plugins/zones/storage/:zone`（`admin`，支持管理员 API Key 与 MCP `zone_storage_reset(zone, confirm=true)`）：移除 `modules.zones.zones` 中该 Zone 的自定义配置并持久化、清除缓存、记录 `zones.storage.reset` 审计日志，返回 `{ ok: true, reset: true, zone, persisted }`；若该 Zone 原本无自定义覆盖，则不重写磁盘配置并直接返回 `{ ok: true, zone, reset: false, persisted: false }`。
  - `POST /api/plugins/zones/storage/:zone/refresh`（`viewer+`）：清除 `:zone`（或 `:zone = "all"` 全部 Zone）缓存并立即重探，返回 `{ ok: true, zones, zone?, checkedAt }`。
  - 错误：`zone` 非法 → `400 INVALID_ZONE`；未知 Zone → `404 ZONE_NOT_FOUND`；`subpath` 非法、越界或未指定 `zone` → `400 INVALID_SUBPATH`；`refresh` 不是严格布尔（接受 `true/false/1/0/yes/no/on/off`，大小写不敏感）→ `400 INVALID_PARAMETER`；未登录 → `401`。模块禁用时路由不存在（`404 NOT_FOUND`）。
- **ASGI 部署形态（`rexp/hub/asgi.py`，`rexp hub serve --asgi`）**：`create_hub_asgi_app(hub_dir=None, *, host, port, plugins_config_path, mock_mode, monitoring_mode, allowed_hosts, web_root, enable_legacy_api=True, …) -> FastAPI` 与 `serve_hub_asgi(hub_dir, host, port, *, cert, key, allow_http, …)`（Uvicorn，`proxy_headers=False`）。`/mcp` 与 `/mcp/` 由官方 FastMCP（`stateless_http=True`、`json_response=True`，无会话、无 307 跳转）提供同一组 32 个工具（入口拒绝 `NaN`/`Infinity`/`1e999` 非严格 JSON，返回 JSON-RPC `-32700` HTTP 400；在进入 Pydantic 校验前执行 `normalize_mcp_tool_arguments` 进行双向 `camelCase <-> snake_case` 别名映射并对冲突重复参数或未知参数返回 `-32602`；并与 `rexp/hub/mcp.py` stdio MCP 共用 `MCP_TOOL_SPECS` 描述、参数键与 `ToolAnnotations`）；`/api/*` 与 `/api/v1/hub/*` 的路径、包络、重复安全头（含 `X-Forwarded-Proto`）与 404/405 错误格式与 `HubHTTPServer` 一致；`/api/stream` 与 `/events` 为同一 SSE 流（`/events` 在标准库服务器上同样可用）。`GET /api/plugins/nodes-admin/hosts` 为严格 `admin`-only；`user_node_bindings` 与 `probe-uid` 统一拒绝 `< 1000` 或超界的系统 UID（`400 INVALID_UID`）。
- **Slurm 作业代码/文件暂存、多项目调度与等待 API（`modules/jobs` + `rexp/hub/job_staging.py`）**：
  - `POST /api/plugins/jobs/stage`（`writer+`）：支持 JSON `{ files?, archiveBase64?, label?, ttlSeconds? }` 或流式 `application/gzip` / `application/x-tar` / `application/octet-stream`（附可选请求头 `X-REXP-Stage-Label`、`X-REXP-Stage-Sha256`、`X-REXP-Stage-TTL`，默认上限 256 MiB 压缩 / 1 GiB 解压 / 10000 文件）；按内容 SHA-256 去重并保留原始字节，返回 `{ ok: true, stageId, sha256, sizeBytes, fileCount, deduplicated, label, createdBy, createdAt, expiresAt, files: [{ path, size, sha256, md5 }] }`。
  - `HEAD /api/plugins/jobs/stages/:stageId` 与 `GET /api/plugins/jobs/stages/:stageId`（`viewer+` 本人或 `admin`）：查重预检（命中续期）与元数据查询；`GET /api/plugins/jobs/stages` 列表；`DELETE /api/plugins/jobs/stages/:stageId` 删除（有活跃 Pin 时返回 `409 STAGE_IN_USE`）。
  - `GET /api/plugins/jobs/stages/:stageId/download`：流式返回 `.tar.gz`（附 `X-REXP-Stage-Sha256`），仅认 `Authorization: Bearer <token>` 单作业 HMAC-SHA256 令牌或主端口常规认证本人/管理员（不接受 `?token=` 查询串）；云节点反向隧道专连独立 `StageDownloadServer`（`plugins.modules.jobs.stageListenHost`/`stageListenPort`），除 `/download` 外全部返回 `404`，绝不向容器暴露 Hub 主 API。
  - `POST /api/plugins/jobs/submit` 与三端 MCP `slurm_submit_job` 支持 `stage_id`（`stageId`）、`stage_target_dir`（`stageTargetDir`）、`inline_files`（`inlineFiles`，与 `stage_id` 互斥，且仅限非 `interactive` 作业）、`candidate_nodes`（`candidateNodes`，与 `nodelist` 互斥，自动转分区 `--exclude` 实现任一空闲即跑）、`project`（项目标签，写入 Slurm `--comment` 与 `job_meta`）以及 Enroot + Pyxis 容器字段：`container_image`（`containerImage`，OCI URI 或绝对 `.sqsh` 路径）、`container_mounts`（`containerMounts`，最多 32 条 `host_src:ctr_dst[:ro|rw]`，禁止挂载 `/`、`/etc`、`/proc`、`/sys`、`/dev`、`/boot`、`/run/munge`、`/var/run/munge`、`/var/lib/munge`、`/var/lib/slurm`、`/var/spool/slurm`、`/run/rexp-preempt`、`/.ssh` 及 Hub 状态目录）、`container_workdir`（`containerWorkdir`）、`container_writable`（`containerWritable`）、`container_remap_root`（`containerRemapRoot`）、`container_name`（`containerName`）、`container_save`（`containerSave`，须位于已配置镜像目录或 `workdir` 内的 `.sqsh`）、`container_mount_home`（`containerMountHome`，`false` 传 `--no-container-mount-home`）。当指定 `stage_id` 且 `workdir` 位于 `stage_target_dir` 内时，`sbatch` 自动传 `--chdir=/tmp` 与默认 `--output=/tmp/rexp-slurm-%j.out`，由暂存引导脚本先创建并进入 `$REXP_STAGE_DIR`；同时指定 `stage_id` 与 `container_image` 时，宿主机完成拉取校验解压后再将 `$REXP_STAGE_DIR` 以读写方式挂载进 `srun --container-mounts=...` 并以 `env -u LD_PRELOAD bash -lc` 启动用户命令。作业列表与历史统一返回 `container` 元数据；目标节点已知不支持 Enroot+Pyxis（如 `zone-cloud` 或 Windows/WSL2）时快速拒绝并返回 `400 CONTAINER_UNSUPPORTED_ON_NODE`。
  - **Enroot + Pyxis 容器目录与镜像导入 API（`modules/jobs`）**：
    - `GET /api/plugins/jobs/capabilities` 每节点新增 `containerSupported: bool | null` 与 `containerRuntime: { supported, engine, pyxis, enroot, enrootVersion, imageDirs, localImages }`。
    - `GET /api/plugins/jobs/containers[?refresh=1]`（`viewer+`，MCP `slurm_container_images`）：返回 `{ ok: true, available, engine: "enroot+pyxis", supportedNodes, unsupportedNodes, unknownNodes, imageDirs, localImages, presets }`。
    - `POST /api/plugins/jobs/containers/import`（`writer+`，MCP `slurm_import_container_image`）：请求 `{ image, name?, targetDir?, node?, partition? }`，在容器可用节点提交轻量 CPU 作业（`gpuCount=0, cpus=4, memMb=8192, timeLimit="01:00:00"`）原子执行 `enroot import -o <tmp.sqsh> <uri> && mv -f <tmp.sqsh> <final.sqsh>`，返回 `{ ok: true, jobId, node, image, enrootUri, outputPath, state }`。
    - `DELETE /api/plugins/jobs/containers/images?path=<sqsh>[&node=<node>]`（`admin`）：严格校验 `.sqsh` 路径位于已配置 `imageDirs` 内且拒绝符号链接（`lstat` + `O_NOFOLLOW`）后删除本地镜像；可选 `node` 指定执行删除的目标节点。
  - `POST /api/plugins/jobs/:jobId/cancel`（`writer+`，本人或管理员）：支持 `onlyIfOwnPending: true`（MCP `slurm_cancel_job` 在未传 `confirm: true` 时透传）：严格核对作业归属为当前调用者且状态严格为 `PENDING`（仅依据规范 Slurm `job_state`，排除 `RUNNING`/`SUSPENDED`/`CONFIGURING` 等非排队态，允许 `sched/backfill` 写入的未来预计 `startTime`），底层原子执行 `scancel --state=PENDING`；已启动、非 `PENDING` 或非本人作业时均返回 `409 CONFIRMATION_REQUIRED`（常规非管理员取消他人作业返回 `403 FORBIDDEN`）。
  - `PATCH /api/plugins/jobs/:jobId`（`writer+`，本人或管理员）与 MCP `slurm_update_job`：封装 `scontrol update` 修改排队（`PENDING`）作业的 `nodelist` / `candidate_nodes` / `exclude_nodes` / `partition` / `time_limit`（保留既有基线节点约束且校验新放置节点绑定；非 `PENDING` 修改节点/分区返回 `409 JOB_NOT_PENDING`）。
  - `POST /api/plugins/jobs/wait`（`viewer+`，本人或管理员）与 MCP `slurm_wait_jobs`：监听 1..50 个作业 ID（`mode="any"|"all"`，`timeoutSeconds` 1..300），通过共享 `JobWaitBroker`（0.5s 单飞 `squeue` 缓存 + 批量 `sacct` 终态查询；并发上限每用户 8 / 全局 32，超限返回 `429 TOO_MANY_REQUESTS`；ASGI 形态下原生异步等待不阻塞线程池），任一/全部离队即返回 `sacct` 终态、退出码与耗时。
  - `GET /api/plugins/jobs/reservations`、`PUT/DELETE /api/plugins/jobs/reservations/:node` 与 MCP `slurm_reserve_node`：按项目预留/释放节点（持久化于 `plugin_kv`，未知节点返回 `404 NODE_NOT_FOUND`；MCP 语义显式区分 `project` 预留与 `release=true` 释放，未传 `project` 且 `release=false` 时报错而非静默释放）；`submit_job` 对显式跨项目指定报 `409 NODE_RESERVED_FOR_PROJECT`，对分区/候选集合提交自动排除其他项目预留节点；`GET /api/plugins/jobs/list` 附带 `project` 及实时 GPU 指标 `gpuSmPct`/`gpuPowerW`/`gpuMemUsedMiB`/`gpuMetrics`（仅在实时 `pmon` 有效且时间戳不早于作业启动时输出）；`GET /api/plugins/jobs/capabilities[?includeEnv=1]` 与 `cloud/instances` 暴露每节点 `reservedProject` 与 `envProfile`（推荐 Python / venv / 模型目录清单）。
- `GET /api/plugins/cloud/{providers,instances}`、`GET /api/plugins/cloud/slurm-attachments`、`POST /api/plugins/cloud/:provider/instances/:instanceId/slurm-{attach,detach}`、`GET /api/plugins/cloud/:provider/{wallet,bills}`、`GET /api/plugins/cloud/:provider/instances/:instanceId/ssh`、`POST /api/plugins/cloud/:provider/instances/:instanceId/power`：自动脱敏密码与凭据；`power` 支持 `tier`（AutoDL Standard/Pro 路由）且 `action="release"` 强制要求 `confirm: true`；`instances` 透传 `regionErrors` 与厂商报错；未配置凭据时返回 `configured: false`。
  - **Cloud-to-Slurm 26.11 自动化接入与调和（`rexp/hub/slurm_cloud.py` + `cloud_slurm_attachments` SQLite 表）**：
    - SQLite 表 `cloud_slurm_attachments`（主键 `(provider, instance_id)`）列：`provider`、`instance_id`、`node_name`、`partition`、`local_port`、`ssh_host`、`ssh_port`、`jump_host`、`gpu_type`、`gpu_count`、`status`（`attaching`/`attached`/`detached`/`error`）、`tunnel_pid`、`attached_at_ms`、`updated_at_ms`、`last_error`、`created_by`、`ssh_user`、`preemption_enabled`（默认 `0`）。
    - 插件配置 `plugins.modules.cloud.slurmCloud`（默认 `enabled: false`、`partition: "zone-cloud"`、`clusterName: "rexp"`、`portRange: [16818, 16899]`、`autoAttachProviders: []`、`reconcileIntervalSeconds: 60`、`forceJumpHost: false`、`grantContainerRoot: false`、`containerRootUsers: []`、`enablePreemption: false`（**默认关闭**，显式置 `true` 或在 `slurm-attach` 传 `enablePreemption: true` 才启用云容器无感借卡）、`preemptCudaCheckpointPath: "/usr/local/bin/cuda-checkpoint"`、`preemptGateLibPath: "/usr/local/lib/rexp/librexp_gpu_gate.so"`、`preemptHooksDir: ""`、`preemptDefaultBorrowUser: ""`、`preemptMinIdleSeconds: 60`、`preemptMemReserveMiB: 8192`、`hubStageForwardPort: 16800`、`hubLocalHost: "127.0.0.1"`、`hubLocalPort: 0`；`controllerHost`/`controllerIp`/`jumpHost`/`sshKey`/`sshConfigPath`/`debBundlePath`/`syncUsers`/`hubConfigPath` 均仅从本地配置读取，不写入公开仓库；开启 `forceJumpHost: true` 时强制要求配置 `jumpHost` 且所有接入/纳管均走跳板；开启 `grantContainerRoot: true` 时仅向 `containerRootUsers` 白名单授予容器内免密 `sudo`（注意容器含全集群共享 `slurm.key`，仅限单租户或管理员账号；内核设 `NoNewPrivs=1` 的容器如 AutoDL 会跳过 `apt-get install sudo` 并按用户创建隔离的 `0700` 本地 NVMe 目录）；开启 `enablePreemption: true` 时按离线零外网包自动推送 `cuda-checkpoint`、`librexp_gpu_gate.so`、真实 Slurm 借卡钩子与纯标准库 `rexp.preempt.standalone_cli` 运行时，自动映射容器非零 `/dev/nvidia<N>` 至 `slurm_to_physical_gpu` 并以 `env-pgid` 模式启动 `rexp-preemptd`（无 `CAP_SYS_PTRACE` 容器内由 `CheckpointExecutor` 自动同 UID 降权执行 `cuda-checkpoint`），卸载或回滚时先优雅 `SIGTERM` 恢复已借出 Owner 再清理；当 `hubStageForwardPort > 0` 时，云端 SSH 隧道额外建立 `-R 127.0.0.1:<hubStageForwardPort>:127.0.0.1:<stageListenPort>` 指向独立的纯暂存下载监听器 `StageDownloadServer`；开启 `useSudo: true` 时 Hub 主机需为服务用户放行受限免密 sudo 读写 `slurm.conf`/`gres.conf`/`slurm.key` 与执行 `scontrol reconfigure`）。
    - `GET /api/plugins/cloud/slurm-attachments[?includeDetached=true]`（认证用户 `viewer+`）：返回 `{ enabled, autoAttachProviders, partition, enablePreemption, attachments: [...] }`（每条附 `preemptionEnabled`；`--mock` 模式下由 `MockProvider` 返回有状态演示记录并标注 `mock: true`）。
    - `POST /api/plugins/cloud/:provider/instances/:instanceId/slurm-attach`（`admin` 角色，非管理员返回 `403 FORBIDDEN`）：接受 `{ nodeName?, partition?, gpuType?, gpuCount?, jumpHost?, sshKey?, host?, port?, user?, enablePreemption? }`；校验节点名（`^[a-z0-9][a-z0-9-]{1,47}$`）与卡型（`^[a-z0-9_]{1,32}$`），全部外部调用使用 `shell=False`；自动探测直连 TCP 并在失败时回退 `jumpHost`，写入受管 SSH 配置块、容器 `cgroup.conf`（`CgroupPlugin=disabled`）、`slurm.conf`（`auth/slurm` + `cred/slurm` + `proctrack/linuxproc` + `task/none` + `jobacct_gather/none` + `slurmd -C` 精确拓扑 `RealMemory * 0.92`）、`gres.conf`、`/run/slurm` 与 `/var/spool/slurmd`（`root:root 0755`）、fail-open 钩子桩（当 `enablePreemption=true` 时升级为离线预置真实无感借卡钩子与 `rexp-preemptd` `env-pgid` 守护）与 `uid >= 1000` 执行账号，启动双向 SSH 隧道，更新 Hub `slurm.conf`/`gres.conf`/`static-ssh` 主机与 `user_node_bindings`（复制通配 `*` 绑定）并重载 `slurmctld`，同时记录 `TelemetryStore` 事件与 `HubStore.audit_log`（`cloud.slurm.attach`）。
    - `POST /api/plugins/cloud/:provider/instances/:instanceId/slurm-detach`（`admin` 角色，严格要求布尔 `confirm: true`，否则 `400 CONFIRMATION_REQUIRED`）：停止隧道，清理 Hub `slurm.conf`/`gres.conf`/`sshConfigPath`/`static-ssh`/`user_node_bindings` 与遥测节点并重载 `slurmctld`，更新 SQLite 为 `detached` 并写入审计（`cloud.slurm.detach`）；后台调和线程按 `reconcileIntervalSeconds` 自动卸载状态变为 `shutdown`/`stopped`/`terminated`/`missing`（且对应 Provider 无错误）的已接入实例，并按 `autoAttachProviders` 仅自动接入全卡运行中（`status == "running"` 且 `not nonGpuMode`）的新实例。
  - **SCNet BW1000 HPC/Slurm 与 `efile` HTTP 路由（`/api/plugins/cloud/scnet/*`）**：`GET /api/plugins/cloud/scnet/hpc/clusters[?clusterId=]`（认证用户；省略 `clusterId` 时通过 `SCNetProvider.list_regions()` 自动发现授权非 `0` 区域，不泄露 token）、`GET /api/plugins/cloud/scnet/hpc/queues[?clusterId=&jobManagerId=]`（默认首个授权集群与首个 `jobManagerId`）、`GET /api/plugins/cloud/scnet/hpc/jobs[?clusterId=&jobManagerId=&limit=50]`（`limit` 经 `parse_strict_int` 校验，上限 200）、`POST /api/plugins/cloud/scnet/hpc/jobs/submit`（`writer`/`admin`；校验整数/布尔并保留 BW1000 `ppn >= 15` 护栏，违例返回 `400 BW1000_LOW_PPN`，成功写入 `TelemetryStore` 审计事件）、`POST /api/plugins/cloud/scnet/hpc/jobs/:jobId/cancel`（`writer`/`admin`；强制严格布尔 `confirm: true`，否则 `400 CONFIRMATION_REQUIRED`，成功写入审计事件）、`GET /api/plugins/cloud/scnet/efile/ls[?clusterId=&path=]`（认证用户，路径强制绝对 POSIX 且拒绝 `..` 穿越）、`POST /api/plugins/cloud/scnet/efile/mkdir`（`writer`/`admin`，成功写入审计事件）。当 `scnet` 未配置且 `mock` Provider 激活时返回合成公开安全演示数据（零私网 IP、零真实用户名）并保留全部护栏；`ValueError` 映射 `400`、`RuntimeError` 映射 `502`、缺少 Provider 映射 `503 SCNET_UNAVAILABLE`。
  - `SCNetProvider` 底层扩展方法：`list_regions()`、`default_efile_home(cluster_id)`、`list_hpc_clusters(cluster_id)`、`list_hpc_queues(cluster_id, job_manager_id)`、`list_hpc_jobs(cluster_id, job_manager_id, limit=50)`、`submit_hpc_job(...)`（BW1000/DCU 队列或 `dcu > 0` 默认强制 `ppn >= 15` 防 4 核 cgroup OOM，显式 `allow_low_ppn=True` 可覆盖；`extra_job_info` 禁止大小写无关覆盖受保护键 `GAP_PPN`/`GAP_DCU`/`GAP_QUEUE`/`GAP_NNODE`/`GAP_WORK_DIR`/`GAP_STD_OUT_FILE`/`GAP_STD_ERR_FILE`/`GAP_ENV_FILE`）、`cancel_hpc_job(cluster_id, job_manager_id, job_id)`、`efile_ls(cluster_id, path)` 与 `efile_mkdir(cluster_id, path)`。
- **外部认证多节点账号绑定与旧账号关联（`account-bindings` 模块 + `HubStore.user_node_bindings`）**：
  - SQLite 表 `user_node_bindings`（`hub.db`，主键 `(username, node_id)`）扩展列：`server_username TEXT NOT NULL DEFAULT ''`（节点侧真实 POSIX 用户名，迁移时回填为 `username`）、`auth_provider TEXT NOT NULL DEFAULT 'local'`、`linked_legacy_user TEXT`、`updated_at TEXT`；`uid = -1` 为未解析 UID 哨兵值（对外序列化为 `null` 且旧 `get_binding` 不返回哨兵行）。
  - `GET /api/plugins/auth/bindings/me[?nodeId=<id>]`（`viewer+`）：返回 `{ username, authProvider, linkedLegacyUser, linkedAt, bindings[], nodeUsernames, resolvedServerUsername? }`。
  - `GET /api/plugins/auth/bindings[?username=&nodeId=]`（`admin`）：返回全员按节点绑定列表与 `byUser` / `legacyLinks` 汇总。
  - `PUT /api/plugins/auth/bindings`（`admin`）：新增或更新 `{ username, nodeId, serverUsername, uid?, authProvider?, linkedLegacyUser? }`；拒绝非法 POSIX 用户名 / 节点名 / `uid <= 0`（`400`）与系统特权账号（`root`/`daemon`/`slurm`/`munge`/`nobody`/`sshd` 等，`403 PRIVILEGED_ACCOUNT_FORBIDDEN`）。
  - `DELETE /api/plugins/auth/bindings`（`admin`）：按 `{ username, nodeId, serverUsername? }`（支持 Query 或 JSON Body）删除绑定，支持 `serverUsername` Compare-and-Delete（不匹配返回 `404`）。
  - `POST /api/plugins/auth/link-legacy`（`viewer+`）：携带 `{ legacyUsername, password }` 关联历史本地 Hub 账号；在锁外执行 200k 次 PBKDF2-SHA256 口令校验并加锁复验 `password_hash`/`enabled` 防 TOCTOU；按 `COALESCE(NULLIF(server_username,''), username) = legacy_server_user` 仅领养旧用户自有 Linux 账号节点绑定；非管理员禁止关联管理员或绑定到特权 Linux 账号的旧账号（`403 PRIVILEGE_ESCALATION_DENIED`），1:1 关联不可篡改（`409 ALREADY_LINKED_TO_ANOTHER_LEGACY` / `LEGACY_ALREADY_LINKED`）；禁止通过 `strategy="api-key"` 调用。
  - **个人 API Key（`HubStore.user_api_keys` 表，MCP / REST API `Authorization: Bearer rexp_...` 认证）**：
    - 表结构 `user_api_keys` 列：`id TEXT PRIMARY KEY`、`auth_subject TEXT NOT NULL`、`auth_provider TEXT NOT NULL DEFAULT 'forward-auth'`、`name TEXT NOT NULL`、`key_prefix TEXT NOT NULL`、`key_hash TEXT NOT NULL UNIQUE`、`role TEXT NOT NULL DEFAULT 'viewer'`（最小权限兜底）、`created_at TEXT NOT NULL`、`expires_at TEXT`（可选 UTC ISO 过期时间，支持旧库幂等 `ALTER TABLE` 迁移）、`last_used_at TEXT`、`revoked_at TEXT`（索引 `idx_user_api_keys_subject`）。
    - `GET /api/plugins/account-bindings/api-keys[?all=1]`（`viewer+`；`?all=1` 或 `?all=true` 仅 `admin`，非管理员返回 `403 FORBIDDEN`）：按当前活跃 `auth_provider` 过滤返回本人（或全员）API Key 元数据（`id`, `authSubject`, `authProvider`, `name`, `keyPrefix`, `role`, `createdAt`, `expiresAt`, `lastUsedAt`, `revokedAt`，绝不返回明文或 `key_hash`）。
    - `POST /api/plugins/account-bindings/api-keys`（`viewer+`；当 `strategy="none"` 或未认证会话时拒绝返回 `400 AUTH_REQUIRED_FOR_API_KEY`；禁止嵌套由 `strategy="api-key"` 签发返回 `403 FORBIDDEN`）：接受 `{ name, expiresInDays? }`（`name` 1..64 字符，拒绝 C0/DEL/C1 `0x80..0x9F` 与 Unicode bidi 控制字符返回 `400 INVALID_NAME`；`expiresInDays` 可选，为 `null`/省略表示永不过期，否则须为严格整数 `1..365` 否则返回 `400 INVALID_EXPIRES`），生成 `rexp_<48hex>` 并以 SHA-256 存入 `user_api_keys`，角色继承签发者当前角色（未知角色按 `viewer` 最小权限兜底），仅创建响应返回一次完整明文 `apiKey`；与 `audit_log`（`auth.api_key.create`）在同一 SQLite 事务内原子提交（失败自动 `rollback`）。
    - `DELETE /api/plugins/account-bindings/api-keys/:key_id`（本人或 `admin`，禁止 `strategy="api-key"` 调用返回 `403 FORBIDDEN`）：仅在 `revoked_at IS NULL` 首次吊销时在同一 SQLite 事务内更新 `revoked_at` 并写入 `audit_log`（`auth.api_key.revoke`）；重复吊销幂等返回 `200` 且不重复写审计。所有 `account-bindings` 路由在 `HubStore` 不可用时返回 `503 SERVICE_UNAVAILABLE`。
    - `authenticate_hub_request`（`rexp/hub/kernel/host.py`）统一接入 `rexp/hub/asgi.py`（通过 `anyio.to_thread.run_sync` 异步卸载）与 `rexp/hub/http_api.py`（`rexp hub serve` 默认服务，向 `/api/stream` 与微内核路由传入 `hub_store`）的 `/mcp`、`/api/stream` 与 `/api/*`：当主认证返回 `None` 且未处于 fail-closed（`is_auth_fail_closed == False`）、`active_auth_id != "none"` 且 `account-bindings` 模块启用时，大小写无关扫描唯一 `Authorization` 请求头（拒绝重复或空头穿透），先以 `^rexp_[0-9a-f]{48}$` 预过滤再核验 `revoked_at IS NULL`、`auth_provider == active_auth_id` 与 `expires_at` 未过期，校验后复查 `is_auth_fail_closed` / `active_auth_id` / 模块状态防 TOCTOU，DB 异常记告警并返回 `401`（绝不返回 `500`）；`last_used_at` 在释放 `HubStore._lock` 后通过独立短超时连接（`timeout=1.0`、`busy_timeout=1000`）按 60s 节流（失败退避 30s）更新。
- **Google Colab Provider 与调度模块（`colab` Provider + `colab` Module + SQLite `colab_jobs`/`colab_pooled_sessions`/`colab_session_owners`）**：
  - `GET /api/plugins/colab/status[?includeUsage=true&account=...]`：返回 `{ id: "colab", enabled, configured, cliAvailable, binary, proxyConfigured, proxyUrl, defaultAccount, accounts[], minCcuBalance, maxBurnRate, maxConcurrencyPerAccount, scheduler, usage? }`；未安装 `colab` CLI 或缺少 OAuth 凭据时静默返回 `configured: false` / `cliAvailable: false`。
  - `GET /api/plugins/colab/sessions[?account=...]`：列出实时 `colab sessions`（含脱敏代理后的 `sshProxyCommand`）与 SQLite 池化会话 `pooledSessions[]`。
  - `POST /api/plugins/colab/sessions`（`writer+`）：创建会话 `{ name?, gpu?, tpu?, highMem?, account?, pooled?, idleTimeoutSeconds?, minCcuBalance?, maxBurnRate? }`；底层 `ColabProvider.create_session` 采用 `timeout_s=max(self.timeout_s, 210.0)` 以兼容 `google-colab-cli` 的 503 指数退避重试；校验 CCU 守卫（`maxBurnRate` 取服务端与请求端最严最小值，违例 `409 CCU_GUARD_REJECTED`）及账号并发上限（实时会话 + 运行作业占位达到 `maxConcurrency` 返回 `409 CONCURRENCY_LIMIT_EXCEEDED`）。
  - `POST /api/plugins/colab/sessions/:name/stop`（`writer+`）：停止指定会话；强制要求严格布尔 `confirm: true`（否则 `400 CONFIRMATION_REQUIRED`）、仅 `admin` 或会话创建者可停（否则 `403 FORBIDDEN`），且会话处于 `busy`（有运行中作业）时拒绝停止（`409 SESSION_BUSY`）。
  - `GET /api/plugins/colab/jobs[?status=&account=&mode=&limit=50]` 与 `GET /api/plugins/colab/jobs/:jobId/logs[?tail=200]`：查询 SQLite 持久化作业记录与截断日志尾部。
  - `POST /api/plugins/colab/jobs/submit`（`writer+`）：提交 `{ mode: "ephemeral" | "pooled", command?, script?, args?, name?, account?, gpu?, tpu?, highMem?, sessionName?, idleTimeoutSeconds?, minCcuBalance?, maxBurnRate?, rejectIfBusy? }`；`script` 受 `allowedScriptRoots` 白名单约束（未配置或越界返回 `403 FORBIDDEN_SCRIPT_PATH`）；`ephemeral` 使用 `colab run -- <script>`、`pooled` 复用匹配池化会话执行 `colab ssh -s <session> -- <cmd>` 并由后台 reaper 自动空闲停止（异形池化或 `ephemeral` 启动前先停同账号空闲池化会话；停止失败恢复 `ready` 供重试）；`rejectIfBusy: true` 超限时返回 `429 CONCURRENCY_LIMIT_EXCEEDED`。
  - `POST /api/plugins/colab/jobs/:jobId/cancel`（`writer+`）：强制要求 `confirm: true`（否则 `400 CONFIRMATION_REQUIRED`），终止排队或运行中任务（可选 `stopSession: true`）。
- **海光 DCU / ROCm 采集器（`hygon-dcu` Collector）**：`HygonDcuCollector` 支持 `accelerator` 为 `dcu` / `amd` / `rocm` 的 SSH 或本机节点，执行 `/opt/dtk/env.sh` + `/opt/hyhal/bin/hy-smi`（兼容 `hy-smi` 与 `rocm-smi --json` 回退）输出标准 `GpuMetric`（含 BW1000 64GB `memTotalMiB=65536`、`util`、`tempC`、`powerW`、`processes` 及故障卡屏蔽）写入 `TelemetryStore`。
- **事件触发透明借卡 API（`/api/preemption/*` 与 64B `RexpGateShm`）**：
  - `RexpGateShm`（64 字节小端二进制）：`offset 0` 为 `uint8 state`（`0=ACTIVE`、`1=LENT_OWNER`、`2=FROZEN_BORROWER`），`offset 1` 为 `version=1`，`offset 2` 为 `uint8 checkpointed`（`0=State A 未检查点`、`1=State B 已检查点`，为 1 时拦截门永不 fail-open 进入 `libcuda.so.1`），`offset 3` 为 `reserved0=0`，`offset 4..7` 为 `magic=0x50584552`，`offset 8..11` 为 `owner_pid`，`offset 12..15` 为 `generation`，`offset 16..63` 零填充；作业进程严格 `O_RDONLY`/`PROT_READ` 只读映射，守护进程原地 `pwrite` 更新。
  - `GET /api/preemption/status`（`viewer+`）：返回 `ok_envelope({ enabled, nodes: [{ nodeId, slurmNode, available, isolationMode, memAvailableMiB, memReserveMiB, cudaCheckpointAvailable, gateLibAvailable, error, gpus: [{ index, state, eligible, disabledReason, ownerJobId, ownerPid, ownerVramMiB, ownerIdleStreakSec, effectiveMinIdleSec, predictedIdleSec, borrowerJobId, borrowerName, borrowerPid, borrowerState, lastReclaimMs, lastReclaimTrigger }] }], borrowJobs: [...], recentEvents: [...] })`。
  - `POST /api/preemption/borrow`（`writer+`）：提交 `{ name, command, node?, gpuIndex?, workdir?, logPath?, autoRequeue?, env? }`，返回 `ok_envelope({ borrowId, name, node, gpuIndex, state, logPath, job })`。
  - `POST /api/preemption/borrow/:borrowId/cancel`（`writer+`）：安全取消（强制 `#53` suspend-before-kill），返回 `ok_envelope({ borrowId, node, state: "CANCELLED", suspendBeforeKill })`。
  - `GET /api/preemption/borrow/:borrowId/logs?lines=200&node=...`（`viewer+`）：强制防符号链接越权日志尾读，返回 `ok_envelope({ borrowId, node, path, lines, content, truncated })`。
  - `POST /api/preemption/reclaim`（`admin`）：同步回收指定节点 GPU `{ node, gpuIndex, reason? }`，返回 `ok_envelope({ node, gpuIndex, reclaimed, durationMs, state })`。
  - `MonitorSnapshot` 叠加字段：`GpuMetric` 可选附加 `preemption?: { state, borrowerJobId?, borrowerName?, borrowerState?, ownerJobId?, idleStreakSec?, lastReclaimMs? }`；新增 3 个 MCP 工具 `preemption_status`（`viewer+`）、`preemption_submit_borrow`（`writer+`）、`preemption_cancel_borrow`（`writer+`，强制 `confirm: true`）；连同 `slurm_container_images`（`viewer+`）、`slurm_import_container_image`（`writer+`）、`slurm_stage_files`/`slurm_wait_jobs`/`slurm_update_job`/`slurm_reserve_node`、`zone_storage_info`（`viewer+`，只读）、管理员工具 `zone_storage_update` / `zone_storage_reset`（`admin`，重置强制 `confirm: true`）、5 个 SCNet HPC/efile 工具（`scnet_hpc_queues` / `scnet_hpc_jobs` / `scnet_efile_ls` 为只读 `viewer+`；`scnet_hpc_submit` / `scnet_hpc_cancel` 为写入 `writer+`，提交强制 BW1000 `ppn >= 15` 护栏且取消强制 `confirm: true`）以及 2 个云实例 Slurm 接入管理员工具（`cloud_slurm_attach` / `cloud_slurm_detach`，卸载强制 `confirm: true`），MCP 总计 32 个工具（只读 15 / 写入需确认 11 / 管理员 6）。只读工具 `monitor_snapshot` 与 `slurm_capabilities`（HTTP `/mcp` 与 stdio `rexp/hub/mcp.py` 一致）接受可选参数 `min_free_vram_gb`（GiB，0–1024），语义与上述 HTTP 查询参数相同。
- 中央控制面 HTTP API（`rexp hub serve`）：`/api/v1/hub/health`、`POST /api/v1/hub/auth/login|logout|password`、`GET/POST/DELETE /api/v1/hub/auth/mcp-token`（一键签发/轮换/吊销个人长期 MCP Token，固定 `member` 最小权限且不登出 Web 会话）、`GET /api/v1/hub/auth/me`（含关联的 `server_username`/`server_uid`）、`GET /api/v1/hub/overview`（后台 5 秒定时采样，含 `nodes[]`、`activeRun` 逐卡映射与 `totals.by_gpu_model`）、`GET /api/v1/hub/runs`（跨节点汇总实验列表，默认全员透明只读并标注 `is_owner`/`can_manage`，支持 `?mine=1` 与 `?owner=`）、`GET /api/v1/hub/queue`（跨节点汇总等待队列，支持「全部节点」视图及 `?mine=1` / `?owner=` / `?search=`）、`GET /api/v1/hub/tune`（跨节点汇总 Ray Tune 参数搜索列表，支持 `?mine=1` 与 `?owner=`）、`POST /api/v1/hub/placement/preview`（跨节点智能选机预览）、`POST /api/v1/hub/submit`（按显卡型号/显存/环境跨节点自动选机提交）、`/api/v1/hub/nodes`、`POST /api/v1/hub/join-tokens`（签发一次性接入码与可直接复制的安装命令及分步指引）、`POST /api/v1/hub/nodes/join`（新节点安装完成后主动回调注册）、`POST /api/v1/hub/nodes/<node_id>/status`、`GET/POST /api/v1/hub/nodes/<node_id>/deploy`（查询节点已保存的部署配置与一键更新/改配/重启指令，或对 Hub 托管 SSH 隧道节点触发远程拉取更新与重启）、`DELETE /api/v1/hub/nodes/<node_id>`、`POST /api/v1/hub/nodes/<node_id>/submit`（向指定节点远程提交实验，节点对应 `POST /api/v1/submit`，上限 64 MiB）、`/api/v1/hub/users` 与 `POST /api/v1/hub/users/<username>`（管理员创建/编辑账号并关联 `server_uid`/`server_username`）、`GET /api/v1/hub/audit`，以及定向代理 `/api/v1/hub/nodes/<node_id>/*`（含 `/runs/<id>/results` 结构化结果、`/runs/<id>/file?path=` 文本文件只读、`/runs/<id>/actions/evaluate|analyze` 远程触发评测分析、`/tune/<id>/trials|charts|trial/<tid>|policy` 参数搜索查询与本人/管理员让位策略切换；列表/队列默认全员透明只读，管理写操作按归属严格校验）。

### 前端类型镜像（`web/src/types.ts`，Stage 2b）

`web/src/types.ts` 是上述 API 在前端的唯一镜像，全部新字段均为**可选**（缺省兜底，旧 Hub 仍可渲染）：

- `GpuMetric`：`pstate`、`slurmIndex`（`null` = 未纳管的故障屏蔽卡）、`excluded`/`excludedReason`、`drained`/`drainReason`、`owner: GpuOwner`（`source: "slurm" | "external" | "external_light"`，`jobId`/`jobName`/`user`/`pids`/`processName`，轻占用另带 `memUsedMiB`/`memFreeMiB`）、`stalled`/`stalledSince`/`stalledMinutes`、`memFreeMiB`、`lightOccupied`、`pmonAvailable`、`pmonSmPct`、`pmonMemPct`；`GpuProcess.user`、`smPct`、`memPct`、`pmonType`。`MonitorSnapshot`：`externalThreshold?: ExternalThreshold`（`freeMemMiB`/`freeMemPct`/`maxSmPct`/`maxMemPct`/`maxUtil`）、`zoneLabels?: Record<string, string>`、`filter?: { minFreeVramGb }`。界面规则：`lightOccupied` 或 `owner.source === "external_light"` 的卡（且未屏蔽、未撤下、无 Slurm 作业、非野进程）显示中性「轻占用」，不画警告色、不判僵尸卡，计为可调度；`pmonAvailable === true` 时前端以进程级 `pmonSmPct`/`pmonMemPct` 计算有效算力，避免 Blackwell R595 空载设备级 `util=100%` 误显满载。
- `NodeSnapshot`：`zone`、`features`、`slurmNode`、`slurmState`、`slurmGpuTypes`、`slurmGpusTotal`、`slurmCpusTotal`、`slurmCpusAlloc`、`slurmMemTotalMiB`、`slurmMemFreeMiB`、`slurmReason`、`drainedGpus: SlurmDrainedGpu[]`、`excludedGpus`、`excludedGpuReasons`、`physicalToSlurmIndex`、`gpuOwners`；`ClusterSummary`：`excludedGpus`、`drainedGpus`、`stalledGpus`、`lightOccupiedGpus`、`freeVramMiB`。
- `HealthGpuInfo`：`pstate`、`pciePowerSaving`、`pcieStatus`、`excluded`、`excludedReason`。界面规则：`pciePowerSaving` 或 `pcieStatus === "idle_power_saving"` 显示中性「P8 空载节能」，不画黄色警告三角；`excluded` 卡显示「故障屏蔽 / 原因 / 不参与调度与告警」。
- `PluginStatuses`：`schedulers`、`preemption_hooks`、`manifest: PluginManifestStatus`（`schemaVersion`/`configPath`/`loadedFromFile`/`valid`/`errors[]`）、`authFailClosed`、`entryPointErrors[]`；`PluginEntry.kind` 增加 `"scheduler"` / `"preemption"`。
- `StaticHostConfig`：`zone`、`features`、`excludedGpus`、`slurmNode`、`physicalToSlurmIndex`（编辑器原样保留）。
- `ApiKeyInfo` / `CreatedApiKey`：`id`、`authSubject?`、`authProvider?`、`name`、`keyPrefix`、`role`、`createdAt`、`expiresAt?`、`lastUsedAt?`、`revokedAt?`（`CreatedApiKey` 额外带一次性明文 `apiKey`）。
- 作业：`SchedulerStatus`、`JobCapabilities`（`partitions`、`gpuTypes[]`、`features.{all,precision,interconnect,vram,zones}`、`nodes: SlurmCapNode[]`，节点可带 `telemetryAvailable`/`maxFreeVramMiB`/`freeVramGpus`；`excludedByFreeVram`、`filter`）、`SlurmJob`（时间字段为 **Unix 秒**；`allocatedGpuIndices` 为 Slurm 序号，界面按快照中每卡 `slurmIndex` → `index` 反查物理序号显示（含仅配置 `excludedGpus` 自动推导映射的主机；节点无遥测时才退回 `physicalToSlurmIndex`）；`jobs/history` 降级（`historyAvailable: false` 或请求失败）时界面仅温和提示，不影响运行中/排队中作业）、`JobReport`、`SubmitJobPayload`、`SubmitJobDetails.interactive: InteractiveSession`（`sshCommand`/`srunAttachCommand`/`vscodeUri`/`workdir`/`node`）、`OkEnvelope<D>`。
- 云：`CloudProviderStatus`、`CloudInstance`（含 AutoDL `startMode`/`nonGpuMode`/`gpuHourlyPrice`；`mock: true` 为 `--mock` 演示实例，界面禁用其电源操作）、`CloudInstancesResponse`、`CloudWallet`、`CloudPowerAction`（`on`/`off`/`non_gpu`/`release`）、`CloudPowerResult`（HTTP 200 + `ok: false` 视为失败并提示 `message`）、`CloudSlurmAttachment` / `CloudSlurmAttachmentsResponse` / `CloudSlurmAttachPayload` / `CloudSlurmAttachResult` / `CloudSlurmDetachResult`。
- 区域：`ZoneId = "zone-a" | "zone-b" | "zone-c" | "cloud"`（`zone-c` = Zone C / 独立网，独立隔离网络区域；`zone-cloud` 统一映射至 `cloud` 且不参与 Zone 共享存储探测；监控区域筛选仅在有节点归属时显示，各区域显示名可通过 `plugins.modules.monitor.zoneLabels` 在本地配置）；`ZoneStorageHealth`、`ZoneStorageDirEntry`、`ZoneStorageEntry`、`ZoneStorageResponse` 镜像 `GET /api/plugins/zones/storage`，`api.getZoneStorage(zone?, refresh?)` 在旧 Hub（404 / 405 / 501）上返回 `null`、`ZONE_NOT_FOUND` 返回空报告；`web/src/lib/zone-storage-model.ts` 负责宽松解析与离线变量行生成（白盒单测 `web/test/zone-storage.test.ts`）。
- 错误：`api.ts` 的 `ApiError(message, status, code)` 同时解析 `error` 字符串与 `errorDetail.{code,message}`。
- Mock 演示数据：`rexp hub serve --mock` 为运行中的模拟作业 `101`/`102` 预置 `report`（`progress`/`stage`/`message`/`metrics`），仅在尚无同 ID 自报时写入。
