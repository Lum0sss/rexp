---
name: experiment-authoring
description: 为 REXP 设计实验、样本进度、适度频率的断点与评测脚本。编写或提交实验前读取。
---

# Experiment Authoring Skill

## 实验室共享队列中的源码与权限

实验室模式先用 `rexp info` 读取本节点资源及当前用户可用环境，使用 `rexp submit --project-dir <目录> --config <yaml>` 提交个人工作目录；禁止直接修改共享平台目录或其他成员的 run。平台用 OS UID 标记 owner，为每个 run 固化提交源码快照。运行入口和同目录辅助模块从该 run 的源码副本加载，使用 `__file__` 定位输入脚本资源，结果使用 `ctx.run_dir`；不要依赖原工作目录绝对路径。模型/数据不塞入源码快照，由成员权限可访问的外部资产路径读取。

环境使用登记返回的 `u<UID>_<name>` 或管理员维护的共享环境。worker 仅可上报当前 run 的进度、checkpoint、heartbeat、结果与状态，不能修改 owner、priority、分配资源或其他 run。设计 Ray Tune 时仍由平台为 trial 分配真实设备，不通过 Ray 自行占卡。优先级和让位策略由 Web 管理员调整；不要让脚本或 Agent 绕过管理接口。retry 复用原始快照；修改科研逻辑后创建新提交。

0.2.1 补充：在实验解释器内验证 TorchNPU，不给平台解释器安装科研框架。`doctor` 的 `accelerator_probe_error` 表示探测失败，不能当成没有设备。自定义 CANN 安装仍须准备兼容环境。Ray CPU 模板只在结束时保存计算 checkpoint；真实实验按代价选择保存间隔。真卡数值短测与持续负载展示用途不同，瞬时 0% 不能证明未使用 NPU。模板中的 `<PLATFORM_ROOT>` 必须替换成查询得到的绝对根目录，不依赖 SSH 当前目录。

本 Skill 供科研 AI Agent 使用：把用户的科研 Idea 变成规范的 Research Project、
Experiment、Evaluation、Analysis 与 Config，并确保平台规定的目录与资源纪律。

## 0. 设计前必读：获取平台事实（必须）

初始化后的 `default` 通常是独立环境 `<根目录>/env/default`，用于轻量 CPU 分析，
不保证具备 PyTorch/CUDA 或当前 baseline 的依赖。分析脚本选择 `environment: default` 时
按实际需求设置 `resources.gpu_count: 0`；训练、推理先检查已登记环境是否兼容，再决定复用或新建。

设计 config 之前，先获取平台当前的事实（硬件/环境/CUDA/调度窗口），
不要凭空假设 GPU、显存或环境名：

```bash
rexp platform info --json   # 结构化的平台事实（源码运行时用 python -m rexp）
```

返回的关键字段（schema_version 0.2）：

- `node.gpu_count` / `node.gpu_devices[]`：GPU 数量及逐卡显存；`node.gpu_vram_mb` 是最大单卡显存
- `node_policy.max_gpus_per_run`：节点允许单个实验最多使用的 GPU 数；`null` 表示无限制
- `platform_runtime.python_version` / `python_executable`：平台调度器的 Python，
  不代表实验环境，也无需安装 PyTorch
- `environments[]`：节点上已注册的实验环境（name / python / python_version /
  torch / cuda / cuda_available / conda_env / description）；PyTorch/CUDA 能力只看这里
- `default_experiment_environment.uses_platform_runtime`：为 true 时，未指定
  `environment:` 的实验会用平台 Python；需要特定依赖时显式选择已注册环境
- `models[]` / `datasets[]`：平台已登记的模型/数据集资产（name / source / repo_id /
  status / path），`path` 是服务端绝对路径，实验代码直接引用
- `schedule.latest_run_time` / `pause_before_minutes`：最晚运行时间与提前暂停分钟数

据此决策：

1. `environment:` 只能填 `environments[].name` 中的名字；省略 = `default`。
2. `resources.gpu_count` 不得超过可用卡数，也不得超过非空的
  `node_policy.max_gpus_per_run`（Ray 搜索的父池可超过，此限制按每个 trial 检查）；至少有该数量的卡分别满足 `min_vram_gb`。
  先看节点 `accelerator_backend`：CUDA 节点检查 `cuda_available`，昇腾节点检查
  `npu_available` / `npu_device_count`；NPU 环境的 `cuda_available=false` 是正常的。
  对应后端不可用或尚未探测时，先修复或刷新环境，不盲目提交。
3. `estimated_minutes` 必须满足：now + estimated_minutes <= latest_run_time
   （并预留 pause_before_minutes），否则调度器会 `WAITING_FOR_SCHEDULE`。
4. 显存预算：模型权重 + batch×seq×dtype + KV/attention buffer < 单卡显存。
5. 模型/数据集**必须**用平台已登记的资产：实验代码引用 `models[]`/`datasets[]` 的
   `path`（`local_files_only=True` 加载），禁止写死 AutoModel/数据集 URL 下载到系统缓存。
   需要的资产不存在时，先添加（见 §3 资产命令），再设计实验。

控制端可通过 Handfree SSH MCP 的 `plugin-run` 调用：`plugin="rexp"`、
`connectionName=当前SSH别名`、`args=["platform","info","--json"]`，读取相同平台事实。

项目内的测试若需要校验平台事实：把 `platform_facts.json` 放进项目内（如
`<version>/facts/`），或测试内调用 `rexp platform info --json`。

### 实验环境约定：遵循初始化绑定的管理器

切换 baseline 前先读 `rexp node env list --json` 的中文介绍 `description` 和
`key_packages` 主要包版本摘要。`rexp node env show <name> --json` 提供完整 `packages`；
依赖刚变更、信息未知或过期时加 `--refresh` 等待实时探测。
版本以实际探测为准，不照抄旧介绍；继承环境中同名包按解释器搜索顺序取优先版本。
根据用途和版本筛选后，用项目 `requirements.txt` 执行
`rexp project deps check <project> <version> --environment <候选名>`，再核对 Python/CUDA
和项目特有要求、执行必要的最小 smoke。无 requirements 时先明确并核对实际依赖；
不能仅凭介绍相似或同一 PyTorch 版本判断兼容。没有介绍或探测失败应先补充/排查，不能直接据此新建。
能复用就复用；Conda 节点也检查 `conda env list --json`，镜像预装的 TorchNPU/CANN 等兼容环境可直接登记。
确需隔离时先读 `rexp doctor --json` 的 `environment_manager`，使用统一接口：
`rexp node env create <名称> --python <所需版本或解释器路径> --description "中文用途、适用场景和限制"`。
环境集中在 `<根目录>/env/<名称>`；uv/Conda 可指定 Python 版本，venv 需已有解释器。
不要在 cache/envs、tmp、项目源码内手动创建环境，不向平台运行环境安装科研依赖。
新主机未绑定管理器时请先完成 init：优先已安装的 uv，其次 Conda；都没有应询问用户是否安装，
未经授权不安装，拒绝则用 venv。非交互 init 显式传 `--env-manager` 或 `--install-manager`。
已有环境用 `rexp node env add <注册名> --python <解释器> --description "..."` 登记，
Conda 命名环境也可用 `--conda-env`。介绍必须基于已确认事实，不编造兼容性；版本由平台自动采集。
复用已有环境并确认新用途后，用 `rexp node env update <平台环境名> --description "..."`
补充说明，不重复登记或创建环境。
再用 `rexp node env list` 核对解释器和 GPU 能力；实验 YAML 的 `environment:` 填平台环境名。
`rexp node env add` 只登记已有环境，不负责创建。项目依赖按 §5 的检查和安装流程处理，
不要装进平台 base 环境，也不要修改仍有实验运行的环境。用户明确另定管理方式或存放位置时遵从用户。

## 1. 工作流

1. 理解 Research Question，明确 Hypothesis。
2. 定义 Variables、Baseline、Metrics、Expected Result。
3. 先 `rexp project list` 和 `rexp runs --search "关键词" --json` 检索已有项目与相关实验；
   相近模型、数据和评测流程优先复用项目。一个新想法、阈值、层位或 smoke 配置不等于一个新项目。
   只有代码/依赖/资产组织明显不同才创建项目，且不要为浏览整理而搬迁已有目录。
   用可选 `experiment.research_topic`（稳定的中文研究方向，可跨项目）、`study`（本次研究问题）、
   `stage: smoke|small|full|analysis|search` 标记用途。参数变化通过 configs 和 run 区分，
   问题通过 study 区分，不把每个想法都变成 project。老记录缺分类时不猜测、不批量重写。
   在 `PLATFORM_ROOT/research/<project>/<version>/` 下创建或修改项目。
4. 编写 experiment / evaluation / analysis / configs / tests。
   每份 smoke / small / full 配置都要单独写 `experiment.description` 和
   `experiment.total_samples`。描述默认用简体中文，以一两句话说明测试目的、关键信号/层位及
   规模差异；总数按实际将处理的样本数填写，不能从实验名称猜测。
5. 先跑能覆盖关键机制的 Smoke Test（按触发条件选择样本、层位和步数），通过后再 Small，
   最后 Full。禁止一上来就跑数小时实验。
6. 每次运行通过平台 CLI 提交，禁止手动散落脚本。

## 2. 目录规范（强制）

```
research/<project>/<version>/
├── experiment/   experiment.py + README.md
├── evaluation/   kv_error.py / accuracy.py   ← 文件名必须与 config 的 evaluation: 列表同名
├── analysis/     analyze.py / plots.py       ← 文件名必须与 config 的 analysis: 列表同名
├── configs/      smoke.yaml / small.yaml / full.yaml
├── requirements.txt   可选：本项目实验环境所需的版本约束（普通 PEP 508 包规格）
├── data/         项目专属数据集（如 diagnostic_prompts.jsonl），可选
├── tests/        test_experiment.py
└── README.md     必须记录 Research Question / Hypothesis / Method / Baseline /
                  Variables / Metrics / Expected Result / Current Result /
                  Current Conclusion / Known Problems / Future Work
```

禁止创建 `test_final.py`、`test2.py`、`result_new.pt`、`final_final.csv` 这类文件。

### Run 存储与清理约定（强制）

`rexp run clean <run_id> --yes` 会固定清空该 run 的 `checkpoints/` 和 `artifacts/` 的全部内容，
包括嵌套目录和隐藏文件；目录本身保留。设计时必须遵守这一边界，不要求用户在清理时逐项挑选路径。

| 内容 | 唯一对应的标准位置 |
|---|---|
| 实验、评测和分析脚本，项目说明与源配置 | `research/<project>/<version>/experiment/`、`evaluation/`、`analysis/`、`configs/` 与 README |
| 运行配置快照、来源及环境记录 | `runs/.../<run_id>/metadata/`，由平台维护 |
| 执行日志与报错 | `runs/.../<run_id>/logs/`，通过平台 logger 记录 |
| 中断恢复所需状态 | `runs/.../<run_id>/checkpoints/`，通过 `ctx.checkpoint(...)` 保存 |
| 原始采集数据、逐样本/逐步张量、KV/隐藏状态、临时中间产物 | `runs/.../<run_id>/artifacts/`；可以按用途设子目录，如 `steps/` |
| 需保留的评测指标 | `runs/.../<run_id>/evaluation/` |
| 需保留的分析汇总、结论、报告和图表 | `runs/.../<run_id>/analysis/`（图表可放 `analysis/plots/`） |

禁止把原始采集数据、大体积中间产物散放到 run 根目录、`metadata/`、`logs/`、
`evaluation/`、`analysis/`、项目源码、cache、用户主目录或自建平台外目录来绕开清理。
不要复制整份原始张量或 checkpoint 到保留目录；报告所需的少量汇总数据可以保留。
模型/共享数据集仍使用平台登记的资产目录，不因本约定复制进每个 run。

`artifacts/` 下即使叫 `final.json`、`summary.json`，清理时也会删除。需要长期保留的指标与
结论，必须在清理前由评测/分析脚本写入 `evaluation/`、`analysis/`；README 中说明数据量及
哪些分析依赖原始采集数据。先完成所需评测和分析，再按用户要求清理，不能由 Agent 自动清理。
清理后已有报告保留，但无法使用旧断点续跑，依赖已删原始数据的评测/分析也不能重算。
平台只允许清理已结束且 runner 已退出的 COMPLETED/FAILED/CANCELLED run；
PAUSED/RECOVERABLE 等可续跑任务若确需放弃，应先明确取消，不隐式取消或破坏恢复状态。

## 3. 平台命令

以下每行是独立命令示例，尖括号中的值由实际项目替换：

```text
rexp project create <project> --version v1
rexp submit <project> v1 --config <PLATFORM_ROOT>/research/<project>/v1/configs/smoke.yaml
rexp start
rexp status
rexp queue
rexp runs
rexp run show <run_id>
rexp run logs <run_id>
rexp run resume <run_id>
rexp run cancel <run_id>
rexp run retry <run_id>
rexp run eval <run_id>
rexp run analyze <run_id>
rexp run clean <run_id>              # 预览 checkpoints + artifacts 占用，不删除
rexp run clean <run_id> --yes        # 用户要求清理时，一次清空上述两目录的内容
rexp node env add <name> --conda-env <env> --description "中文用途和限制"
rexp project deps check <project> v1 --environment <name>
rexp doctor

rexp model list
rexp model show <name>
rexp model add <name> --path <服务器本地目录>
rexp model add <name> --source modelscope --repo-id <repo>
rexp model retry <name>
rexp model update <name> --description <文字>
rexp model remove <name> --yes
rexp dataset list
rexp dataset show <name>
```

模型和数据集的 `add/update/retry/remove` 形式相同；网络源也可选
`--source huggingface`，相应 SDK 必须安装在平台运行环境。控制端可经 Handfree SSH
执行这些服务端命令。运行管理统一使用 `rexp run show/logs/resume/cancel/retry/eval/analyze`。

## 3.5 模型/数据集资产用法

模型和数据集是共享资产，不因新增实验重新下载。先查 repo_id/版本/path，复用已登记且 ready 的资产。
资产 description 用中文概括模型名称、版本、规模、训练/指令类型及通用限制，数据集写组成与版本；
不要将“32 题”“run_493 的冻结参数”等实验专属说明当作资产介绍。
具体测什么、样本数、对比方案写入本次 experiment.description 和配置。
旧资产说明不合适时仅用 model/dataset update --description 改元信息，不重下权重、不改路径。


服务端原生 MCP 等价工具：`models` / `get_model` / `add_model` / `update_model` /
`remove_model` / `retry_model` 与 `datasets` / `get_dataset` / `add_dataset` /
`update_dataset` / `remove_dataset` / `retry_dataset`。

- 查：先 `rexp model list` / `rexp dataset list`（或服务端 MCP 对应工具）看资产及 `status`；
  也可从 `platform_facts` 的 `models[]`/`datasets[]` 直接拿 `path`。
- 缺：用 `add_model(name, source, repo_id)`（或 `rexp model add <name> --repo-id <repo>`）
  下载到平台目录。命令会等待下载完成；确认返回 `status=ready` 后使用。
  缺 SDK 时平台会在登记前提示应安装到哪个平台 Python；网络失败的登记用原名
  `rexp model retry <name>`，旧错误留在 `attempts[]`。
- 用：experiment 代码把 `path` 当本地目录用（transformers `from_pretrained(path,
  local_files_only=True)`；数据集读 `path` 下文件），不要触发网络下载。

## 4. Experiment API

`experiment/experiment.py` 必须提供 `Experiment` 类：

```python
class Experiment:
    def __init__(self, config, ctx): ...      # config: ExperimentConfig
    def setup(self, ctx): ...                  # 加载模型/数据、预检查
    def run(self, ctx): ...                    # 主循环
    def resume(self, ctx, checkpoint): ...     # checkpoint 为 dict，含 progress 与
    #                                              # payload；从 progress 续跑，禁止重头跑
    def finalize(self, ctx): ...               # 收尾、写最终 artifact
    def cleanup(self, ctx): ...                # 释放资源
```

ctx 提供：

- `ctx.logger`：日志（同时写入 run logs/experiment.log）
- `ctx.heartbeat()`：手动更新心跳；runner 已有后台心跳线程，无需为每条样本重复调用
- `ctx.report_progress(progress)`：仅更新已处理样本数和心跳，不创建 checkpoint；可按样本、批次或合适的时间间隔上报
- `ctx.checkpoint(progress, payload)`：保存恢复所需的完整状态并更新进度；平台要求暂停时会抛出
  `PauseRequested`（此时 checkpoint 已保存）
- `ctx.artifact(name, data)`：保存运行产物到 `runs/<project>/<version>/<run_id>/artifacts/`
- `ctx.latest_checkpoint()`：读取最新有效 checkpoint
- `ctx.should_pause()`：主动查询是否被要求暂停

### 多文件实验、路径与检查边界

普通实验由 runner 按绝对路径加载 `experiment/experiment.py`，并将其所在的
`experiment/` 目录放到当前 runner 进程的 `sys.path` 首位，直到进程退出。
因此可直接写 `from controller import Experiment`、`from experiment_helpers import ...`，
`setup/run/resume` 中的延迟导入也适用。辅助模块名不要与 Python 标准库或第三方包重名。
入口不是 Python 包；不要使用 `from .controller import ...` 这样的相对包导入。
原生 Tune 的 `trainable` 仍遵守该章节的独立接口，不使用普通 Experiment 入口。

runner 的工作目录是平台的代码导入目录：源码模式为代码根，安装模式通常为
`PLATFORM_ROOT/cache/runner_import/<版本>/`，**不是实验目录，也不是 run 目录**。
不要依赖 `Path.cwd()` 定位项目文件，也不要用全局 `os.chdir()` 修正导入。
用 `Path(__file__).resolve().parent` 找同目录脚本，用 `.parent.parent` 找项目版本目录；
输出始终放 `ctx.run_dir` 的对应目录。启动子进程用 `sys.executable` 保持所选实验解释器，
脚本路径传绝对路径，并显式设置 `cwd=ctx.run_dir` 或其他 run 内工作目录。
父进程的 `sys.path` 不会自动传播给独立子进程。

`rexp project deps check` 检查 requirements 与已登记环境的安装版本，不执行实验入口，
不能保证同目录导入、配置、数据或算法正确。提交不会自动导入实验、加载模型或运行短测。
导入检查应使用所选实验解释器和真实 `_load_experiment(Paths(root), run)` 加载方式；
只加载模块、核对 Experiment 类，不创建实例、不调用 setup/run，且不进入 GPU 队列。
这是显式检查步骤，**没有新增自动入口检查命令**。模块顶层只定义类/函数，
把模型/数据加载放到 setup 或执行函数中；任意 Python 导入仍可能执行模块顶层代码。
`setup()` 应尽早核对配置、必需信号、校准文件和模型/数据路径；平台不理解具体研究逻辑。

子进程不要只报“退出，详见日志”。默认模板 `experiment_helpers.py` 的
`run_logged_subprocess` 示例保留完整 stdout/stderr，并在失败时把末尾异常摘要、退出码和
日志绝对路径一同抛出，让 runner 的 error_message 能帮助定位。若子进程会在异常后继续
输出清理信息，应由实验代码显式提取真正的异常摘要，不能把日志末行当作必然根因。

### Checkpoint 由实验设计决定频率

进度显示与可恢复状态分开管理。Agent 根据单样本/批次耗时、状态大小、写盘开销、
总运行时长和可接受的故障重算量选择保存间隔，并在配置或说明中简述依据。
可按若干样本、批次、经过时间或阶段边界保存；不默认每个样本保存，也不机械套用固定间隔。
短小且重跑便宜的 smoke 可以减少或不设周期性断点；长任务应控制故障重算损失。
计时实验把 checkpoint/结果落盘等 I/O 放在被测计算区间之外，避免影响耗时对比。

在安全边界检查 `ctx.should_pause()`；收到暂停请求时，尽快保存足够恢复的状态并调用
`ctx.checkpoint(...)` 响应暂停。不要吞掉 `PauseRequested`。保存周期较长时也应响应暂停，
不能只在很久以后的周期点才检查。确实不支持断点的脚本应明确说明停止后需要重跑。
`checkpoint.interval_samples` / `interval_batches` / `interval_seconds` 是设计约定，
实际触发与状态保存由实验脚本实现；示例模板遵守 `enabled` 和 `interval_samples`。

`resume(ctx, checkpoint)` 必须从保存的状态恢复；仅有进度数字并不代表已保存模型、优化器、
结果或随机状态。推理评测至少保存已完成位置和已落盘结果索引；训练按算法需要保存完整状态。
`rexp start` 会自动将启动时有有效断点的 PAUSED/RECOVERABLE 任务重新入队；
按当前可用资源重新分配显卡。环境仍用该 run 登记的环境，不假设恢复后 GPU 编号相同。

## 5. Config 要点

- `description:` 是必填的实验说明，直接写在 `experiment:` 下，说明“测什么、
  用什么信号或设置”；每次运行的说明会随配置快照保存，`rexp run show` 和 Web 详情可查看。
  **默认使用简体中文**，只有用户明确要求其他语言时才切换。模型名、KV、指标名等
  必要的技术名词可以保留英文，但不要直接复制英文实验名或参数串作为说明。
  开头先写测试目的或本次与其他实验的关键差异，便于列表截断和完成通知中快速辨认；
  内容必须与实际配置一致，不能提前写成已证实的结论。
  例如：`description: "比较第 8/16 层信号，验证缓存休眠后的按需唤醒效果。"`。
- `total_samples:` 是必填的预计样本总数，直接写在 `experiment:` 下，须为正整数。
  提交前从数据集或实验设计核对；代码里的循环样本数要与其一致。实验脚本用
  `ctx.report_progress(已完成样本数)` 按合适粒度上报，平台便可显示“已完成/总数”和剩余数；
  不要为了刷新进度而保存 checkpoint。旧实验缺这两项时
  仍可查看，缺失值显示 `—`；新提交缺失则会被拒绝。不要用扩散步数或训练 step 冒充样本数。
- `environment:` 选择节点上的实验环境（见 §0 事实），省略则用 `default`。
- 项目依赖放在 `requirements.txt`；用 `rexp project deps check <project> <version>
  --environment <name>` 检查。安装需明确选择已注册环境，并使用检查结果的 SHA-256
  调用 `rexp project deps install ... --sha256 <值> --yes`；安装时调度器须停止，
  平台 Python 不作为项目依赖目标。
- `target.node:` 指定运行节点；默认 `auto`，且平台默认不迁移。
- `resources:` 必须如实声明 gpu_count / min_vram_gb / cpu_cores / ram_gb；
  一张 GPU 默认只运行一个实验，`min_vram_gb` 是每卡容量下限；不要把多卡显存相加。
  在混插多型号显卡的节点上，可设置可选 `resources.gpu_model`（如 `"RTX 4090"`、`"A100"`）按型号与卡数自动分配，无需写死物理 `gpu_ids`。
  `estimated_minutes` 影响 23:00 调度窗口判断。
- `save.kv.mode:` 约定取值 none / summary / selected / full，配合 `layers` 与 `steps`
  控制数据量，禁止默认保存全部 tensor（平台不强制校验，由实验代码遵守）。
- `evaluation:` / `analysis:` 列出 run 完成后要执行的脚本名；`evaluation/<名字>.py`、
  `analysis/<名字>.py` 必须存在且与列表同名。
- `run eval` 写 `evaluation/metrics.json` 时按评测器名嵌套（`{"<评测器>": {...}}`）；
  analysis 脚本读取时要先解包（兼容嵌套与平铺两种结构）。评测与分析使用
  run 记录的实验解释器，不要假定平台 Python 中也有 NumPy、PyTorch 等依赖。
- LLaDA 等不支持 SDPA 的模型：`generation.attn_implementation` 用 `eager`
  （平台 llada 适配器默认 eager）。

## 6. 资源安全

写实验前先估算：

- GPU 显存（OOM 预防）：模型 + batch + seq len + KV/attention buffer。
- 磁盘：artifact 大小 = steps × layers × tokens × bytes；按 save.kv 裁剪。
- runtime：与 `estimated_minutes` 一致，避免 23:00 断电前跑不完。
- 先 smoke，确认 model/dataset/checkpoint/evaluation 全部正常再放大规模。
  短测必须启用正式实验使用的关键机制；多步判稳、唤醒等需要多步才能触发时，应相应延长短测。
  通用的“1 层、2 步”不能代替覆盖本次改动实际分支的检查。

## 7. 纪律

- 所有运行产物进 `runs/<project>/<version>/<run_id>/`，禁止污染 research/ 与仓库根目录。
- 失败 retry 由平台创建新 run（`rexp run retry`），禁止覆盖旧结果。
- 实验、评测、分析严格分离：experiment 只产生 raw artifacts，evaluation 只算 metrics，
  analysis 只读数据出 summary/plots。
- 平台没有的功能，优先做成 Plugin / 项目内扩展；确需改 Core 时必须 git commit +
  测试 + 记录原因。
- 当前平台 offline-first：模型/数据集先登记到 `models_store/` / `datasets_store/`
  （分别使用 `rexp model add` 或 `rexp dataset add`），实验引用资产 `path`，
  不依赖网络、不写死下载到系统缓存。


## 昇腾 PyTorch 实验

先读节点 `accelerator_backend` 与实验环境的 `torch_npu` / `npu_available` /
`npu_device_count`。昇腾环境不要求 CUDA；不要因为 `cuda_available=false` 改装 CUDA torch。
用兼容 CANN 的 PyTorch + torch_npu 环境，配置示例：

```yaml
experiment:
  name: ascend_test
  description: 验证昇腾单卡上的实验计算与结果。
  total_samples: 1
  environment: ascend
  resources:
    accelerator_backend: npu
    gpu_count: 1
    min_vram_gb: 1
```

原 gpu_* 字段兼容保留；在 NPU 节点表示 NPU 资源。自动后端只用于资源调度，不转换计算代码。
实验内先 `import torch_npu`，使用分配后重新编号的 `npu:0` 等设备；禁止写死主机物理卡号，
禁止覆盖 `ASCEND_RT_VISIBLE_DEVICES`。单卡 smoke 可验证 `torch.npu.device_count()==1`。
CUDA 专用 API/内核、第三方加速库需要单独迁移和核对，不能仅把 cuda 字符串替换成 npu 就声称兼容。
`ascend_smoke` 模板提供不下载模型的矩阵乘法与反向传播数值检查；所有结果仍写 run 的 artifacts。

## Ray Tune 参数搜索（可选）

只有用户需要自动调参时使用 `experiment.tune`；普通实验仍用 `Experiment` API。
搜索空间、指标、预算由 Agent 在设计时确定；Ray 不负责生成研究想法。

1. 先读平台事实与环境介绍，确认 GPU 型号、每卡显存、CPU/RAM 与可复用实验环境。
   在**选定的实验环境**安装 `rexprun[tune]`，不要求平台运行环境安装 Ray。
   缺少依赖的搜索会明确失败，不会自动下载或改变环境。
2. 用 `rexp project create <project> --template ray_tune` 获取 CPU 示例；入口是
   `experiment/trainable.py` 的顶层函数 `trainable(config)`，不再要求该搜索实现 `Experiment` 类。
   函数可以调用 `ray.tune.report({metric: value})` 多次，或最后返回一个指标 dict。
3. `experiment.description` 用简洁中文描述搜索什么，`experiment.total_samples` 填**每个 trial**
   的样本计划。父 run 的列表进度则为已结束 trial 数 / 计划 trial 上限（`progress_unit=trials`），
   不要把它解释为已完成数据集样本数；每个 trial 的样本进度可自行用指标上报。
4. `resources` 是整个搜索的资源池，`tune.gpus_per_trial`、`cpus_per_trial` 是每个 trial 的请求。
   双卡不能互联时，父任务 GPU=2、每 trial GPU=1、并发=2；单个 trial 不跨卡。
   节点的 `max_gpus_per_run` 对搜索约束每个 trial，对普通实验约束整个 run。
   CPU 和 RAM 填并发总上限；每个 trial 用 `cpus_per_trial` 与 `ram_gb_per_trial`（默认 1GB）申请，均非 OS 硬限额。
   trial 只使用平台在用户函数执行前设置的 `CUDA_VISIBLE_DEVICES`，禁止覆盖掩码或写死物理 GPU 编号。
   使用 torch 的可见 cuda 设备；不要用 `ray.get_gpu_ids()` 判断物理分配，Ray GPU 逻辑额度为 0。
   支持 CPU / CUDA / 昇腾 NPU 搜索；NPU 参考 ray_tune_npu 模板，使用进程可见的 npu:0。
5. 搜索空间支持 `choice/grid(values)`、`uniform/loguniform/randint(low,high)`。
   randint 上界不包含；数值范围须有限。`num_samples` 默认 20；含 grid 时 trial 总预算
   = num_samples × 网格组合数，有限搜索最多 10000。仅当用户明确要后台持续搜索时用 `num_samples: -1`；
   此时不设定 trial 总上限，可选 `time_budget_seconds` 仍能结束搜索。并发受资源池容量限制。
6. `search_algorithm: random|optuna`（Optuna TPE），`scheduler: fifo|asha`。
   Optuna 不与 grid 混用；多目标用 `metrics: {accuracy: max, seconds: min}` 配 FIFO。
   ASHA 仅支持单目标，以 `training_iteration`（report 次数）计预算，配合
   `asha_max_t/grace_period/reduction_factor`。只有中途指标可比较时才用提前停止；
   必须完整跑完才能评价的实验使用 FIFO。BOHB/PBT 尚未实现，禁止声称已支持。
7. 收集产物仅写 `config['_rexp']['artifact_dir']`（run/artifacts/tune/<trial_id>）。
   `config['_rexp']['experiment']` 是完整实验配置。不要把大型文件放 metadata。
   多进程子任务要继承平台设置的显卡掩码；不要自行启动额外 Ray 集群或连接其他任务的集群。
8. 搜索状态由平台保存；计算恢复由实验通过 `tune.get_checkpoint()` 与
   `tune.report(..., checkpoint=tune.Checkpoint.from_directory(...))` 实现。
   checkpoint 应覆盖必要模型/优化器/RNG/样本位置；频率按成本决定，不逐样本机械保存。
   已结束 trial 在恢复时跳过；未结束且没有计算 checkpoint 的 trial 会重头运行。
9. `rexp tune list/show` 与 Web 读取小型 metadata/tune.json，无须导入 Ray 或扫描完整日志。
   `rexp run clean` 仍清空 checkpoints 与 artifacts，搜索摘要保留，清理后不能恢复。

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

### Ray Tune 尝试说明与图表

搜索配置可写 `tune.parameter_labels` 映射真实参数名到简短中文名，
`tune.trial_description` 用 `{参数名}` 插入本次实际采样值。只支持完整参数名占位，
不支持属性访问、下标、格式指令或表达式；不要写结果性结论或推测值。
例如 `parameter_labels: {layer: "层位", threshold: "唤醒阈值"}`，
`trial_description: "第 {layer} 层，唤醒阈值 {threshold}"`。
不需要为每个 trial 调用模型生成文字。未配置时平台按真实参数自动生成说明。
展示值可能缩短小数，原始参数 JSON 保留完整精度；原始 trial_id 与 Ray 恢复状态不改。
新查询还提供创建顺序的 number/display_name，指标排序不改变该编号。

Web 搜索进展、分布、参数效果、平行坐标和目标权衡图仅读取现有快照，在本机计算。
参数效果只是关联，不能当作因果或参数重要性；只用成功且有有限指标的尝试做最终效果图。
Ray 耗时可能包含等待，不能当作纯 GPU 用时；上报轮次也不一定等于样本数或 epoch。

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


### Ray Tune 的昇腾设备约定（0.1.68）

`resources.accelerator_backend: npu` 指定昇腾，`resources.gpu_count` 是搜索池逻辑设备数，
`tune.gpus_per_trial` 是每个尝试的逻辑 NPU 数；名称保留兼容。A3 的 1 张物理卡可能提供两个逻辑设备。
`rexp project create npu_search --template ray_tune_npu` 提供真实 NPU 运算与梯度校验示例，实验环境需有兼容的 TorchNPU/CANN 和 `rexprun[tune]`。
控制器不预占卡；trial 在用户模块导入前领取租约，按 `ASCEND_RT_VISIBLE_DEVICES` 隔离，使用本进程可见的 `npu:0`，不写物理卡号。
不得覆盖容器 `ASCEND_VISIBLE_DEVICES`。控制器保留宿主允许的范围，禁用 Ray 对 NPU mask 的自动覆盖；私有 Ray runtime 的 GPU/NPU 资源均为 0，实际卡归平台队列管理，不使用 `ray.get_gpu_ids()` 判断分配。
`config['_rexp']` 提供 `accelerator_backend` 与 `allocated_device_ids`；轻量 runtime 快照的 `visible_devices` 随后端记录对应 mask。
CPU/CUDA/NPU 共用优先级、动态让位、资源释放与暂停恢复；不抢占正在执行的尝试。模型续算必须保存原生 Ray checkpoint，频率按计算代价决定。
`tune list --json` 的 `accelerator_backends` 列出当前插件支持的后端，网页用它判断 NPU 搜索能力；旧节点不因网页升级而被误认为已支持。


### 共享服务器的设备范围

先询问用户允许使用哪些卡，通过 `rexp node devices --allow <当前卡号或UUID>` 配置，可重复传多张卡。禁止把暂时空闲理解为归自己使用。平台按驱动 UUID 持久绑定范围，普通 run 与 Ray Tune 尝试都不能突破该范围。自动分配时不设置 `resources.gpu_ids`；该实验级参数使用当前卡号，不是持久的物理身份。掉卡后不补用其他卡。实验脚本不可覆盖平台设置的 CUDA/NPU 可见设备掩码，不可绕过平台使用全部设备。当前 NPU 探针没有经验证的稳定 UUID，不能承诺 NPU 按逻辑编号持久绑定。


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
