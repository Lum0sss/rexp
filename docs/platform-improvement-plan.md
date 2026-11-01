# REXP 改进清单与接口核查

更新日期：2026-10-16。核查基线：`rexp-server 0.1.55`，分支 `integration/handfree-ssh-mcp`。

## 1. 状态与约束

**用户已于 2026-10-16 授权实施。下文保留原核查依据，实际完成情况见本节。**

本轮实现 P1：版本对应的 skill CLI/原生 MCP、环境修改保护、提交与取消/停止反馈、
队列和断点详情、英文 CLI、移除无效 domain。P2 实现状态/队列/详情/日志 JSON、
创建/取消/重试/评测/分析共享服务，以及状态/日志/环境维护/节点策略/列表 limit 的原生 MCP。
保留旧 runs JSON 与原生 skills()；未引入 P3 的 daemon、批量操作或清理功能。
调度器启停继续用 CLI 持久会话。SSH MCP 新插件开发与现有 Web 稳定运行目录隔离。
未发布包、未更新远端平台或重启服务器调度器。

### 已确认的产品约定

1. platform 保持独立、通用，同时保留 CLI 和原生 MCP。SSH MCP 当前经 SSH 执行 CLI，
   文件走 SFTP；其他使用者可接入原生 MCP。不预设今后必须改为远端 MCP 转发。
2. 对外补一个 CLI 的 skill 获取入口，与原生 MCP 共用读取逻辑、同一份 skill，
   获取实际安装版本的说明。具体命令形式待定。
3. CLI 命令帮助、参数解释和程序生成的提示统一英文。用户填写的中文实验描述、
   环境介绍不自动翻译；中文 skill 与默认中文实验描述沿用现有约定。
4. 保留 `platformRoot`、程序路径以及各节点独立的数据根目录；平台不绑定具体 SSH 别名。
5. 保留现有 `configs/` 随平台根目录迁移的方式，不在本轮重新安排存储位置。

## 2. 改造前接口覆盖（核查基线）

核查时有 43 个具体 CLI 命令、34 个原生 MCP 工具；两者粒度不同，数量不能直接比较。
旧 Handfree 集成的命令映射保留在其原本的本地 `main`/暂存记录中，尚未迁入新插件分支。

| 能力 | CLI 现状 | 原生 MCP 现状 | 后续处理 |
| --- | --- | --- | --- |
| skill | 没有读取入口 | `skills()` 一次返回各 skill 全文 | 补 CLI 入口，共用内容；目录与按需读取待设计 |
| 综合事实 | `platform info --json` | `platform_info`、`platform_config` | 保留，明确与状态接口的区别 |
| 诊断与硬件 | `doctor`、`node info`，主要为人类文本 | `doctor`、`node_info` | 明确用途，按需要补 CLI 结构化输出 |
| 调度器状态 | `status`，文本汇总 | 没有对应状态汇总工具 | 补共享的状态查询，包含进程存活情况 |
| 调度器启停 | `start` 前台常驻；`stop` 请求暂停后等待 | 没有对应工具 | 生命周期方案待定，不能把前台循环直接包成普通阻塞调用 |
| 环境查询 | `node env list/show --json`，show 支持 refresh | `envs` 仅列表 | 评估补详情与显式刷新 |
| 环境维护 | `node env add/update/remove/install-deps` | 没有对应工具 | 先统一环境修改检查，再评估 MCP 覆盖 |
| 节点策略 | `node schedule-set`、`node gpu-limit` | 事实接口可读，缺设置工具 | 设置覆盖待讨论 |
| 项目 | `project create/list`，list 为表格 | `create_project`、`projects` | 共用业务逻辑，移除无效参数 |
| 项目依赖 | `project deps check/install`，直接返回 JSON | 对应检查、安装工具 | 保留已有检查，统一错误与结果语义 |
| 模型和数据集 | 各有 list/show/add/update/retry/remove；show 等已返回 JSON，list 为表格 | 有相应工具 | 明确 update 仅改元信息；不声称资产接口全无 JSON |
| 提交实验 | `submit`，文本反馈 | `submit` 返回记录 | 补充调度器状态和结构化操作结果 |
| 队列 | `queue`，旧式表格 | `queue` 返回记录 | 描述优先，统一等待信息及数据结构 |
| 实验列表 | `runs` 有 JSON、筛选、limit/all | `list_runs` 有 project/status 筛选，无 limit | 保留 CLI 现有语义，评估 MCP 条数限制及分页 |
| 实验详情 | `run show`，文本 | `get_run` 返回数据库记录 | 共用对外详情结构，补 checkpoint/恢复信息 |
| 日志 | `run logs`，读取末尾若干行 | 没有日志工具 | 评估补日志查询；follow/增量读取为可选需求 |
| 恢复、取消、重试 | `run resume/cancel/retry` | 有对应工具 | 明确生命周期反馈，共用服务层 |
| 评测、分析 | `run eval/analyze` | 有对应工具；另有结果读取 | 保留独立语义，统一结果与错误信息 |
| 项目上传 | SSH 集成通过 SFTP | `upload_project(local_dir)` 读取 MCP 进程所在主机的目录 | 明确路径属于哪台主机，不当作已支持控制端目录传输 |

现有 Web：实验列表优先解析 `rexp runs --json`，实验详情仍解析 `rexp run show` 的文本；
GPU 数据经 SSH 调用系统工具获取。原生 MCP 的存在不代表 Web 已在使用它。

## 3. 已确认的问题与优先改进

### P1-01：补上 CLI 的 skill 获取入口（用户已确认方向）

- 现状：原生 MCP `skills()` 调用 `services.list_skills()`；CLI 没有等价命令，
  旧 SSH 插件没有 `rexp.skills`，不能声称当前 SSH 调用链已经自动获取 skill。
- 目标：两种入口共用一个读取服务，支持读取包内实际版本的说明；不另维护 SSH 专用副本。
- 后续设计：目录返回名称与简介，按名称取全文；缓存关联实际包版本，可考虑内容摘要。
  是否允许未初始化平台时读取、具体命令名与返回格式，实施前确定。
- 依据：`rexp/server/mcp.py:30`、`rexp/server/services.py:417`；CLI 注册列表无 skill 命令。

### P1-02：统一依赖安装与环境维护检查

- 已确认：`project deps install` 检查 requirements 摘要、活动实验、调度器状态与平台 Python；
  `node env install-deps` 直接向登记的解释器安装预设包，没有同等检查。
- 目标：共用适用于环境修改的检查，避免调用不同入口得到不同约束；明确 runner 必需依赖、
  项目 requirements 和可选科研依赖的边界。
- 补充审查：环境重新绑定、移除登记对运行中与排队任务的影响；remove 只删除登记，不删除 Conda 环境。
- 不预定删除 `install-deps` 或 `--research`，先查明用途与替代流程。
- 依据：`rexp/cli/main.py:515`、`:625`、`:642`；`rexp/server/dependencies.py:115`。

### P1-03：明确提交、取消、停止的实际完成状态

- 已确认：submit 成功代表入队，不代表调度器已启动；当前 submit 未像 status/queue 那样提示调度器离线。
- 已确认：cancel 先写入 CANCELLED 并发出暂停请求，进程可能仍在退出或清理，不能把记录状态当作进程已退出。
- 目标：返回请求结果、调度器状态、是否仍待退出等有用信息；保留队列，不为提交任务擅自重启调度器。
- 停止需解释 checkpoint 依赖与超时后行为；不能承诺任意脚本都能无损暂停。
  代码中调度器等待优雅暂停后，finally 仍会 terminate 自己持有的 runner。
- 依据：`rexp/cli/main.py:383`、`:418`、`:1038`、`:1247`；
  `rexp/server/scheduler.py:_loop/_graceful_pause_all`；`rexp/server/runner.py:ExperimentContext`。

### P1-04：统一队列显示与恢复信息

- 已确认：runs 已采用描述/GPU/样本数/提交时间，queue 仍主要展示 project/version 和 experiment。
- 目标：队列描述优先，展示申请资源与等待原因；保留紧凑、有边框的终端布局。
- 详情增加最近有效 checkpoint 的保存时间、保存进度、恢复条件，以及与当前进度的差值；
  区分上报进度与保存进度，无断点明确显示缺失或不可恢复的原因。
- 依据：`rexp/cli/main.py:1080`、`:1105`、`:1167`；`rexp/core/storage.py:88`。

### P1-05：清理无效参数、统一英文 CLI 提示

- 已确认：`project create --domain` 被接收，但函数体没有使用，不影响生成内容。
  建议删除；不因为旧路线图写过 domain 搜索就补造一套新功能。
- 已确认：node 帮助、每日运行限制、runs 条数等帮助或程序提示存在中文，其余多为英文。
- 目标：统一人工可读的帮助和程序提示为英文，保留用户中文内容和现有稳定机器字段。
- 依据：`rexp/cli/main.py:50`、`:383`、`:684`、`:734`、`:1105`。

### P2-01：稳定 CLI/MCP 的对外数据与共享业务层

- 已确认：CLI 的 status/queue/run show 主要输出文本，Web 详情依赖文本解析；
  CLI runs JSON 和 MCP 原始数据库记录的字段处理也并非统一的对外模型。
- 目标：先定义共享的状态、列表、详情、操作结果，终端再排版，MCP 复用；
  说明字段类型、缺失值、时间、GPU 列表、错误与 schema 版本兼容规则。
- 兼容现有 runs JSON 与 Web 消费者，不直接改变默认返回数量，不盲目统一历史版本号类型。
- 已确认：创建项目、取消、重试、评测、分析仍有 CLI/MCP 分别实现的部分，应逐步收敛。
- 依据：`rexp/cli/main.py`、`rexp/server/services.py`、`rexp/server/mcp.py`；
  Web `server/bridge.mjs:parseRunsJson/parseRunDetails`。

### P2-02：补齐必要的原生 MCP 能力

- 按第 2 节矩阵评估状态、日志、环境详情与维护、节点策略、列表条数等能力。
- 启停需要先明确后台进程归属及连接断开后的行为；不要求所有 CLI 都机械映射为 MCP 工具。
- 明确 `upload_project.local_dir` 和 submit 的 `config_path` 是 MCP 服务所在主机的路径；
  跨主机传文件继续由通信层处理，避免让 Agent 把本机路径传成远端可读路径。
- 实验调度器和短期插件连接的生命周期分开；不因读取 skill 或断开 MCP 连接停止实验。

### P2-03：完善帮助与边界说明

- doctor 侧重诊断，platform info 是综合事实，node info 是硬件；有交集不直接删命令。
- model/dataset update 目前只更新描述和来源等元信息，不重新下载资产内容。
- schedule-set 设置每日截止时间，enabled 不代表调度器启停，latest_run_time 不是上次执行时间。
- 文档中区分 platform 已有能力、旧 Handfree 专属映射、未来通用插件方案，不把规划写成现状。

### P3-01：按实际使用规模评估

- 历史实验较多时考虑分页/增量查询及统计查询，减少 Web 周期性读取完整历史的开销。
- 日志按需考虑 follow 或基于游标的增量获取；目前仅末尾若干行。
- 调度器持久运行的管理方式、单实验暂停、批量操作、存储用量和清理能力：仅列讨论项，
  当前没有据此新增命令或依赖的决定。

## 4. 参数与命令的取舍

| 项目 | 核查结论 | 后续建议 |
| --- | --- | --- |
| `project create --domain` | 确认未使用 | 列为清理项 |
| `node env install-deps --research` | 确实会添加预设科研包，不是无效参数 | 评估包清单与项目 requirements 的重叠，先不删除 |
| `node env add --conda-env/--python` | 都有实际用途，可同时传入；已有解释器解析优先级 | 保留通用解释器支持，明确组合含义与优先级；当前推荐 Conda |
| `project deps install --sha256/--yes` | 分别校验检查时的文件与确认环境修改 | 保留，不当作无意义的繁琐参数 |
| `runs --limit/--all/--json` | 都已实现；limit/all 冲突有检查，JSON 默认完整历史 | 保留，帮助统一英文，兼容 Web |
| `run retry --config` | 可用新配置创建新 run | 保留；与原任务 checkpoint 恢复不同 |
| `run logs --lines` | 控制日志末尾行数，已有范围限制 | 保留，增量/follow 另行讨论 |
| `schedule-set` 的 enabled/timezone/cutoff/pause-before | 对应每日运行限制，有实际作用 | 改善说明与输入校验；不和 start/stop 合并 |
| `gpu-limit --max-per-run/--unlimited` | 设置/解除单任务卡数上限，已有冲突检查 | 保留，适合独立多卡任务 |
| `init --root/--node-id/--yes` | 对应位置、节点标识和非交互初始化 | 保留；不恢复已不存在的全局 `rexp --root` |
| 资产 add 的 source/repo-id/path，update 的元信息参数 | 有实际作用 | 明确路径所属主机与元信息修改语义，不能笼统删掉 |
| `resume` 与 `start` 自动恢复 | 前者用于已有调度器中的主动恢复，后者仅处理启动时存量 | 保留两者 |
| `eval/analyze`、`doctor/platform info/node info` | 各有用途，不是已确认的重复命令 | 先统一说明和共享逻辑 |
| 旧 client/server/repo/agent-kit、扁平 run/project 别名 | 当前 CLI 注册表不暴露这些旧入口 | 不列作尚待删除的现有命令，不重新加回重复入口 |

**目前确认“参数存在但完全没用”的是 `project create --domain`；其他条目不能据此一并删除。**

## 5. 已有改进，避免重复立项

- status 只保留概况与状态数量，不再列出后面的实验；GPU 汇总已按设备数整理。
- runs 已支持默认最近 30 条、limit/all、描述截断、GPU、样本进度、提交时间。
- 人类时间按平台时区显示为 `YYYY-MM-DD HH:MM:SS`；机器原始时间仍保留时区信息。
- 新提交要求 description 与 total_samples；缺失历史值显示占位信息。
- 平台 Python 与实验环境信息已分开；环境介绍、实际包版本与刷新已存在。
- `ctx.report_progress()` 已独立于 checkpoint；不要求逐样本保存 checkpoint。
- start 已支持启动时恢复具有有效断点的暂停/可恢复任务，不自动重跑失败、取消或完成任务。
- 机器配置已会迁移移除旧 server 字段；运行目录不再预建无用的 plugins/tmp。

这些是代码中已有的能力，不等于本轮重新验证了服务器上的部署状态。

## 6. 后续实施与验收

建议顺序：P1 环境修改检查和反馈 → skill CLI 入口、无效参数与英文提示 →
共享数据和服务层 → 按接入需求补 MCP → 规模相关功能。
该顺序为原建议；当前开发已授权，部署与发布未在本轮执行。

- 每次实施按 `AGENTS.md` 同步更新实际受影响的说明书、skill、架构/schema 文档和测试。
- skill 在 `skills/` 维护，通过 `tools/sync_skills.py` 同步安装包副本，不分别编辑两份。
- 验证 CLI 与 MCP 同一操作的校验及结果语义一致；核对 Web 消费的既有 JSON 兼容性。
- 实际实施时运行必要测试与仓库要求的回归；部署前确认运行中任务及进程生命周期。
- 命令改名、返回格式与默认行为调整需有兼容安排，不擅自新增第二套发布项目。



## 7. 本轮验证结果

- 完整回归：122 项，118 项通过，4 项按现有环境条件跳过。
- skill-creator 校验：两份 skill 均通过，源码与随包副本已同步。
- 本地实际 platform 经 SSH MCP 通用插件 Host 调用：版本、skill 目录/正文、状态、队列及固定根目录均通过；另以 MCP 内存传输验证工具协议。
- 本轮未将新版安装到远端；未操作真实实验调度器。现有 Web 使用独立旧 runtime，后台服务与服务器查询已恢复验证。
