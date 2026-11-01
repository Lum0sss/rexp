# SSH-MCP 插件首次使用测试（2026-11-01）

本次从 SSH-MCP 的 plugin-list 开始，不以源码、历史会话或旧机器配置作为安装说明。目标为新建的昇腾 Linux aarch64 实例，SSH 始终使用既有长连接。无源码修复，仅执行安装与验证，并记录人工处理步骤。

## 用户确认

- 数据根目录：`/workspace/rexp-platform`。
- 安装 uv，平台与实验环境分开。
- 新实例有 Python 3.11.15；未检测到 Conda、uv 或 rexp。

## 当前发现

1. `plugin-list` 能发现 `rexp` / `rexp-web`，返回 REXP 的安装来源、安装命令和 setup 文本。
2. `plugin-activate(mode=check, connectionName=ascend-a3)` 仅报 `Missing plugin setting: rexpPath`。未给出配置文件位置、所需设置完整列表、示例或可执行下一步。对空白节点存在引导缺口。
3. 实际返回的 setup 仍仅描述 Conda 默认环境及 `--default-conda-env`，用户选择 uv 后没有对应准备流程。本次由人工准备隔离的 uv 引导环境与平台环境，并填写私人 registry 的 platformRoot/platformPython/rexpPath，不能算插件自动完成。
4. 首次从官方 PyPI 安装 uv 的索引/下载很慢；16.5MB wheel 下载数分钟仅约 600KB。中断该次 pip 下载后改用已检测可访问的华为云镜像安装 uv，平台包仍按清单从正式 PyPI 获取。此项为网络/下载体验问题，和平台代码错误分开记录。

后续：安装平台 → 获取已安装版本 skill → 按实际 skill 初始化 → 核对平台/实验环境 → 最小实验与结果读取。测试按用户出门安排暂停，最终状态见下文。

5. 使用清单原样执行 `plugin-activate(mode=install, timeout=180000)`，最终返回 `COMMAND_TIMEOUT`，错误只显示超时，并标注 `retriable: false`。调用等待期间没有下载进度。此结果记录为“标准安装未通过”，不能由后续人工处理覆盖。
6. 人工处理方案：通过官方 PyPI JSON 获取当前发行 wheel，下载并校验该发布记录的 SHA256，再使用国内镜像安装依赖；为新装 uv 设置依赖镜像及根目录下 cache。此流程不依赖本地源码或历史安装包，但需要额外运维操作。


## 暂停时的实际结果

- 远端最后实际成功下载了官方 0.2.0 wheel，校验通过，使用镜像安装依赖完成；没有用上传的 wheel 安装平台。
- 额外测试上传时，本地 `/tmp` 文件被 SSH-MCP 的 `allowedLocalDirectories` 策略拒绝；提示列出了可用缓存目录。未修改或绕过该策略。这是首次上传需解释的配置条件，不是远端 SFTP 已失败的证据。
- `plugin-activate(mode=check)`、插件 skill 获取通过。安装版 skill 已包含 uv/venv；与 plugin-list 的旧 setup 指引存在不一致。
- 初始化通过：uv 绑定成功；平台 Python 为 `env/platform/bin/python`，默认实验环境为 `env/default/bin/python`；普通终端与插件的 doctor 指向相同根目录。
- 严重问题：平台事实/doctor 显示加速器为空、设备数 0，未返回驱动探测失败原因。普通非登录 SSH 下 `npu-smi` 报缺少 `libc_sec.so`；登录 shell 的同一工具能列出两个逻辑 NPU（同一物理板卡），故不能报告实例没有卡。按用户要求未修环境或平台代码。
- skill 的命令示例 `project create ... --domain dlm` 实测失败：`No such option: --domain`。使用 CLI help 提供的 project/version/template 参数后正常创建。
- 默认模板 README 的 `submit ... --config configs/smoke.yaml` 在普通 SSH/MCP 当前目录 `/root` 下失败，解析为 `/root/configs/smoke.yaml`。错误能提示项目内可用配置。改用 skill 说明的绝对配置路径后提交成功；未修改模板或 CLI。
- CPU 最小实验 `first_use_smoke/v1/run_001` 实际 COMPLETED，进度 50/50，验证了独立 default 环境、同目录辅助模块导入、调度执行和结果记录。
- 测试调度器已经正常 stop，最后平台 OFF，COMPLETED=1。没有继续跑 NPU/Ray Tune，也没有修改代码或发布补丁。
- 用户表示将关闭云服务器，要求暂停。此后不再调用远端命令、不重新连接；不要为了恢复旧的短期跳板凭据而自动重试。

## 后续处理重点（尚未修复）

1. 安装前的插件引导：完整列出必要设置、配置入口和 uv/venv 流程，保证实际使用的 manifest 随更新同步。
2. 安装体验：区分平台本体来源与依赖镜像，提供安装进度和有用的超时重试提示。
3. 计算设备探测：区分“无设备”与“驱动工具运行失败”，输出 stderr/修复线索，核查非登录 SSH 环境。
4. skill 与模板命令审计：移除无效 --domain，统一配置路径示例，解释环境激活与命令路径。

## 服务器重启后的续测

用户提供新跳板凭据后已恢复 SSH 长连接。重启后主机名变化，平台数据、node_id、运行记录、uv 和两个运行环境均保留。

### uv 引导目录说明

.platform/bootstrap 是安装 uv 之前用 Python venv 创建的隔离引导环境。uv 位于其 bin/uv，入口 ~/.local/bin/uv 指向该程序。它不是实验环境，uv 自身也不要求额外虚拟环境；这是本次安装方式带来的目录，应在安装说明中明确用途。当前入口仍使用它，未删除或迁移。

### 本轮通过

- 日志读取、run_001 分析和 clean 仅预览通过；未删除实验数据。
- 新的 CPU 暂停续跑测试 run_002 在第 21 条保存 checkpoint 并暂停，从 21 继续到 80/80，日志明确确认恢复位置，最终 COMPLETED。
- 显式 run eval run_002 成功，summarize 返回 samples=80、artifacts=16。
- 调度器正常停止，最终 OFF；SSH 连接保持。

### 待排查，不修复

- 同一 doctor 在普通 SSH/插件下报告无加速器，在 bash -lc 登录环境下识别出同一物理板卡的两个 Ascend910 逻辑设备。驱动库环境差异被静默显示成没有硬件的问题已复现，未改环境配置。
- auto_evaluate=true，但 run_002 在恢复完成后、结束测试停止调度器的时序下，evaluation_results 为 null；立即 analyze 得到 metrics={}，稍后查询仍为空。需排查自动评测与停止收尾的时序，尚不能认定续跑算法本身有故障。显式评测成功不覆盖这一观察。
- 日志时间如 13:01，runs 列表按 Asia/Shanghai 显示 21:01；日志不标时区，阅读容易混淆。

本轮没有修改或发布平台、SSH MCP、Web 源码，没有清理 bootstrap 环境。

## Ray Tune 调度续测

用户要求继续测试 Ray Tune 调度，保留“遇到问题只记录、不修代码”的边界。

### 范围与准备

- 复用 ascend-a3 的 SSH 长连接；未操作 wsh-ubuntu。
- default 原先没有 Ray；使用已经校验的官方 0.2.0 wheel，在 default 实验环境安装 rexprun[tune]，依赖沿用已配置镜像。安装约 9 秒，Ray 版本 2.59.0。平台解释器未安装 Ray。
- 通过安装版 CLI 的 ray_tune 模板创建 first_use_tune/v1，配置 8 个网格候选、最多两个并发、每个尝试申请 1 CPU；每次尝试约 16 秒。仅修改新建测试项目，未改平台源码。
- 普通任务复用 first_use_smoke/v1 模板，申请 31 CPU、运行约 8 秒，用资源声明制造竞争；不是实际进行 31 核负载压测。
- 这是 CPU 调度验证。普通非登录 SSH 的 NPU 探测问题仍未修复，不能据此宣称昇腾真卡 Tune 调度通过。

### 实际通过

- 搜索父记录 run_003：8 个尝试全部 TERMINATED，无 ERROR，父记录 COMPLETED；最优候选 x=2，score=0，符合二次函数目标。
- 观察到两个尝试并发。搜索在 runs 中保持一个父记录，详情返回各尝试参数、中文说明、样本进度、开始/结束时间及指标。
- 运行中调用 tune policy，关闭让位返回 priority=0，重新开启返回 priority=1，均为 effective=next_dispatch。本轮验证了切换接口和之后 priority=1 的队列行为，没有独立验证 priority=0 的完整 FIFO 竞争场景。
- 普通任务 run_004 提交后先等待 CPU，随后 COMPLETED，40/40，自动评测成功。其运行时间为 UTC 13:11:37—13:11:45；搜索尝试 x=2 在 13:11:39 开始，二者重叠，证明无需等整个搜索停止，普通任务与剩余单个尝试可并行。
- 普通任务运行期间，另一搜索尝试在队列中为 priority=1，等待原因明确为 CPU 已预留满；普通任务结束后搜索恢复两个尝试并发，最终全部完成。
- 收尾确认：调度器 OFF，普通任务队列与 trial 队列均为空；SSH 连接保留。未删除实验记录或数据。

### 新增观察，尚未修复

- Ray 日志提示 SearchGenerator 不接受 max_concurrent_trials，该参数在 Ray 层被忽略；本次平台资源池仍将实际并发限制为 2。需后续区分 Ray 警告与平台租约约束，不能仅凭此日志断言并发失控。
- 玩具模板在每个样本保存 checkpoint，触发 Ray 搜索状态快照过于频繁的性能警告。测试量很小未影响结果，真实实验应按成本调整保存间隔；本次未修改发布模板。
- CPU-only trial 的详情仍显示 accelerator_backend=cuda，allocated_gpu_ids 为空；这是展示语义待核查项，不代表实际使用了 CUDA。

远端证据：根目录下 .platform/first-use-tune-scheduling-report.json（调度过程），.platform/first-use-tune-final.json（最终状态），.platform/first-use-tune-scheduler.log（调度器日志），以及 run_003/logs/runner.err（Ray 警告）。未发布新版本、未推送 Git。

## 昇腾真卡 Ray Tune 调度验证

上一轮只做 CPU 调度，未覆盖用户接入昇腾的主要目标。用户指出后补做本轮真卡验证，仍不修改产品代码。

### 运行前提

- 复用 ascend-a3 的 SSH 长连接。通过 bash -lc 继承镜像登录环境后，npu-smi、TorchNPU 和平台硬件探测均成功；独立张量求和也在 npu:0 上得到正确结果。
- 调度器从该登录环境启动，runner 和 Ray worker 继承驱动库环境。这是明确的运行前提，不是普通非登录 SSH 识别问题已修复；插件默认非登录执行路径仍有之前的问题。
- 在固定根目录 env/npu-test 创建 uv 虚拟环境，使用镜像 Python 的 system-site-packages 继承 Torch 2.10.0+cpu / TorchNPU 2.10.0，隔离安装 rexprun[tune] / Ray 2.59.0。未替换镜像驱动、TorchNPU 或平台环境；环境已登记为 npu-test 并提供中文说明。
- 通过安装版 ray_tune_npu 和 ascend_smoke 模板创建两个测试项目，仅修改新建测试项目的短测脚本、配置及证据字段。
- 硬件是同一物理板卡的两个逻辑设备 0、1，不是两张物理卡。

### 结果

- 搜索 run_005：8 个参数候选，两个尝试并发，每个申请一个逻辑 NPU；全部成功结束，父记录 COMPLETED，ERROR=0，每个尝试进度 6/6。
- 每个尝试真实执行 NPU 标量损失与反向传播，并执行 128×128 全一矩阵相乘，断言结果元素为 128；没有 CPU 回落。最优 x=2，score=0，与预设目标一致。
- 各 result.json 记录 backend=npu、device=npu:0、device_count=1，分配设备与 ASCEND_RT_VISIBLE_DEVICES 一致。首批两个进程分别为 22978/mask=0、22979/mask=1，其执行区间重叠，验证独立设备分配。后续 8 个尝试均保存了对应分配与数值结果。
- 普通 NPU 任务 run_006 在两个尝试运行中提交。逻辑设备 0 上首个尝试于 UTC 13:17:32 结束，普通任务于 13:17:33 获分设备 0；设备 1 上的尝试直到 13:17:34 才结束，证明未等待所有设备释放。
- 普通任务运行到 13:17:46；期间下一个搜索尝试于 13:17:37 在设备 1 启动，证明单设备让位、另一设备继续推进。普通任务完成后，后续搜索尝试于 13:17:49 获得设备 0。
- 普通任务的 result.json 为 passed=true、device=npu:0，矩阵乘法、输入梯度、权重梯度均与 CPU 参考结果核对通过；runtime.json 只看到一个 NPU。
- npu-smi 现场输出也显示 Ray worker 占用 NPU，和试验产物中的 PID/设备分配相互印证；短测有等待间隔，不能将该采样的 AICore 瞬时占用率当作性能测试。
- 最终搜索和普通任务均 COMPLETED，调度器 OFF，普通队列和 trial 队列为空；保留 SSH 长连接与全部证据。

本轮覆盖真卡执行、分配、进程可见性、普通任务优先与搜索继续调度；未额外验证 NPU 搜索的主动暂停/断点恢复或大型模型性能。Ray 的 max_concurrent_trials 警告仍存在，本轮实际并发符合平台资源租约约束。TorchNPU 另有内部张量格式提示，但全部数值断言通过。

远端证据：.platform/first-use-npu-tune-report.json、.platform/first-use-npu-tune-final.json、.platform/first-use-npu-tune-scheduler.log；run_005 的 artifacts/tune/*/result.json；run_006 的 artifacts/runtime.json 和 result.json。未修改或发布产品代码。

### 利用率为零的复核

用户询问资源占用为零后，核对厂商原始数据与网页解析函数：

- 空闲时 npu-smi 的两个逻辑设备 AICore 均为 0%，没有运行中的 NPU 进程；HBM 分别约 3.05、2.81 GiB，并非所有资源都为零。网页 parseNpuSnapshot 对该原始输出返回相同利用率和内存值。
- 前述 Tune 短测每次只执行很小的矩阵/标量运算，刻意等待 2 秒来观察队列；采样为 0% 不能否定已经通过的真卡数值检查，也不能用于评价实际负载能力。
- 额外做 10 秒独立 NPU 连续负载诊断（不是平台调度用例）：限定逻辑设备 0，连续进行 2048×2048 FP16 矩阵乘法并同步。完成 95144 次，矩阵结果元素为 2048，进程正常退出。
- 期间两次 npu-smi 原始采样分别为设备 0 利用率 61% / 63%，设备 1 为 0%；HBM 约 3228 / 3230 MiB，进程表列出测试 Python PID 31420。网页实际解析函数对这两次输出同样返回 61% / 63%，没有将非零采样解析成零。
- 本轮验证了原始采样与网页解析函数，未直接观察浏览器当时画面；没有修改代码。远端原始证据保存在 .platform/npu-utilization-check.json。

## 持续负载停止与问题汇总

用户要求停止 run_007 并汇总问题。已取消该 run 并停止本轮调度器；npu-smi 确认没有运行中的 NPU 进程，普通队列和 trial 队列为空，SSH 长连接保留。数据未删除。

### 新复现：取消后的状态收尾不一致

- run_007 实际进程已退出，management.process_alive=false，父状态 CANCELLED，但 finished_at=null。
- tune show 仍返回 RUNNING=2、PENDING=2，两个旧 worker PID 已无实际计算进程。展示使用旧快照且未结合父终态修正，不能当作正在占用算力。
- 本地源码核查：cancel_run 只更新父状态与 pause.request，没有写取消结束时间；runner 的取消分支可能直接返回；search_details 对父终态没有对应的子尝试状态收敛。完整修复需兼顾“请求取消”和“进程实际退出”的区别，不能在进程仍活着时就宣称资源已释放。
- 证据：.platform/npu-sustained-cancel-report.json。未手动修数据库或快照。

### 新复现：独立环境安装缺少全局命令入口

用户在云平台 Web 终端输入 rexp 报 command not found，已检查确认：

- 实际入口仅存在于 /workspace/rexp-platform/env/platform/bin/rexp。
- /usr/local/bin/rexp、/usr/bin/rexp、/root/.local/bin/rexp 均不存在；普通 SSH 和登录 shell 的 command 查找均失败。不是仅仅没有激活实验环境。
- 本次人工隔离安装流程没有创建 PATH 可见的入口，先前绝对路径调用掩盖了这个遗漏。
- 当前代码 configured_runtime 仅能转交“原本就存在的全局 rexp”到专用解释器，ensure_platform_runtime 本身不创建全局入口。不能据此承诺任意 venv 安装后全局可用。
- 后续应统一平台 bootstrap/安装流程的入口登记与校验；Linux 用户级入口还应检查 PATH，不应把激活实验环境当作使用平台命令的前提。安装验收必须包含普通交互终端的 rexp version/doctor。
- 按用户此前只记录、暂不修复的要求，尚未创建软链接、修改 PATH 或更改发布代码。

### 按优先级整理

| 优先级 | 项目 | 分类与修复方向 |
| --- | --- | --- |
| 高 | 全局 rexp 不存在 | 已复现的安装流程遗漏；补全入口登记和普通终端验收。 |
| 高 | 非登录 SSH 将 NPU 探测失败显示成没有硬件 | 已复现的平台诊断缺陷；保留 stderr 和失败状态，支持明确的驱动环境准备与启动约定。当前通过登录环境运行只是绕行。 |
| 高 | 取消后 trial 仍 RUNNING/PENDING，父记录无结束时间 | 已复现的记录/查询收尾缺陷；终态、子尝试与真实进程退出同步。 |
| 中 | 实际插件清单仍有旧初始化参数 | 已复现的部署清单副本过期；仓库示例已更新，运行时私人副本未同步，需解决清单版本与更新入口。 |
| 中 | 新节点缺设置时仅报 Missing plugin setting | 已复现的 SSH-MCP 引导缺口；返回所需设置、配置位置、示例与下一步。 |
| 中 | 安装超时且无增量进度 | 已复现的安装体验问题；网络慢和宿主超时分开处理，本体来源与依赖镜像分开配置。 |
| 中 | skill 示例仍包含已删除 --domain；模板配置路径依赖 cwd | 已复现的文档/模板缺陷；与 CLI、实际工作目录统一。 |
| 中，待查 | 完成后立刻停调度器，自动评测结果缺失 | 已观察，尚未独立复现定位；主循环先处理 stop、后扫描评测可能形成收尾窗口，不能直接归因于断点恢复。 |
| 低 | CPU trial 标为 cuda、日志时区不明确 | 已复现的显示语义问题；避免把后端默认值当实际硬件，日志统一可读时区。 |
| 低 | Ray 并发参数警告与模板 checkpoint 频率警告 | 已观察；实际租约并发限制通过，需消除误导和示例开销，不是已证明的调度失控。 |

需要补测而非已确认故障：NPU Ray 搜索主动暂停/恢复、异常退出恢复、Optuna/ASHA 等搜索算法、大模型实际依赖兼容性。真卡运算、双逻辑设备隔离、普通任务插队和持续负载采样已经通过；利用率为 0 已用持续负载验证，不能列为资源采样 bug。

## 0.2.1 修复及真卡验收

用户随后授权修复上述问题。本轮已修改本地平台、SSH-MCP 和网页，并在本实例安装本地构建的 0.2.1；没有更新 2080Ti 主机，没有发布 PyPI 或推送 Git。

- 初始化登记全局命令：本实例 `/usr/local/bin/rexp` 已存在，普通非登录 SSH 直接执行 version/doctor 成功，无需激活平台环境。平台解释器仍位于根目录 `env/platform`，没有迁移实验数据。
- 非登录 Ascend 环境准备兼容 CANN 9 的 `cann/` 与旧版 `ascend-toolkit/latest`，保留显式配置，只选一套工具包；补齐已有库、算子与 Python 路径。新镜像的 `libhccl.so` 加载失败已在环境刷新和实际 runner 中消除。探针保留首次 Torch 导入错误，避免重复导入产生 triton 注册错误。
- 硬件探测失败返回 `accelerator_probe_error`，不会静默当作没有设备。此主机为一块物理卡、两个逻辑 NPU；每个逻辑设备 64GiB，没有将其称为两块物理卡。
- 取消后待实际进程退出再收尾结束时间；查询旧 Tune 快照时根据父任务终态修正未结束尝试。网页汇总也展示取消数量。
- 调度器停止时补做已完成任务的自动评测扫描；日志按节点时区输出，现场为 `CST`；CPU-only Tune 不再标 cuda。随机搜索并发由 BasicVariantGenerator 约束，消除忽略 max_concurrent_trials 的警告；CPU 示例不再每个样本都同步 Ray checkpoint。
- SSH 插件缺设置时返回配置位置、所需键与目标节点；安装支持进度和超时后的检查建议，不盲目自动重试。REXP 本体从正式 PyPI 下载并校验，依赖索引可另设。私人清单已同步，保留节点各自的路径设置；为兼容当前已运行宿主，默认安装索引暂存于私人 registry settings。
- skill 中失效的 `--domain` 示例和依赖 cwd 的提交路径已修正，随包副本同步。

### 远端验收结果

最终 wheel SHA256：`919a3ddc9840bfde7818e9dcbdd1a9a67fa2796ee58528d633d307e7bb04ba4d`。在平台、default、npu-test 三个既有环境仅升级 rexprun，不修改 Torch/CANN/Ray 等科研依赖。

- `run_008`：使用普通全局 `rexp start` 启动，四次真 NPU 参数尝试全部完成，分别分配逻辑设备 0/1，梯度断言通过，每次进度 6/6。
- `run_009`：两个真 NPU 尝试运行到 3/6 后取消。最终父任务 CANCELLED、结束时间存在、process_alive=false；两个已生成尝试均 CANCELLED，均有结束时间，worker PID 已退出；未派发剩余参数候选。
- 历史 `run_007`：原快照 RUNNING=2/PENDING=2，现在查询为 CANCELLED=4；未修改原 Ray checkpoint。
- `run_010`：普通实验完成 50 样本，自动评测结果 summarize.samples=50。日志现场时间为 `2026-11-01 21:54:23 CST`。停止边界的自动评测另有本地回归测试覆盖。
- 最终调度器 OFF，普通队列与 trial 队列均为空，npu-smi 显示无运行进程。保留 SSH 长连接及全部证据，远端汇总 `.platform/regression-021-final.json`。

### SFTP 环境问题与连接修复

此实例建立 SFTP 子系统时返回 exit code 127。旧 SSH-MCP 将其误判为 SSH 连接已失效并断开，导致五分钟跳板凭据过期后不能重连。新增窄范围分类：该错误返回非重试 SFTP_ERROR，保留已认证 SSH；真正的失效连接仍按原方式恢复。回归测试覆盖保留连接与失效连接清理。

最终 wheel 通过现有 SSH exec 分块传输，SHA256 一致。未擅自修改远端 sshd；该实例 SFTP 子系统仍需由镜像/服务器配置提供。SSH-MCP 新宿主代码已构建，当前进程保留旧代码以保住长连接，下次启动生效；未重启 MCP 或网页。

NPU 主动暂停/恢复、异常退出恢复、Optuna/ASHA 和大模型性能仍属于后续覆盖项，本轮没有将它们宣称为已完成真卡验证。

本地最终验证：平台全量 225 项测试通过（4 项跳过，264 秒）；SSH-MCP 插件、连接与真实传输相关 80 项通过，另有前序配置/参数/错误处理回归 189 项通过；网页 36 项通过，生产构建通过。平台 wheel/sdist 构建通过，修改的 Git diff 无空白错误。

随后用户授权正式发布：0.2.1 已上传正式 PyPI，wheel 与 sdist 的索引校验值均和本地一致；2080Ti 主机保持不动。用户将删除本昇腾实例并新建环境测试首次安装流程。
