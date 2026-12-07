# REXP 实验室专用版架构设计与演进计划

> 分支：`codex/lab-http-api`（实验室专用版主干）。个人单机版已封存于历史分支（`master` / `integration/handfree-ssh-mcp`），本分支不再兼容维护个人单机产品形态，仅保留单用户本地调试模式用于开发与单测。

---

## 1. 定位与核心设计原则

本分支面向**多用户、多算力节点实验室集群**，聚焦于**稳定可靠的算力资源管理与实验调度**。现阶段不投入 Web UI 开发，所有控制与查询能力均通过稳定的 HTTP/JSON API 与 CLI 暴露，供成员、AI Agent 以及未来的新版 Web UI 消费。

### 核心取舍与边界
1. **多用户调度靠「优先级 + 人工协商」**：默认 `priority=0` 按先来先服务排队；急需插队时由实验室成员协商，由管理员账户（临时会话、定时自动登出防混淆）调整优先级或发起安全让位（`priority-plan` / `expedite`）。暂不引入复杂的 Fair-Share 或硬性配额。
2. **多卡原子分配 + 队首逻辑留位（杜绝死锁与饿死）**：
   - 不拼卡（一张物理卡同一时刻仅运行一个实验），支持单实验占用多卡（2/4/8 卡）。
   - 多卡任务采用 All-or-Nothing 原子分配：凑不齐所需卡数时不启动进程，杜绝死锁。
   - 队首多卡任务在兼容卡不足时逻辑预留已有空闲卡，防止被后续小任务饿死；多余不冲突的空闲卡仍允许后续任务回填（Backfill）。
3. **外部占卡（野进程）保护——「卡不空就不分」**：
   - 派发前检查目标卡的实时硬件状态（CUDA / Ascend NPU / MUSA）。
   - 只要卡上存在计算进程或已用显存超过空闲阈值，一律跳过不分配，避免实验抢跑 OOM。
   - 节点服务以 root 权限解析占卡进程对应的 Linux 系统用户名，在 `wait_reason` 与资源接口中明确展示（如 `GPU 0: 外部进程占用 (bob, 18.2 / 24.0 GiB)`），便于人工协调。
4. **近期定向指定机器，中远期演进跨节点虚拟化**：
   - **近期**：提交时指定目标服务器（节点），在节点内支持按**显卡型号 + 卡数**自动选卡（无需写死物理卡号 `gpu_ids`，同时保留手动指定卡号的高级选项）。
   - **中远期**：在中央控制面支持跨节点算力虚拟化（只声明卡型号/卡数/环境要求，由中央跨机选点）。
5. **NAS + 节点本地盘混合存储**：
   - 节点显式区分本机盘 `local_root`（SQLite 状态库、Python 虚拟环境、高速缓存、本机大文件）与可选共享盘 `shared_roots`（NAS 挂载的公共模型/数据集目录）。
   - 红线：SQLite 数据库与高频 Python 虚拟环境绝不放 NAS。
6. **一致用户名 + 本机 UID 降权**：
   - 集群以各机一致的 Linux 用户名作为全局逻辑身份，不跨机硬传数字 UID。
   - 节点收到任务后按本机 `/etc/passwd` 映射 UID/GID/附加组并降权执行；服务与控制目录归 root 持有，成员无法读写数据库、凭据或他人源码。
7. **增购新服务器低成本接入**：
   - 新机器只需安装 `Node Agent`、运行初始化生成节点身份与注册凭据、自动上报硬件/卡型/本地与 NAS 存储及环境清单，由管理员在中央确认上线即可接入，不影响已有节点与在跑任务。

---

## 2. 分阶段实施路线图

### Phase 0：分支清理与个人版剥离（打地基）
- [x] 确立实验室专用版架构原则与分阶段路线图（本文档）
- [ ] 清理 Git 暂存区误入的 `.DS_Store`，补充 `.gitignore` 规则，移除废弃的 `client/`、`rexp/client/` 残留目录
- [ ] 梳理并逐步剥离个人单机版双轨分叉代码与冗余文档，保留核心引擎（多后端探测、UUID 设备池、Runner/Checkpoint、Ray Tune 租约、环境探测）及单用户本地开发调试模式

### Phase 1：算力节点执行器（Node Agent）重构（近期核心）
- [ ] **单守护进程（Node Daemon）**：合并 `api serve` 与 `scheduler` 为单一节点守护进程，统一生命周期与锁机制，消除双进程写 `nodes.yaml` / `lab-environments.json` 竞态
- [ ] **Worker 容错与断网自保**：`WorkerStore` 增加短时连接重试与退避，节点服务重启或中央失联时不中断在跑实验
- [x] **外部占卡检测**：在 CUDA / Ascend NPU / MUSA 上落地「进程 + 显存阈值」空卡检测，并解析占卡进程用户名写入 `wait_reason` 与 `/api/v1/resources`
- [ ] **节点内按卡型号 + 卡数调度**：配置与调度器支持 `gpu_model` + `gpu_count`（兼容异构混插机器），巩固多卡原子分配与队首逻辑留位
- [ ] **提交、降权文件操作与共享资产重构**：
  - 替换 16 MiB 单行 JSON+Base64 提交限制与硬编码 `v1`，消除双份冗余源码拷贝
  - 重构 `lab_files.py`，减少高频 fork 并透出真实错误输出
  - 声明并上报 `local_root` / `shared_roots`（NAS）存储视图，补齐成员 `rexp lab` 缺失命令（`queue`、`tune`、`models/datasets`、环境管理）
- [ ] **新服务器标准化接入脚本**：完善 Linux `systemd` 一键安装、硬件探测与注册初始化流程

### Phase 2：轻量中央控制面（Central Hub，近期核心，无 UI）
- [ ] **节点池与新机接入**：节点注册、心跳健康检查、审批上线、维护下线与全局资源聚合视图
- [ ] **统一身份与管理员会话**：全局用户名映射、成员只读/写归属隔离、管理员定时过期会话与操作审计
- [ ] **定向路由与标准 HTTP API 契约**：支持指定目标节点提交（机内按卡型选卡），固化版本化 `/api/v1/*` 接口供 CLI、AI Agent 及未来新 Web UI 使用

### Phase 3：跨节点虚拟化与生态增强（中远期计划，暂不实施）
- [ ] **跨节点算力虚拟化调度**：允许提交时省略目标节点，按卡型/卡数/显存/环境要求由中央全局队列跨机自动选点与留位
- [ ] **环境配方（Recipe）与按需构建**：中央维护环境配方，结合 NAS wheel 缓存由目标节点用 `uv` 在本机 SSD 按需构建并缓存环境
- [ ] **基于 NAS 的跨节点 Checkpoint 续跑**：暂停任务恢复时可调度至同卡型的其他空闲节点继续执行
- [ ] **全新 Web UI**：基于 Phase 2 固化的中央 HTTP API 从零构建简洁好用的新版控制台

---

## 3. 当前已实现节点能力速览（待 Phase 1 重构演进）

本分支当前已具备以下节点侧基础实现，将在 Phase 1 中重构收口：
- **节点控制与 Broker**：`rexp/server/lab.py`、`rexp/cli/lab.py`、`rexp/server/lab_client.py`、`rexp/server/lab_files.py`
- **节点 HTTP API (`/api/v1/*`)**：`rexp/server/http_api.py`（Bearer 鉴权、`X-REXP-Node` 身份校验、SQLite 分页 `runs/queue`、`priority-plan` & `expedite`、`tune` 分页/图表/策略、`scheduler` 启停、审计日志 `api-audit.jsonl`）
- **多卡留位与让位调度雏形**：`rexp/server/lab_queue.py`
- **卡级资源采样**：`rexp/server/resource_snapshot.py`（CUDA / MUSA / Ascend NPU）
- **内部多用户测试节点打包工具**：`tools/lab-test/`

### 节点部署基本要求（Linux 多用户）
1. 平台运行环境由系统管理员安装在成员不可写的路径（如 `/opt/rexp-runtime`），服务以 Linux root 运行；成员实验与探测子进程自动降权至提交者 UID/GID/附加组。
2. 实验室平台根目录（如 `/srv/rexp-lab`）须为新建目录，根目录与 `.platform` 由 root 持有（`0700`），禁止成员写入控制目录或直接读取数据库/凭据。
3. 跨主机访问 HTTP API 须启用 `--tls-cert` / `--tls-key` 或置于可信反向代理之后；仅在明确受控内网允许 `--allow-http`。

### 当前验证状态
- 已有本地 HTTP 鉴权、角色/归属、源码快照、worker capability、分页、多卡留位与优先运行让位测试（`tests/test_lab_api.py`、`tests/test_lab_resources.py`）。
- 尚未在真实 Linux 多卡服务器上完成多 UID、GPU 访问组、跨账号 Ray 进程与外部野进程占卡的真机验收（列入 Phase 1 验收项）。
