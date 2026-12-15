# REXP 实验室专用版架构设计与演进计划

> 分支：`codex/lab-http-api`（实验室专用版主干）。个人单机版已封存于历史分支（`master` / `integration/handfree-ssh-mcp`），本分支不再兼容维护个人单机产品形态，仅保留单用户本地调试模式用于开发与单测。

---

## 1. 定位与核心设计原则

本分支面向**多用户、多算力节点实验室集群**，聚焦于**稳定可靠的算力资源管理与实验调度**，采用「Central Hub 控制面（含内嵌轻量化 Web UI 与单一入口 Hub MCP）+ Node Agent 独立调度」架构。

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

### Phase 0：分支清理与个人版剥离（打地基 — 已完成）
- [x] 确立实验室专用版架构原则与分阶段路线图（本文档）
- [x] 清理 Git 暂存区误入的 `.DS_Store`，补充 `.gitignore` 规则，移除废弃的 `client/`、`rexp/client/` 残留目录与过时单人版历史文档
- [x] 独立维护 GitHub 实验室版主干，保留多后端探测、UUID 设备池、Runner/Checkpoint、Ray Tune 租约、环境探测核心引擎及单用户本地测试模式

### Phase 1：算力节点执行器（Node Agent）重构（近期核心 — 已完成）
- [x] **单守护进程**：合并 `api serve` 与 `scheduler` 为单一节点守护进程，统一生命周期与锁机制，消除双进程写 `nodes.yaml` / `lab-environments.json` 竞态
- [x] **Worker 容错与断网自保**：`WorkerStore` 增加短时连接重试与退避，节点服务重启或中央失联时不中断在跑实验
- [x] **外部占卡检测**：在 CUDA / Ascend NPU / MUSA 上落地「进程 + 显存阈值」空卡检测，并解析占卡进程用户名写入 `wait_reason` 与 `/api/v1/resources`
- [x] **节点内按卡型号 + 卡数调度**：配置与调度器支持 `gpu_model` + `gpu_count`（兼容异构混插机器），巩固多卡原子分配与队首逻辑留位
- [x] **提交、降权文件操作与共享资产重构**：支持 `--version` 提交、`lab_files.py` 透出真实错误输出、声明并上报 `local_root` / `shared_roots`（NAS）存储视图，并将成员命令全部提升为直接顶层 `rexp` 命令（`connect`、`info`、`resources`、`assets`、`env-add`、`submit`、`runs`、`queue`、`logs`、`results`、`run`、`tune`；保留隐藏 `rexp lab` 兼容别名）
- [x] **新服务器标准化接入脚本**：提供 `tools/lab-node/install-lab-node.sh` 与接入指南，覆盖 Linux `systemd` 单守护进程、NAS 共享目录登记与注册凭据输出

### Phase 2：轻量中央控制面（Central Hub，近期核心，无 UI — 已完成）
- [x] **节点池与新机接入**：`rexp/hub/`（SQLite 本地库 `hub.db` + `node_client.py` 严格校验 `X-REXP-Node`、禁重定向）与 `rexp hub init / node-add / node-list / node-status / overview`
- [x] **统一身份与管理员会话**：以一致 Linux 用户名自动在目标节点核验并缓存 `(username, uid)` 映射；成员读写归属隔离、管理员定时过期会话（默认 30 分钟且轮询不自动续期）与管理审计日志 `audit_log`
- [x] **定向路由与标准 HTTP API 契约**：提供 `/api/v1/hub/health`、`auth/*`、`overview`（聚合全集群节点、卡型统计 `by_gpu_model` 与外部占卡人）、`nodes*`、`users*`、`audit` 及 `/api/v1/hub/nodes/<node_id>/*` 定向路由，供 CLI、AI Agent 及未来新 Web UI 消费

### Phase 3：跨节点虚拟化与生态增强（推进中 / TODO）
- [x] **跨节点算力智能选机（可选）**：新增 `rexp/hub/placement.py`、`POST /api/v1/hub/placement/preview` 与 `POST /api/v1/hub/submit`（`rexp hub submit auto`），支持按 `gpu_model` / `gpu_count` / `min_vram_gb` / `environment` 在全集群自动选机，同时兼容显式指定节点
- [x] **轻量化内嵌 Web UI & Ray Tune Studio**：零构建依赖、支持深浅色主题切换，内嵌于 `rexp hub serve`（`GET /`），提供 5 秒后台定时采样算力总览、高密度 8 卡+ 网格、实验详情抽屉、**Ray Tune 搜索工作台（SVG 收敛曲线 / 直方图 / 双目标 Pareto 前沿 / Trial 分页与详情 / 动态让位开关）**、成员 UID 关联与一键新机接入向导
- [x] **防爆盘保护、僵尸占卡检测与 `tar.gz` 源码打包**：节点上报磁盘剩余空间与 `runs/<owner>/` 成员占用排行并在低于 `min_free_disk_gb`（默认 5 GiB）时暂停派发新任务；Hub 检测占卡期间连续 30 分钟 `0%` 算力并告警；提交改用压缩 `tar.gz`（单文件 ≤ 32 MiB、总计 ≤ 64 MiB，自动拦截权重文件）
- [x] **实验完成 / 异常中断主动通知**：支持每个成员独立配置个人通知渠道（浏览器桌面弹窗、公共 SMTP 邮件、Bark、自定义 Webhook），每条渠道带「测试」按钮，严格按归属仅推送本人实验的完成、失败与 30m 0% 卡死告警
- [ ] **TODO — 全集群显卡虚拟化调度**：将多台服务器抽象为统一算力池，由 Hub 全局队列统一跨节点排队、多卡留位与自动分发
- [ ] **TODO — NAS 共享模型与数据集统一管理**：统一管理 NAS 公共模型权重、数据集注册表、下载同步与权限视图，避免多机重复下载
- [ ] **TODO — 环境配方（Recipe）与按需构建**：中央维护环境配方，结合 NAS wheel 缓存由目标节点用 `uv` 在本机 SSD 按需构建并缓存环境
- [ ] **TODO — 基于 NAS 的跨节点 Checkpoint 续跑**：暂停任务恢复时可调度至同卡型的其他空闲节点继续执行

---

## 3. 核心模块速览

- **中央控制面（Central Hub）**：`rexp/hub/store.py`、`rexp/hub/node_client.py`、`rexp/hub/service.py`、`rexp/hub/placement.py`、`rexp/hub/http_api.py`、`rexp/hub/client.py`、`rexp/hub/mcp.py`、`rexp/hub/web/index.html`、`rexp/cli/hub.py`
- **节点控制与 Broker（Node Agent）**：`rexp/server/lab.py`、`rexp/cli/lab.py`、`rexp/server/lab_client.py`、`rexp/server/lab_files.py`、`rexp/server/http_api.py`、`rexp/server/lab_queue.py`、`rexp/server/resource_snapshot.py`
- **生产部署与验收脚本**：`tools/lab-hub/install-lab-hub.sh`、`tools/lab-node/install-lab-node.sh`、`tools/lab-test/`

### 节点部署基本要求（Linux 多用户）
1. 平台运行环境由系统管理员安装在成员不可写的路径（如 `/opt/rexp-runtime`），服务以 Linux root 运行；成员实验与探测子进程自动降权至提交者 UID/GID/附加组。
2. 实验室平台根目录（如 `/srv/rexp-lab`）须为新建目录，根目录与 `.platform` 由 root 持有（`0700`），禁止成员写入控制目录或直接读取数据库/凭据。
3. 跨主机访问 HTTP API 须启用 `--tls-cert` / `--tls-key` 或置于可信反向代理之后；仅在明确受控内网允许 `--allow-http`。

### 当前验证状态
- 已有本地 HTTP 鉴权、角色/归属、源码快照、worker capability、分页、多卡留位与优先运行让位测试（`tests/test_lab_api.py`、`tests/test_lab_resources.py`）。
- 尚未在真实 Linux 多卡服务器上完成多 UID、GPU 访问组、跨账号 Ray 进程与外部野进程占卡的真机验收（列入 Phase 1 验收项）。

### 三端兼容契约与安全更新规范
- **一包三用，低耦合迭代**：Hub（`rexp hub serve`）、Node（`rexp node serve`）与用户端（`rexp hub mcp` / Skill）共用同一个 `rexp` 包，但更新频率解耦：Hub Web UI 与通知可随时迭代，不要求 Node 或用户端同步升级。
- **`/api/v1` 只增不减**：HTTP API 仅允许新增可选字段或路由，不得删除/重命名旧字段；Hub 对旧版 Node 缺失字段一律安全兜底，并在 Web UI 节点卡片展示各节点 `platform_version`（仅 `api_version` 不兼容时标黄提示）。
- **三端安全更新方式**：
  - **Hub**：随时升级并重启（1~2 秒），不影响任何在跑实验，SQLite 自动平滑建表/迁移。
  - **Node**：优先在 Hub 将节点置为「维护模式」等待在跑实验自然结束再升级；紧急更新时通过「停止调度器」触发安全 Checkpoint 暂停，升级重启后自动续跑。
  - **用户端 & 降级**：旧版 Skill 与 MCP 继续兼容新版 Hub；若 Hub 宕机，Agent 直接通过 SSH / 通用 SSH MCP 连接目标节点执行本地 `rexp` CLI 即可。
