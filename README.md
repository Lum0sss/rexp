# REXP — Research Experiment Platform (Lab Edition)

**面向科研实验室的多用户、多算力节点实验调度与资源管理平台**  
支持 **NVIDIA CUDA**、**华为昇腾 Ascend NPU** 与 **摩尔线程 MUSA** 异构集群，单包双角色部署，零重型集群依赖，离线/内网优先。

---

## 为什么做 REXP Lab？

实验室多台 GPU/NPU 服务器共享时，常见痛点包括：
- 同学之间抢卡、多卡大任务被单卡小任务长期饿死，或有人直接 SSH 跑野进程导致别人实验 OOM；
- 服务器分布在不同机器（甚至不同架构的 CUDA / 昇腾 / 摩尔线程），每次找空卡、看谁占了卡、查排队进度都要逐台 SSH 登录；
- 传统集群调度器（Slurm / Kubernetes）部署与运维门槛过高，而实验室日常只需要「优先级排队 + 人工协商调优 + 安全断点让位 + 轻量化管理面板」。

REXP Lab 采用 **「中央控制面（Hub）+ 算力节点自治（Node Agent）」** 的极简两层架构：
- **单仓单包，按角色启动**：同一个 Python 包 `rexprun`（命令 `rexp`），在管理机跑 `rexp hub serve`，在算力机跑 `rexp api serve`，在个人电脑跑 `rexp hub login / mcp`。
- **Hub 掉线不影响实验**：每台算力节点各自维护本地队列与内嵌调度器；即便 Hub 重启或失联，正在运行的实验照常执行，排队任务照常自动派发。

---

## 整体架构

```text
成员浏览器 (内嵌轻量化 Web UI)   │   成员本机 CLI / 单一 Hub MCP (`rexp hub mcp`)
                    └────────────────────┼────────────────────┘
                                         ▼
              ┌────────────────────────────────────────────────────┐
              │  Central Hub (`rexp hub serve`，无需 GPU，1核1G即可) │
              │  - 后台每 5s 定时采样全集群硬件/温度/显存/在跑实验     │
              │  - 统一账号与服务器 UID 关联、全员透明只读/本人可管理  │
              │  - 管理员 30 分钟自动过期会话、调优先级、安全让位、审计 │
              │  - 一次性 Join Token 新服务器引导接入                │
              │  - 可选跨节点智能选机 (`rexp hub submit auto`)       │
              └──────────────┬───────────────────────┬─────────────┘
                             │ HTTPS / 内网 HTTP      │ X-REXP-Node UUID 强校验
                             ▼                       ▼
        ┌─────────────────────────────┐   ┌─────────────────────────────┐
        │ 算力节点 A (`rexp api serve`) │   │ 算力节点 B (`rexp api serve`) │
        │ - 单守护进程（API+Broker+调度）│   │ - 单守护进程（API+Broker+调度）│
        │ - Linux root 服务 + UID 降权 │   │ - Linux root 服务 + UID 降权 │
        │ - 多卡原子分配 + 逻辑留位防饿死│   │ - 多卡原子分配 + 逻辑留位防饿死│
        │ - 外部野进程占卡自动避让+报人名│   │ - 外部野进程占卡自动避让+报人名│
        │ - 本机 `rexp` 无特权直连提交  │   │ - 本机 `rexp` 无特权直连提交  │
        └─────────────────────────────┘   └─────────────────────────────┘
```

---

## 核心特性

- **多硬件后端支持**：原生支持 NVIDIA CUDA、华为昇腾 Ascend NPU、摩尔线程 MUSA，按驱动 UUID 稳定绑定设备池，支持同机混插多型号显卡按 `resources.gpu_model` + `gpu_count` 自动选卡。
- **多卡防死锁与防饿死**：多卡任务采用 All-or-Nothing 原子全量分配，队首多卡任务自动逻辑预留兼容空闲卡防止被小任务饿死，不冲突的空闲卡仍可自动回填（Backfill）。
- **外部野进程占卡保护（「卡不空就不分」）**：派发前自动检查目标卡硬件状态，发现非平台计算进程或显存超过空闲阈值自动跳过不分配，并解析占卡进程对应的 Linux 用户名展示在面板和等待原因中。
- **安全断点与优先让位**：实验通过 `ctx.checkpoint(...)` 原子保存 SHA-256 校验断点；节点异常中断重启后自动从断点恢复；管理员发起优先让位（`expedite`）时安全暂停占位任务，目标结束后按原顺位自动续跑。
- **Linux 多用户安全隔离与结构化存储**：算力节点服务以 root 管理控制目录，所有成员实验产物按提交者结构化存放在 `runs/<owner_name>/<project>/<version>/<run_id>/`（同名项目互不冲突、磁盘占用一目了然），实验、环境探测与日志/清理操作均降权至提交者自己的 Linux UID/GID/附加组执行，成员无法读写数据库、凭据或他人源码。
- **双通道实验提交**：
  - 日常开发调试：SSH 登录算力机，在自己工作目录改代码后直接 `rexp submit --project-dir ...`；
  - 便捷远程提交：在个人电脑通过 `rexp hub submit <node_id | auto>` 直接提交，两种方式进入完全同一个节点队列。
- **内嵌轻量化 Web UI + 单一入口 Hub MCP**：
  - `rexp hub serve` 直接提供零构建、离线可用的 Web 面板（算力总览、8 卡+ 高密度网格、实验详情抽屉、日志/配置快照、一键新机接入向导、成员 UID 管理与审计日志）；
  - AI Agent（Codex / Claude / Cursor 等）只需配置一个 `rexp hub mcp`，新服务器接入 Hub 后无需修改配置即可按 `node_id` 无感调用。

---

## 快速上手

### 1. 安装（源码 / Git）

> 当前实验室版暂未发布到 PyPI，请直接从仓库源码安装（避免误装旧单人版包）。

```bash
git clone https://github.com/Lum0sss/rexp.git
cd rexp
pip install -e .
# 或直接一步安装：
# pip install git+https://github.com/Lum0sss/rexp.git
```

### 2. 部署 Central Hub（任意一台轻量 Linux 机或 WSL）

**生产一键部署（推荐，含 `systemd` 守护与可选 NAS 每日 SQLite 备份）**：

```bash
sudo bash tools/lab-hub/install-lab-hub.sh \
  --admin labadmin \
  --admin-password "请改为强密码" \
  --host 0.0.0.0 --port 8800 --allow-http \
  --nas-backup-dir /mnt/nas/backups/rexp-hub
```

或手动前台体验：

```bash
rexp hub init --dir ~/.rexp-hub --admin labadmin
rexp hub serve --dir ~/.rexp-hub --host 0.0.0.0 --port 8800 --allow-http
```

启动后浏览器打开 `http://<HUB_IP>:8800/` 即可进入管理面板。

### 3. 接入一台新算力服务器（一行命令）

1. 管理员在 Hub Web UI 的 **「新节点接入」** 页面（或执行 `rexp hub join-token`）签发一个 15 分钟有效的一次性接入码，直接复制生成的命令；
2. 在新算力服务器上以 `root` 执行该命令（例如接入带 NAS 挂载的服务器）：

```bash
sudo bash tools/lab-node/install-lab-node.sh \
  --node-id gpu-server-01 \
  --host <NODE_IP> --port 8787 --allow-http \
  --shared-root nas_models=/mnt/nas/models \
  --join http://<HUB_IP>:8800 \
  --join-token <一次性接入码>
```

安装脚本会自动创建隔离运行环境、启动单守护进程并主动向 Hub 完成校验注册。

### 4. 成员日常使用

**方式 A：浏览器面板**  
管理员在 Web UI「成员与审计」页为成员创建账号并关联其算力机 Linux UID 后，成员登录 `http://<HUB_IP>:8800/` 即可查看全实验室卡忙闲、外部占卡人、完整排队顺位与实验详情，管理自己的实验。

**方式 B：在算力机 SSH 本地提交（推荐科研开发与调试）**

```bash
rexp connect --socket /run/rexp-lab-node/control.sock
rexp info
rexp env-add research --python /home/alice/envs/torch/bin/python --description "PyTorch 2.5"
rexp submit --project-dir ~/work/demo --config ~/work/demo/configs/smoke.yaml
rexp queue
rexp logs run_001
```

**方式 C：在个人电脑通过 Hub CLI / AI Agent（单一 Hub MCP）**

```bash
# 登录一次即可保存 Hub 地址（后续切换 Hub 服务器只需重新 login，无需改 MCP 配置）
rexp hub login --url http://<HUB_IP>:8800 --username alice
rexp hub overview
rexp hub my-runs --all
rexp hub placement-preview --gpu-count 2 --gpu-model "RTX 4090"
rexp hub submit auto --project-dir ./demo --config ./demo/configs/smoke.yaml

# 注册单一入口 Hub MCP（Codex 示例）
codex mcp add rexp-hub -- rexp hub mcp
```

---

## 项目目录结构

```text
rexp/
  core/        共享内核：配置 Schema、设备型号/UUID 策略、SQLite 状态库、进程与断点工具
  server/      算力节点执行器：单守护进程 HTTP API、Unix Socket Broker、多卡留位调度器、
               外部占卡检测、降权文件操作、Runner、Ray Tune 租约
  hub/         中央控制面：SQLite 存储、节点安全客户端、后台采样聚合、智能选机、
               HTTP API、单一入口 MCP、内嵌轻量化 Web UI (`rexp/hub/web/index.html`)
  cli/         命令行入口：`rexp`（成员直连命令）/ `rexp hub` / `rexp api` + 实验模板
tools/
  lab-hub/     Central Hub Linux systemd 一键部署与每日 NAS 备份脚本
  lab-node/    算力节点 Linux systemd 一键接入脚本
tests/         单元测试与多节点端到端联调测试（python -m unittest discover -s tests）
```

---

## Roadmap & TODO

- [x] **Node Agent 单守护进程**：合并 HTTP API、Unix Socket Broker 与内嵌调度器，跨进程文件锁 + `WorkerStore` 断线重试
- [x] **外部野进程占卡检测**：CUDA / Ascend NPU / MUSA 空卡检测 + OS 占卡用户名解析
- [x] **节点内按 `gpu_model` 调度 & 多卡逻辑留位防饿死**
- [x] **Central Hub 控制面 + 内嵌轻量化 Web UI + 单一入口 Hub MCP**
- [x] **一次性 Join Token 新节点自动回调接入 & Hub `systemd` 一键部署脚本**
- [x] **跨节点智能选机（可选 `rexp hub submit auto`）**
- [x] **Ray Tune 搜索工作台集成**：Hub Web UI 与 Hub MCP 原生支持跨节点 Ray Tune 超参搜索总览、SVG 优化收敛轨迹、分布直方图、双目标 Pareto 前沿、Trial 分页筛选与 `yield_to_normal` 动态让位开关
- [x] **防爆盘保护、僵尸占卡告警与 `tar.gz` 源码打包**：节点实时监控本地/NAS 剩余磁盘空间与成员占用排行（低空间自动暂停派发新任务）、Hub 自动高亮连续 30 分钟 `0%` 算力的疑似卡死 GPU、源码快照采用压缩 `tar.gz`（上限提升至 64 MiB 并自动拦截大模型权重文件）
- [ ] **TODO — 实验完成 / 异常中断主动通知**：默认支持浏览器桌面弹窗（开网页即用）与 SMTP 邮件通知（管理员配置公共发件箱，成员仅填收件邮箱），并支持成员个人可选配置微信推送（Server酱 / PushPlus）或自定义 Webhook（Bark / ntfy / 飞书 / 钉钉等），在实验完成、崩溃或长时间 0% 算力卡死时自动提醒
- [ ] **TODO — 全集群显卡虚拟化调度**：将多台服务器的 GPU/NPU 抽象为统一算力池，用户只需声明显卡型号/卡数/显存需求（无需关心具体机器），由 Hub 全局队列统一跨节点排队、留位与自动分发
- [ ] **TODO — NAS 共享模型与数据集统一管理**：统一管理挂载在 NAS 上的公共模型权重、数据集注册表、下载同步与权限视图，实现全实验室多节点免重复下载、路径一致引用
- [ ] **TODO — 多机环境配方（Environment Recipes）**：在 Hub 统一登记实验环境配方（Python 版本 + 依赖清单 + 可选 NAS wheel 缓存），新节点收到任务时按需自动用 `uv` 在本机 SSD 构建并缓存对齐环境
- [ ] **TODO — 基于 NAS 的跨节点 Checkpoint 续跑**：暂停或中断的实验在恢复时，支持由 Hub 调度至拥有同型号空闲卡的其他节点直接读取 NAS 断点继续运行

---

## 开发与测试

```bash
pip install -e .
python -m unittest discover -s tests
```

## License

MIT License
