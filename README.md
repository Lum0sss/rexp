# REXP — Research Experiment Platform (Lab Edition)

**面向科研实验室的多用户、多算力节点实验调度与资源监控平台**  
采用 **「开放微内核 Hub + 插件化采集/云厂商/调度器」** 架构：支持零 Agent SSH 实时显卡与健康监控、**Slurm 26.11 统一调度与单卡透明借用/抢占（`rexp/preempt`）**、多云实例统一面板（AutoDL / 超算互联网 SCNet / 摩尔线程 MornAI），以及兼容 **NVIDIA CUDA / 华为昇腾 Ascend NPU / 摩尔线程 MUSA** 的轻量 Node Agent。

---

## 整体架构

```text
成员浏览器 (React 19 + Vite Web UI `web/`)  │  AI Agent (`http://<HUB>/mcp` Streamable HTTP 或 `rexp hub mcp`)
                    └────────────────────────┼────────────────────────┘
                                             ▼
              ┌──────────────────────────────────────────────────────────┐
              │  Central Hub (`rexp hub serve`, Open Micro-Kernel)       │
              │  - `rexp/hub/kernel`: EventBus / SSE 推送 / SSHRunner    │
              │  - `collectors`: nvidia-smi 流式采集 / CPU / PCIe 健康   │
              │  - `providers`: 静态 SSH / Slurm 节点 / AutoDL / SCNet   │
              │  - `schedulers`: Slurm 26.11 + Drain Guard + 单卡借用抢占 │
              │  - `modules`: 节点监控 / 硬件健康 / 选卡提交 / 云算力 / AI │
              └──────────────┬───────────────────────────┬───────────────┘
                             │ SSH 免 Agent / Slurm      │ HTTP Node API (兼容轻量节点)
                             ▼                           ▼
        ┌───────────────────────────────┐   ┌───────────────────────────────┐
        │ Slurm 集群节点 (`slurmd`)      │   │ 独立/异构算力节点 (`rexp api`) │
        │ - Slurm 26.11 + Pyxis         │   │ - 纯 Python 单守护进程        │
        │ - SingleGpuDrainGuard 野进程防护│  │ - 适配 Ascend NPU / MUSA / 云卡│
        │ - librexp_gpu_gate 单卡透明借用│   │ - 本地排队 + 应用层 Checkpoint │
        └───────────────────────────────┘   └───────────────────────────────┘
```

---

## 核心特性

- **微内核与插件化 Hub（`rexp/hub/kernel` & `plugins`）**：
  - **零 Agent 实时监控**：通过 Hub 原生 `SshRunner` 直接流式采集 Linux/Windows 主机的 `nvidia-smi`、CPU、内存与系统信息，支持按需监控（无前端查看时自动休眠降载）与 SSE 实时推送。
  - **硬件健康诊断（`health_probe`）**：自动检查 PCIe 链路降速、NVML 异常与主机连通状态。
- **Slurm 26.11 调度 + 单卡 Drain Guard + 透明借用抢占**：
  - **跨机选卡与提交**：Web「作业与选卡」按可用卡型、卡数、精度/互联特征实时预览候选节点并生成 `sbatch` 参数，支持任意命令、交互开发卡与规范实验。
  - **野进程防护（`SingleGpuDrainGuard`）**：检测到非 Slurm 进程占卡时自动只对该卡执行单卡 `Drain`（标为 `external_process:`），进程退出后自动 `Resume`，且绝不误恢复人工排除（`manual_exclude:`）或坏卡（`hardware_fault:`）。
  - **单卡透明借用与无感抢占（`rexp/preempt`）**：基于 `librexp_gpu_gate.c` 共享内存门控与守护进程，在 Slurm `TaskProlog` 联动下支持空闲显存借用、卡主回归时安全让位与恢复。
- **多云算力统一视图（`providers`）**：统一接入 **AutoDL**、**SCNet（超算互联网）**、**MornAI** 实例列表、余额账单、SSH 信息与开关机控制。
- **现代化 Web UI + 原生双模式 AI MCP**：
  - 前端位于 `web/`（React 19 + TypeScript + Tailwind v4 + Vite 6），内建 `--mock` 全功能演示模式；
  - 除本地 stdio `rexp hub mcp` 外，Hub 原生提供 **Streamable HTTP MCP（`POST /mcp`）** 与动态 AI Skill/配置生成，客户端无需本地安装 Python 环境即可接入。
- **兼容轻量 Node Agent（`rexp api serve`）**：完整保留原有纯 Python 多用户节点守护进程与客户端（支持 `~/rexp` 个人实验空间、安全断点让位、Ascend NPU / 摩尔线程 MUSA 探测与个人多渠道通知）。

---

## 快速上手

### 1. 本地源码安装与构建前端

```bash
git clone https://github.com/Lum0sss/rexp.git
cd rexp

# 1) 安装 Python 后端与 CLI
pip install -e .

# 2) 构建 React Web 前端（生成 web/dist）
cd web && npm ci && npm run build && cd ..
```

### 2. 启动 Central Hub

**快速体验（内置 4 节点异构算力与 Mock Slurm 调度演示）**：

```bash
rexp hub init --dir ~/.rexp-hub --admin labadmin
rexp hub serve --dir ~/.rexp-hub --host 127.0.0.1 --port 8800 --mock --monitoring-mode always
```

**生产 / 真实环境启动**：

```bash
rexp hub init --dir ~/.rexp-hub --admin labadmin
rexp hub serve --dir ~/.rexp-hub --host 0.0.0.0 --port 8800 --allow-http
# 若需加载自定义主机/云平台/Slurm 配置文件：
# rexp hub serve --dir ~/.rexp-hub --config configs/hub.yaml --host 0.0.0.0 --port 8800 --allow-http
```

启动后浏览器打开 `http://<HUB_IP>:8800/` 进入控制台。

> 若未配置 Slurm 集群，可在网页 **「系统管理 → 新增主机」** 填写目标机器的 SSH Alias / IP，Hub 即刻开启免 Agent 显卡与硬件健康监控；如需启用作业调度与单卡借用抢占，请在 Linux 管理机与算力节点部署 Slurm 26.11（`.github/workflows/build-slurm-debs.yml` 提供自动构建的 `.deb` 包）。
> 若开启 `forward-auth` 多用户登录并需要按各成员真实 Linux UID 提交 Slurm 作业，请在管理员确认后按 [tools/lab-hub/README.md](tools/lab-hub/README.md#多用户-slurm-提交提权配置需管理员确认后手动执行) 在 Hub 主机配置最小权限 `sudoers` 与 `nologin` 占位账号。

### 3. 接入 AI Agent（MCP）

- **方式 A：远程免安装（推荐）**：在 Hub Web UI 顶栏打开 **「AI / MCP 接入」**，直接复制带个人 Token 的 Streamable HTTP 配置（指向 `http://<HUB_IP>:8800/mcp`），客户端无需安装 `rexp`。
- **方式 B：本机 stdio CLI**：

```bash
rexp hub login --url http://<HUB_IP>:8800 --username alice
codex mcp add rexp-hub -- rexp hub mcp
```

---

## 项目目录结构

```text
rexp/
  core/             共享内核：配置 Schema、设备策略、SQLite 状态库、断点与实验目录工具
  hub/
    kernel/         微内核底座：App 宿主、EventBus、SSE 推送、SSHRunner、TelemetryStore
    plugins/
      auth/         认证插件（none / forward_auth）
      collectors/   监控采集器（nvidia_smi / linux_cpu / win_cpu / health_probe）
      providers/    主机与云厂商接入（static_ssh / slurm_nodes / autodl / scnet / mornai / mock）
      schedulers/   调度插件（Slurm 26.11 / SingleGpuDrainGuard / preemption）
      modules/      HTTP/SSE 业务模块（monitor / health / jobs / cloud / ai_mcp / preemption / nodes_admin）
    http_api.py     统一 HTTP/SSE/MCP 入口与旧版 `/api/v1/hub/*` 兼容层
  preempt/          单卡透明借用与抢占引擎（C 拦截门控 `librexp_gpu_gate.c`、状态机、守护进程）
  server/           轻量 Node Agent 单守护进程、多卡留位调度、Ascend/MUSA 适配、Runner
  cli/              命令行入口：`rexp` / `rexp hub` / `rexp api` / `rexp preempt`
web/                React 19 + TypeScript + Tailwind v4 前端工程（`npm run build` 输出至 `web/dist`）
tools/              部署与打包脚本（`lab-hub/`、`lab-node/`、`sync_skills.py` 等）
docs/               架构设计、Schema 契约、`webui-api-contract.md` 与使用说明书
tests/              Python 单元测试 / E2E / 前端单测（Vitest/Node）
```

---

## 开发与测试

```bash
# Python 单元测试
python -m unittest discover -s tests

# 前端类型检查、单测与构建
cd web && npm test && npm run build
```

---

## 近期迭代规划（TODO）

- [x] **微内核 Hub + React 19 新版控制台 + Streamable HTTP `/mcp`**
- [x] **Slurm 26.11 调度集成、`SingleGpuDrainGuard` 与单卡透明借用抢占（`rexp/preempt`）**
- [x] **多云实例面板（AutoDL / SCNet / MornAI）**
- [ ] **双调度器融合插件**：将独立节点的 `rexp api`（Ascend NPU / 摩尔线程 MUSA / 轻量节点）封装为 `SchedulerPlugin` 接入微内核，与 Slurm 集群在同一面板按节点透明混用
- [ ] **选卡发起与交互体验优化**：CPU/内存默认改为按卡数自动配额、支持个人租卡独占/共享可见性开关、修复超长弹窗顶部对齐与滚动截断

## License

MIT License
