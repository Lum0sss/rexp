# REXP 会话交接文档（2026-10-01）

> **历史记录（原客户端 / HTTP 方案）**：下文描述的是旧方案的交接状态，
> 不代表 `integration/handfree-ssh-mcp` 分支当前命令。当前 SSH 方案请看
> [使用说明书](docs/使用说明书.md) 与 [SSH MCP 接入说明](docs/ssh-mcp-integration.md)。

> **用途**：把当前会话的全部上下文固化成一个文件，让**另一台电脑上的 Codex / Agent 直接接手继续开发**。
> 新电脑上的第一步：把本仓库 + `AGENTS.md` + 本文件一起给 Codex，说一句「按 HANDOFF.md 接手继续开发」即可。
>
> **⚠️ 本文件含 TestPyPI 令牌等凭据**：不要 push 到公开仓库、不要进发行包（已在 `MANIFEST.in` 中排除）。
> 正式发 PyPI 前建议轮换这个 TestPyPI token。

---

## 1. 一句话现状

REXP（Research Experiment Platform）已经从「单机脚本」演进成**服务端 / 客户端分离**的实验平台：
服务端（跑实验的 Windows 台式机）提供本地 CLI `lab` + HTTP API + 服务端原生 MCP；
客户端（MacBook / 其他机器）是独立轻量包 `rexp-client`，提供远程 CLI + 客户端 MCP。
Agent 可以全链路自动化：拉平台事实/Skill → 设计实验 → 上传 → 提交 → 监控 → 评测/分析 → 取结果。

当前阻塞点只有两个：**① 远程（UU 端口映射）下 `model add` 偶尔超时，未最终定位**；
**② 还没正式发到 PyPI（TestPyPI 已发布到 0.1.26）**。平台功能本身可用。

---

## 2. 仓库与关键路径（本机 → 新机器）

| 项 | 本机路径 | 新机器上注意 |
|---|---|---|
| 代码仓库 | `F:\Projects\codex\platform` | `git clone` 或整目录拷过去；**目前没有 git remote** |
| 平台根目录 `PLATFORM_ROOT` | `F:\Projects\llm-platform-root` | 新机器自己 `lab init --root <dir>`，不要沿用 |
| 服务端用户配置 | `C:\Users\wangs\.rexp\config.yaml` | 一机器一配置，新机器重新生成 |
| 客户端用户配置 | `C:\Users\wangs\.rexp\client.yaml` | 同上（可用 `REXP_CLIENT_CONFIG` 覆盖） |
| 平台运行状态库 | `<PLATFORM_ROOT>\.platform\state.db`（SQLite） | 运行数据，不必拷 |
| 模型 / 数据集 | `<PLATFORM_ROOT>\models_store`、`datasets_store` | 体积约 47GB，按需重下 |

仓库结构（**源码树与项目产物严格分离**，`research/`、`runs/` 只在 PLATFORM_ROOT 下）：

```text
platform/
  rexp/                  服务端包（import 名 rexp）
    core/                共享内核：paths / storage / state / schema
    server/              HTTP API、调度器、services、assets.py、envprobe.py、mcp
    cli/                 typer CLI（lab）+ 项目模板 templates/
    skills/              ← 由 tools/sync_skills.py 从 skills/ 同步的捆绑副本（勿手改）
  client/                独立客户端包 rexp_client（api.py / cli.py / config.py / mcp.py）
  skills/                Skill 源文件：platform-operations、experiment-authoring
  docs/                  使用说明书 / architecture / schemas / agent-mcp / publishing / roadmap / 环境问题记录
  tools/sync_skills.py   改完 skills/ 必须跑一次
  tests/                 20 个测试模块（unittest，共 48 个用例）
  .github/workflows/     ci.yml + publish.yml（打 tag 自动发布）
  HANDOFF.md             本文件
```

**没有 git remote**：要继续在另一台电脑开发，先 `git remote add origin ...` 推到 GitHub（或直接拷目录）。

---

## 3. 新机器需要准备的环境

### 3.1 开发平台本身（必须）

- **Python ≥ 3.10**（本机用 `D:\Python\python.exe` = **3.14.5**；conda base = 3.13.13，都能跑）
- 平台运行依赖（很少）：`PyYAML>=6.0`、`pydantic>=2.0`、`typer>=0.12`、`rich>=13.0`
- 构建/发布：`pip install build twine`
- 测试：标准库 `unittest` 即可（`pytest` 可选）

```bash
git clone <repo> && cd platform
pip install -e .          # 服务端（会自动拉 rexp-client）
pip install build twine
python -m unittest discover -s tests     # 48 项全绿（2026-10-01 实测 212s）
```

### 3.2 实验运行时环境（跑真实模型才需要）

- 本机用 conda 环境 **`llm-platform`**（`D:\conda\envs\llm-platform`，Python 3.13.14）：

  | 组件 | 版本 | 备注 |
  |---|---|---|
  | torch | 2.13.0+cu132 | CUDA 13.2，`torch.cuda.is_available()` = True |
  | transformers | **4.57.6（必须 4.x）** | 5.x 与 LLaDA 远程代码模型不兼容，详见 `docs/环境问题记录.md` |
  | GPU | RTX 5060 Ti 16GB ×1 | CPU 20 核 / 内存 15.7GB（**内存是瓶颈**）|

- 平台里把这个环境注册为节点实验环境：

  ```bash
  lab node env add default --conda-env llm-platform
  lab node env install-deps default --research   # 可选，只为补 numpy/accelerate 等
  ```

- 新机器要重建等价环境时，**先装 torch 对应的 CUDA 版本，再 `pip install "transformers>=4.46,<5"`**。

### 3.3 下载能力（模型 / 数据集）

- 服务端 Python 里装了 `modelscope`（1.39.1）与 `huggingface_hub`
- **默认下载源是 modelscope**（国内网络）；`--repo-id` 时默认 `source=modelscope`，`--path` 时 `source=local`
- 网络实测：`huggingface.co` 不通；`hf-mirror.com` 通；`modelscope.cn` 通（代码里已做 HF 镜像回退）

---

## 4. 当前版本号（三处必须一致）

| 文件 | 当前值 |
|---|---|
| `pyproject.toml` → `version` | **0.1.26** |
| `rexp/version.py` → `__version__` | **0.1.26** |
| `client/pyproject.toml` → `version` | **0.1.26** |

发版流程：同时改这三处 → 提交 → 构建 → 上传 → `git tag vX.Y.Z`。
（0.1.18 起，平台 `platform_version` 会在加载配置时自动对齐安装版本，不会再卡在 0.1.0。）

**本机安装状态（待对齐）**：`rexp-server` 已装 **0.1.26**，但 `rexp-client` 还停在 **0.1.23**，
服务端进程当前**没有在跑**（端口 9000 / host 0.0.0.0）。下一步应当重装 client 并 `lab server` 起来。

---

## 5. TestPyPI 发布配置（重点：照抄即可，不用重新配）

### 5.1 基本信息

| 项 | 值 |
|---|---|
| 仓库 | TestPyPI |
| 上传地址 | `https://test.pypi.org/legacy/` |
| 网页地址 | https://test.pypi.org/ |
| 安装索引 | `https://test.pypi.org/simple/` |
| 用户名 | `__token__` |
| 令牌 | `pypi-AgENdGVzdC5weXBpLm9yZwIkM2ZmNGNiNzMtNjMyMC00NDAwLWIzOTctNTllZTkzN2NjYThjAAIqWzMsIjY1NzFhN2JjLWY2NzEtNDFkYi05NTI3LTc3NmJlM2YyNjBhMyJdAAAGIEkZQ_MId0SzJqp095XYx_kaPOnbZQfqTftcpsPbao5W` |
| 发行名 | `rexp-server`（服务端）、`rexp-client`（客户端）；`rexp` 已被占用，import 名仍是 `rexp` |

### 5.2 推荐：写 `~/.pypirc`（一次配好，以后 `twine upload -r testpypi`）

Windows：`C:\Users\<你>\.pypirc`（本机当前**没有**这个文件，一直是靠环境变量上传的）

```ini
[distutils]
index-servers =
    testpypi
    pypi

[testpypi]
repository = https://test.pypi.org/legacy/
username = __token__
password = pypi-AgENdGVzdC5weXBpLm9yZwIkM2ZmNGNiNzMtNjMyMC00NDAwLWIzOTctNTllZTkzN2NjYThjAAIqWzMsIjY1NzFhN2JjLWY2NzEtNDFkYi05NTI3LTc3NmJlM2YyNjBhMyJdAAAGIEkZQ_MId0SzJqp095XYx_kaPOnbZQfqTftcpsPbao5W

[pypi]
username = __token__
password = <正式 PyPI 的令牌，还没申请>
```

### 5.3 用环境变量上传（不写 .pypirc 时，本机一直用这种）

```powershell
$env:TWINE_USERNAME = '__token__'
$env:TWINE_PASSWORD = 'pypi-AgENdGVzdC5weXBpLm9yZwIkM2ZmNGNiNzMtNjMyMC00NDAwLWIzOTctNTllZTkzN2NjYThjAAIqWzMsIjY1NzFhN2JjLWY2NzEtNDFkYi05NTI3LTc3NmJlM2YyNjBhMyJdAAAGIEkZQ_MId0SzJqp095XYx_kaPOnbZQfqTftcpsPbao5W'
$env:PYTHONIOENCODING = 'utf-8'
twine upload --repository-url https://test.pypi.org/legacy/ dist/rexp_server-X.Y.Z* client/dist/rexp_client-X.Y.Z*
```

### 5.4 构建 + 上传全流程（两个包一次做完）

```powershell
cd F:\Projects\codex\platform
# 先改三处版本号到同一个 X.Y.Z
Remove-Item -Recurse -Force dist, client\dist -ErrorAction SilentlyContinue
python -m build                    # 服务端 -> dist/
python -m build .\client           # 客户端 -> client/dist/
twine upload --repository-url https://test.pypi.org/legacy/ dist/* client/dist/*
```

### 5.5 用户侧安装（TestPyPI 验证用）

```bash
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ rexp-client
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ rexp-server
```

> 必须加 `--extra-index-url https://pypi.org/simple/`，否则 `mcp>=1.0` 等依赖在 TestPyPI 上找不到版本。
> `pip install rexp-server` 会自动带上 `rexp-client`（服务端依赖客户端）。

### 5.6 已完成的发布记录

- TestPyPI 上 `rexp-server` / `rexp-client` 均已上传到 **0.1.26**（历史 0.1.12~0.1.26 的构建物都还在 `dist/`、`client/dist/`）
- GitHub Actions 已就绪但**尚未启用**（还没有 GitHub 仓库）：
  - `.github/workflows/ci.yml`：push/PR 跑 `python -m unittest`
  - `.github/workflows/publish.yml`：打 tag 自动发版；需要仓库 Secrets `PYPI_TOKEN`、`TEST_PYPI_TOKEN`

---

## 6. 功能现状（0.1.18 → 0.1.26 做了什么）

1. **平台版本自动同步**（0.1.18）
2. **模型 / 数据集资产注册表**（`rexp/server/assets.py`）：`models_store/<name>/asset.yaml`、`datasets_store/<name>/asset.yaml`
   - 命令全部**嵌套**：`lab model list|show|add|update|remove`、`lab dataset ...`（早期扁平的 `model-list` 已删除）
   - 客户端同形：`rexp-client model|dataset ...` / `lab client model|dataset ...`
   - HTTP：`GET/POST /api/v1/models`、`/api/v1/models/<name>`、`.../update`、`.../remove`（datasets 同理）
   - MCP：客户端与服务端各 10 个工具（models/get_model/add_model/update_model/remove_model + datasets 四个）
3. **异步下载 + 进度可见**：`add --repo-id` 立即返回 `status=downloading`，后台线程下载；
   manifest 里写 `download.downloaded_bytes / message / error`，成功后 `status=ready`；
   120 秒无进度自动判 `failed`；manifest 原子写；服务端启动时清理遗留的 `downloading`
4. **默认下载源 modelscope**
5. **数据集下载修复**（0.1.26）：`_download` 传 `repo_type="dataset"`，之前走模型接口导致 404
6. **远程超时优化**：
   - 环境探测改为后台刷新（`rexp/server/envprobe.py`），不再阻塞请求
   - HTTP/1.1 keep-alive + 客户端长连接复用（`client/rexp_client/api.py` 用 http.client 连接池，MCP 缓存单个 PlatformClient）
   - 请求 socket 600s 兜底超时；客户端 add 超时给提示；服务端日志带每请求耗时 `[...ms]`

---

## 7. 平台数据现状（`F:\Projects\llm-platform-root`）

**模型（全部 `status: ready`）**

| 名称 | repo_id | 体积 |
|---|---|---|
| LLaDA-8B-Base | GSAI-ML/LLaDA-8B-Base | 16.0 GB |
| LLaDA-8B-Instruct | GSAI-ML/LLaDA-8B-Instruct | 16.0 GB |
| Dream-v0-Base-7B | Dream-org/Dream-v0-Base-7B | 15.2 GB |
| Dream-v0-Instruct-7B | Dream-org/Dream-v0-Instruct-7B | 15.2 GB |

**数据集**：`gsm8k`（`modelscope/gsm8k`，4 个文件，ready）

**实验**：`research/` 下 10 个项目（kv_temporal_locality、refresh_competition、vector_refresh_full/readout、
all_source_signals、attention_lifecycle_probe、dual_history_refresh、commit_signal_fit/validation、
continuous_delete_oracle、d2_vector12_profile、fast_dllm_attention_refresh）；
`runs/` 已跑到 **run_032**（最近 run_032 `d2_vector12_profile/feasibility_20260918_exports` = COMPLETED）。

**服务端 / 客户端配置现值**

```yaml
# C:\Users\wangs\.rexp\config.yaml  （服务端）
platform_root: F:\Projects\llm-platform-root
node_id: WSH-DESKTOP
server:
  host: 0.0.0.0     # 必须 0.0.0.0 才能被局域网 / UU 映射访问（127.0.0.1 出不了网卡）
  port: 9000

# C:\Users\wangs\.rexp\client.yaml （客户端）
server_url: http://127.0.0.1:9000
```

本机（服务端机器）Codex 的 MCP 配置：`C:\Users\wangs\.codex\config.toml`

```toml
[mcp_servers.rexp]
command = 'D:\Python\Scripts\lab.exe'   # 服务端机器用「服务端原生 MCP」= lab mcp
args = ["mcp"]
startup_timeout_sec = 60
```

---

## 8. 待办 / 下一步

- [ ] **1. 对齐本机安装**：重装 `rexp-client` 到 0.1.26，然后启动服务端
      （LLaDA-8B-Instruct 已下载完成，不再需要等；升级前先 `lab stop`）
- [ ] **2. LAN 对照测试**：远程客户端直连服务端 WLAN IP 的 9000 端口
      （2026-10-01 本机 WLAN IP = `10.241.102.237`；DHCP 地址，换网络会变，
      用 `Get-NetIPAddress -AddressFamily IPv4` 查；`172.20.80.1`/`169.254.*` 是虚拟网卡不算），连续快速请求看 `ping/info/models` 是否还超时
      → 稳定说明是 **UU 远程端口映射**的问题，而不是平台
- [ ] **3. 远程客户端升到 0.1.26 后复测 MCP 全链路**：models/datasets 工具、`add_model` 不再超时
- [ ] **4. 正式发 PyPI**：建 GitHub 仓库 → push → 配 `PYPI_TOKEN` secret → 打 tag
- [ ] **5. 小模型 idea 验证**：用户想要更小的 DLM 做快速验证（上次没找到 `llada3b`，
      可再找 LLaDA-3B 的确切 model id，或换 Dream 小杯/其他小 DLM）
- [ ] **6. 从另一台电脑跑完整闭环**：设计实验 → 上传 → 提交 → 评测 → 取结果
- [ ] **7. 建议顺手修**：`tests/` 里 subprocess 调用显式指定 `encoding="utf-8", errors="replace"`，
      否则在 `PYTHONIOENCODING=utf-8` 的控制台里跑会出现 3 个 `r.stdout is None` 的假失败
      （根因：父进程按 GBK 解子进程 UTF-8 输出）

---

## 9. 常用命令速查

**服务端（本机 / 跑实验的机器）**

```bash
lab init --root <dir> [--host 0.0.0.0] [--port 9000]   # 初始化
lab doctor                                             # 环境/GPU/依赖自检
lab start                                              # 前台启动调度器（Ctrl+C 优雅停止）
lab stop                                               # 优雅停止
lab status                                             # 平台 / 节点 / 队列 / run 概览
lab server set-port 9000 | set-host 0.0.0.0            # 改监听（也可改 ~/.rexp/config.yaml）
lab node env add default --conda-env llm-platform      # 注册实验环境
lab node info                                         # 节点硬件
lab node env list                                     # 已注册实验环境
lab node schedule-set --latest-run-time 23:00          # 调度窗口（宿舍断电前必须跑完）
lab model list | show <n> | add <n> --source modelscope --repo-id <id> | remove <n>
lab dataset list | add <n> --source modelscope --repo-id <id>
lab project create <name> --version v1 --domain dlm    # 从模板建项目
lab submit <project> <version> --config <yaml>
lab run show <run_id> | retry <run_id> | cancel <run_id>
lab eval <run_id> | analyze <run_id>
lab platform info --json                               # 给 Agent 用的稳定事实 JSON
lab mcp                                                # 服务端原生 MCP（stdio）
lab version
```

**客户端（MacBook / 远程 Agent 机器）**

```bash
pip install rexp-client
rexp-client config set --url http://<服务端IP>:<端口>   # 换服务端只改这里
rexp-client ping | info | skills | node | envs | doctor
rexp-client model list | add <n> --source modelscope --repo-id <id>
rexp-client dataset list | add ...
rexp-client project-create ... | upload ... | submit ...
rexp-client runs | run <run_id> | queue | metrics <run_id> | analysis <run_id>
rexp-client mcp                                        # 客户端 MCP（stdio）
```

**MCP 注册（通用 stdio 写法：名字 + command + args）**

```bash
# 远端客户端机器：远程调用服务端
codex mcp add rexp -- rexp-client mcp
# 服务端机器：本地直连平台
codex mcp add rexp -- lab mcp
```

Claude Desktop / Cursor 等：JSON 里写 `{"rexp": {"command": "rexp-client", "args": ["mcp"]}}`。
详细说明见 `docs/agent-mcp.md`（含常见坑，不是外链跳转）。

**构建 / 测试 / 发布**

```powershell
python -m unittest discover -s tests        # 48 项，约 3.5 分钟（不要设 PYTHONIOENCODING=utf-8）
python tools/sync_skills.py                 # 改过 skills/ 后必跑，否则 tests/test_skills_bundled.py 会红
python -m build ; python -m build .\client
twine upload --repository-url https://test.pypi.org/legacy/ dist/* client/dist/*
```

---

## 10. 已知坑与约定

1. **`AGENTS.md` 的同步纪律**：改 CLI/行为 → 更新 `skills/platform-operations/SKILL.md` + `docs/使用说明书.md`；
   改实验编写约定 → 更新 `skills/experiment-authoring/SKILL.md`；改架构/Schema → 更新 `docs/architecture.md` + `docs/schemas.md`；
   改功能 → 补 `tests/` 并保证全绿。改完 skill 记得 `python tools/sync_skills.py`。
2. **只允许在 PLATFORM_ROOT 里产生产物**：`runs/`、`models_store/`、`datasets_store/`；
   不要乱看/乱用用户本机其它目录下的模型（用户明确要求「不要乱拉屎」）。
3. **服务端必须绑 `0.0.0.0`**：绑 127.0.0.1 时局域网和 UU 映射都进不来。
4. **UU 远程只支持 TCP 端口映射**：HTTP API 是 TCP，OK；映射时注意客户端侧端口与映射端口不要撞车。
5. **Windows 控制台是 GBK**：中文在部分工具里显示乱码属正常，文件内容本身是对的；
   但**跑测试时不要设 `PYTHONIOENCODING=utf-8`**（会让 3 个用例假失败）。
6. **transformers 必须 4.x**（本机 4.57.6）；升到 5.x 会让 LLaDA 远程代码模型加载失败，
   排查记录见 `docs/环境问题记录.md`。
7. **内存只有 15.7GB**：8B bf16 加载/前向容易触发 Windows 提交额度 1455；小模型做 idea 验证更稳。
8. **下载中不要重启服务端**：重启会把 `downloading` 的资产标记为 `failed`。
9. 平台是**离线优先**的：不自动管理 SSH/GPU、不自动开机跑实验。

---

## 11. 接手第一步（给新电脑上的 Codex 的建议开场）

> 读 `AGENTS.md` 和 `HANDOFF.md`，然后按第 8 节的待办继续：
> 先把服务端和客户端都升到 0.1.26、启动服务端，再做 LAN 对照测试；
> 任何 CLI 行为改动都要同步 `skills/` + `docs/` 并跑通 `python -m unittest discover -s tests`。
