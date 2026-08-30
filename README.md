# Research Experiment Platform (REXP)

服务于个人科研的、可恢复、可复现、可扩展的实验平台（offline-first，第一版单节点）。
不是 DLM 专用平台：核心抽象是 Research Project → Experiment → Run → Artifact → Evaluation → Analysis。

## 安装

```bash
# 完整平台（服务端 + 本地 CLI + 客户端 + MCP）：自动带上 rexp-client
pip install rexp-server

# 仅远程客户端 + MCP（MacBook / Agent，轻量）：
pip install rexp-client
```

所有路径与配置均由用户指定（根目录/服务端端口/客户端地址/实验环境），无写死信息；
详见 [发布与安装](docs/publishing.md)。

## 快速开始

```bash
# 0. 运行 lab.py 的解释器需要平台核心依赖（pyyaml/pydantic/typer/rich）。
#    用哪个环境跑平台，就先在那个环境执行下面这行（实验仍可指定其他环境运行）：
python -m pip install pyyaml pydantic typer rich

# 1. 初始化平台根目录（根目录可随时更换，模型/数据都放这里）
python lab.py init --root D:\ResearchPlatform

# 2. 配置实验环境（例如把默认实验环境指向 llm-platform）
python lab.py node env add default --conda-env llm-platform
python lab.py node env list
python lab.py node env install-deps default --research   # 给该环境补齐平台/科研依赖

# 3. 创建研究项目（模板自带一个可跑的 toy experiment）
python lab.py project create kv_temporal_locality --version v1 --domain dlm

# 4. 提交实验
python lab.py submit kv_temporal_locality v1 --config D:\ResearchPlatform\research\kv_temporal_locality\v1\configs\smoke.yaml

# 5. 启动平台（前台运行；另一终端可随时查看状态）
python lab.py start

# 其他终端：
python lab.py status
python lab.py queue
python lab.py runs
python lab.py run show <run_id>
python lab.py run resume <run_id>
python lab.py run retry <run_id>
python lab.py run eval <run_id>
python lab.py run analyze <run_id>
python lab.py stop
```

## 关键设计

- **PLATFORM_ROOT**：所有数据（research / runs / models_store / datasets_store / cache / tmp）都由根目录派生，
  优先级：CLI `--root` > 环境变量 `PLATFORM_ROOT` > 配置文件。首次 `lab init` 交互式选择。
- **Node 与实验环境**：每个节点可配置多个 Python/conda 环境；实验通过 `environment:` 字段选择，
  缺省使用 `default` 环境（未配置时用平台自身 Python）。provenance 会记录实际使用的解释器。
- **状态机**：平台 OFF / IDLE / RUNNING / STOPPING / SCHEDULE_BLOCKED / ERROR；
  实验 PENDING / WAITING_FOR_NODE / WAITING_FOR_RESOURCE / WAITING_FOR_SCHEDULE / RUNNING /
  PAUSING / PAUSED / RECOVERABLE / COMPLETED / FAILED / CANCELLED。
- **调度**：尊重 `target_node`，默认不迁移；检查资源（GPU/显存/CPU/内存）与环境 CUDA 能力；
  支持 `latest_run_time`（如 23:00）与到点自动优雅暂停。
- **可恢复**：checkpoint 原子写入 + 校验和 + manifest；断电后重启自动标记 RECOVERABLE，可续跑。
- **不污染**：所有运行产物进入 `runs/<project>/<version>/<run_id>/`，禁止写入 research/ 或仓库根目录。

服务端一键部署：`python lab.py server`（调度器 + HTTP API，`/api/v1/*`）；客户端见 `rexp.client`。

文档：[使用说明书](docs/使用说明书.md) · [架构设计](docs/architecture.md) · [Schema 说明](docs/schemas.md) · [开发计划](docs/roadmap.md)

Agent 用：[平台操作 Skill](skills/platform-operations/SKILL.md) · [实验编写 Skill](skills/experiment-authoring/SKILL.md)

