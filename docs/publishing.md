# 发布与安装（SSH MCP 分支）

本分支只发布 `rexp-server`。它提供被控端 `lab` 命令、调度器和本机原生 MCP；控制端由 Handfree SSH MCP 提供，不再发布 `rexp-client`。

## 本地构建

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
```

发行包应包含 `rexp/skills/`、`rexp/docs/` 和项目模板，不包含 `HANDOFF.md`、个人提示词、令牌或实验数据。修改说明书或 Skills 后先运行 `python tools/sync_skills.py`。

## 安装

```bash
python -m pip install rexp-server
lab init --root /绝对路径/平台根目录 --yes
```

`pip install` 在所选 Python 环境注册全局 `lab` 命令。平台根目录由用户用 `lab init --root` 指定，也可由 `PLATFORM_ROOT` 在单次命令中覆盖；被控端实验环境用 `lab node env add` 登记。控制端在 Handfree 配置中填写对应的 `platformRoot` 和 `labPath`，传输遵守 Handfree 的 SSH/SFTP 路径策略。

`lab mcp` 需要 `mcp>=1.0,<2`，已由服务端包直接依赖。SSH MCP 流程用 `lab start` 启动调度器。

## 自动发布

GitHub Actions 的 `publish.yml` 构建并发布一个服务端包。手动运行 workflow 时选择 TestPyPI 或正式 PyPI；打 `v*` 标签时发布到正式 PyPI。服务端版本在根目录 `pyproject.toml` 与 `rexp/version.py` 同步更新。发布前运行 `python -m unittest discover -s tests`，并在 Linux 上验证安装包命令与实验环境。

## 0.1.56

增加按版本获取 skill 的 CLI 和原生 MCP 入口、结构化状态/队列/详情/日志、环境修改保护、断点恢复说明与英文 CLI 提示；移除未使用的 project create --domain。保持 rexp-server 项目名与既有 runs JSON。

## 0.1.57

修正两份随包 skill、Agent 接入指南及说明书中遗留的专用插件说明，统一为通用 plugin-* 工具和 connections 路径配置；明确 SFTP 前由调用者核对平台根目录。CLI 行为与 0.1.56 相同。

## 0.1.63

新增可选 Ray Tune 原生参数搜索、逐 trial 统一资源分配和动态让位策略；一次搜索仅一条 run，
详情提供指标排序与 Pareto 候选。支持不限 trial 数量、可选 GPU 亲和性及轻量 Web 查询。
旧的项目自定义控制器继续沿用普通 Experiment 接口，不自动转换为原生搜索。
升级时停止调度器，保留原根目录与 checkpoint；升级本身不启动或恢复实验。

## 0.1.65

新增单实验 `run pause --json`，通过协作检查点暂停，不关闭调度器；`run resume` 支持 JSON，
`run show --json` 返回管理能力和有效调度器状态，供网页展示暂停/继续/取消/清理。
参数尝试详情补充提交时间、样本进度与预计总数，兼容历史快照；新模板上报 samples_completed。
沿用 rexp-server 包名与原数据根目录。升级前确认没有运行中任务并停止调度器；升级本身不启动调度器，
防止启动恢复机制自动续跑用户已暂停的实验。
