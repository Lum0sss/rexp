# 发布与安装（SSH MCP 分支）

本分支只发布 `rexprun`。它提供被控端 `rexp` 命令、调度器和本机原生 MCP；控制端由 Handfree SSH MCP 提供，不再发布 `rexp-client`。

## 本地构建

```bash
python -m pip install build twine
python -m build --outdir dist/rexprun
python -m twine check dist/rexprun/*
```

发行包应包含 `rexp/skills/`、`rexp/docs/` 和项目模板，不包含 `HANDOFF.md`、个人提示词、令牌或实验数据。修改说明书或 Skills 后先运行 `python tools/sync_skills.py`。

## 安装

```bash
python -m pip install rexprun
rexp init --root /绝对路径/平台根目录 --yes
```

`pip install` 在所选 Python 环境注册全局 `rexp` 命令。平台根目录由用户用 `rexp init --root` 指定，也可由 `PLATFORM_ROOT` 在单次命令中覆盖；被控端实验环境用 `rexp node env add` 登记。控制端在 Handfree 配置中填写对应的 `platformRoot` 和 `rexpPath`，传输遵守 Handfree 的 SSH/SFTP 路径策略。

`rexp mcp` 需要 `mcp>=1.0,<2`，已由服务端包直接依赖。SSH MCP 流程用 `rexp start` 启动调度器。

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

## 0.1.66

全局指令统一为 `rexp`，源码入口为 `python -m rexp`，不再安装旧入口。
发行包名改为 rexprun，Python 导入名仍为 rexp；Linux/macOS 程序为 bin/rexp，Windows 为 Scripts/rexp.exe。
Handfree registry/清单同步使用 rexpPath；Web 仍通过 plugin-run 传递子命令数组。
先升级 worker，再将对应连接的 rexpPath 指向新程序，保留 platformRoot/platformPython。
本次改名不会迁移数据目录或恢复已暂停的实验。用户自行创建的旧启动脚本须单独核对，
不能只改 pip 入口后让 SSH 插件继续指向旧脚本。正式 PyPI 发布是独立步骤。


### 正式发行包名

正式包名为 `rexprun`，产品名为 REXP（Research Experiment Platform）；全局命令与 Python
模块名均为 `rexp`。原 TestPyPI 的 `rexp-server` 不再作为正式安装目标。REXP 插件的 source、
install/update 均指向 PyPI 上的 rexprun；插件 id、rexpPath、platformRoot 和 Web API 不变。
构建应使用独立输出目录，避免把旧 rexp-server 产物和新 rexprun 混在一起发布。
首次发布后才可通过索引安装；本地改名与构建不等于已发布。

旧环境迁移前先停止实验与调度器、下载并检查新包，然后卸载 rexp-server 再安装 rexprun，
避免两个发行包覆盖同一 rexp 模块。先安装新包再卸载旧包会误删共享文件，应避免。
保留原根目录与 ~/.rexp 配置，不重新执行 init；迁移后用 rexp version / doctor 核对。


0.2.0 的 PyPI 摘要描述通用实验调度、隔离环境、checkpoint 恢复及 GPU/NPU Ray Tune 搜索。
README 直接用于 PyPI 长描述，不使用本地相对文档超链接；Handfree SSH MCP 使用用户指定的 GitHub 链接。

## 0.2.1

已发布至正式 PyPI：https://pypi.org/project/rexprun/0.2.1/ 。wheel 与源码包的远端 SHA256 均与本地构建一致。wheel SHA256：`919a3ddc9840bfde7818e9dcbdd1a9a67fa2796ee58528d633d307e7bb04ba4d`。

修复隔离安装的全局命令登记、非登录 SSH 的 CANN 运行环境、探测失败诊断、取消状态与结束时间、自动评测收尾、日志时区及 Tune 示例。225 项平台测试通过（4 项跳过），昇腾真卡执行与运行中取消验收通过。本次发布未更新 2080Ti 主机。

## 0.2.2

已发布至正式 PyPI：https://pypi.org/project/rexprun/0.2.2/ 。wheel 和 sdist 的远端 SHA256 与本地一致；wheel SHA256：`9805e711650f2f54ec09cc46e55748c898a4501c8488a36171ae9f1bd14e9c47`。

首次安装引导完整列出 uv、Conda、venv；明确离线 wheelhouse 与 uv 种子包要求。环境创建/安装增加步骤输出，pip/uv 默认请求超时 15 秒、重试一次，保留用户显式环境设置。超时提供检查既有环境与离线重试指引，既有根目录、实验与科研依赖保留。安装验收覆盖网页 910B3 单芯片格式，支持资源监控独立于 REXP 安装。227 项平台测试通过（4 项跳过）。本轮不更新 2080Ti。
