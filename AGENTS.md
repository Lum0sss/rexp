# REXP 仓库开发约定

本仓库是 **Research Experiment Platform (REXP)** 的代码仓库（Python 包 `rexp`，CLI 为 `python -m rexp` / `rexp`）。

## 迭代时必须同步更新

任何涉及以下内容的改动，必须**同一次提交内**同步更新对应文档，否则视为未完成：

- CLI 命令/参数/行为变化 → 更新 [skills/platform-operations/SKILL.md](skills/platform-operations/SKILL.md) 与 [docs/使用说明书.md](docs/使用说明书.md)
- 实验编写约定（Experiment API / 目录规范 / config schema）变化 → 更新 [skills/experiment-authoring/SKILL.md](skills/experiment-authoring/SKILL.md)
- 架构/Schema 变化 → 更新 [docs/architecture.md](docs/architecture.md) 与 [docs/schemas.md](docs/schemas.md)
- 新增/修改功能 → 补充或修改 [tests/](tests/) 中的用例，并保证 `python -m unittest discover -s tests` 全绿

## 基本约束

- 平台离线优先；不自动管理实验室 SSH/GPU；默认不注册开机运行；用户明确开启调度器自启动后，按配置启动并仅恢复因节点/调度器中断的实验。
- 所有运行产物只进 `PLATFORM_ROOT/runs/...`，禁止写入代码仓库或 research/ 项目目录。
- 平台核心不得绑定具体模型/研究方向（LLaDA/Dream 只是 Model Adapter）。
- 新能力优先放在项目内扩展或独立适配器；确需改 Core 时按上述文档同步规则执行。
- Hub / Node / 用户端三端解耦：`/api/v1` 接口保持向后兼容（只增不减、缺省兜底），确保 Hub 频繁迭代时不破坏旧版 Node 与旧版用户 Skill/MCP。

## 发布与远程验收

- 远程服务器同时承担用户实际使用与标准安装流程验收；开发测试应先在本地完成。
- 更新远程平台时，先发布新版本到正式 PyPI，再用该平台运行环境的 Python 执行 `-m pip install --upgrade rexprun`（可固定已发布版本）。
- 禁止通过 SSH/SFTP 上传源码、wheel、sdist 更新远程平台；禁止直接覆盖服务器已安装包中的文件，也不得把远程主机作为未发布代码的测试环境。
- 有运行中实验时，按用户指示通过 checkpoint 安全暂停，更新验证后恢复；保留原本就暂停的实验状态。

