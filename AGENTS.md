# REXP 仓库开发约定（Merged GPU-Hub + REXP）

本仓库（`Lum0sss/rexp`）是合并 `gpu-hub` 与 `rexp` 后的唯一上游仓库，目标形态为：**统一前端（`web/`，GPU-Hub v2 React + Tailwind v4 + Motion）+ Python 后端（`rexp/`）+ Slurm 26.11 统一底层调度 + 云算力 Provider**。

## 强制开发流程与设计规范

所有迭代必须严格遵循 **`Arc-s-Skills`**（上游：`https://git.zoterosync.top/cyk/Arc-s-Skills`）中的两套核心技能：

1. **`dev-workflow`**：
   - 先调研已有代码/上游机制再设计；能复用绝不重复造轮子；先查清根因再一次修对；
   - **全部测试与构建 CI 化**：严禁在本地开发机跑前端编译（`vite build` / `tsc`）或 C/C++ 大型编译，所有测试、前端构建、Playwright 截图回归与 Slurm `.deb` 打包均在 GitHub Actions CI 执行并复用一切可用缓存；
   - **CI 并行持续修复**：使用按提交粒度的并发组（`concurrency: workflow-ref-sha`），盯具体 job，发现失败立刻修复并只重跑失败项，最终以同一提交全绿 + 复跑通过作为验收门禁。
2. **`ui-design`**：
   - 任何前端 UI 改动必须先参考成熟产品截图、按位置选图形、最后选组件；
   - 严守零空闲浏览器 GPU 消耗红线（禁止常驻 `backdrop-filter`、禁止 `background-attachment: fixed`、禁止无限脉冲动画、实时数值仅用 CSS `transform` + `React.memo`，弹簧动效仅用于交互瞬间）；
   - 每次 UI 改动必须审阅 CI 产出的桌面端（1440px）、抽屉与移动端（390px）真实截图，逐条对照 `anti-patterns.md`。

## 公开仓库安全红线

- **严禁提交任何私有数据**：私网 IP（`10.x` / `192.168.x`）、真实内网用户名、SSH 配置与密钥、Token/密码、服务器拓扑细节、`journal.md`、`WORKLIST.md`、`.local-notes/` 一律不得进入 Git 历史。
- 运维笔记与机器清单仅存放于已被 `.gitignore` 忽略的本地文件（`journal.md`、`WORKLIST.md`、`.local-notes/`）。

## 迭代时必须同步更新

任何涉及以下内容的改动，必须**同一次提交内**同步更新对应文档，否则视为未完成：

- CLI 命令/参数/行为变化 → 更新 [skills/platform-operations/SKILL.md](skills/platform-operations/SKILL.md) 与 [docs/使用说明书.md](docs/使用说明书.md)
- 实验编写约定（Experiment API / 目录规范 / config schema）变化 → 更新 [skills/experiment-authoring/SKILL.md](skills/experiment-authoring/SKILL.md)
- 架构/Schema 变化 → 更新 [docs/architecture.md](docs/architecture.md) 与 [docs/schemas.md](docs/schemas.md)
- 新增/修改功能 → 补充或修改 [tests/](tests/) 用例（前端改动同步更新 `tools/ui_smoke.cjs` 截图回归断言），并确保 GitHub Actions CI 全绿

## 基本约束

- 所有运行产物只进 `PLATFORM_ROOT/runs/...`，禁止写入代码仓库或 research/ 项目目录。
- 平台核心不得绑定具体模型/研究方向。
- Hub / Node / 用户端三端解耦：`/api/v1` 接口保持向后兼容（只增不减、缺省兜底）。
- 传统单文件内联前端（`tools/webui` 与旧 `rexp/hub/web/index.html`）已废弃，历史快照保留于 `pre-gpuhub-merge` 与 `legacy-webui` 分支；所有新前端开发统一在 `web/` 进行。
