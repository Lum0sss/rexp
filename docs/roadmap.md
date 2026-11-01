# 开发路线图（v0.1）

## 2026-10-16：通用插件接入改造

用户已结束实验并授权实施。实际接口、兼容安排和测试记录集中见
[改进清单](platform-improvement-plan.md)。CLI skill 与共享查询接口已实现；
插件使用 SSH 执行 CLI，platform 同时保留原生 MCP。P3 规模相关功能仍待讨论。

### 已确认的边界与偏好

- platform 保持通用性，保留 CLI 与原生 MCP 两种入口。通过 SSH MCP 操作时沿用
  SSH 执行 CLI；其他接入方可使用原生 MCP，不因当前 SSH 接入而删除它。
- 新增 `rexp skills list/show` CLI 入口。与原生 MCP 的 `skills`
  工具共用读取逻辑和同一份随包发布的 skill，不分别维护内容；获取实际安装版本
  对应的说明。CLI 和 MCP 已共用服务层读取。
- CLI 帮助、参数解释和程序生成的提示统一使用英文；实验描述等用户内容不因此翻译，
  Agent 的 skill 和默认中文实验描述沿用现有约定。
- 不预设 SSH MCP 必须改用远端 `rexp mcp`。当前插件使用 SSH CLI，文件走 SFTP。

### 改进清单

完整核查、接口覆盖矩阵、优先级、参数取舍及已有功能见
[REXP 改进清单与接口核查](platform-improvement-plan.md)。后续集中维护该清单，
不在路线图重复维护各项细节。原始候选清单与本轮完成范围在该文档分开记录。

---

按提示词第四十五节顺序实现，标记 Future 的接口只预留不实现。

## 已完成（v0.1）

- [x] 环境检查（doctor）、GPU/节点检测
- [x] 平台根目录交互式初始化（PLATFORM_ROOT）
- [x] Path Manager / Storage Manager，禁止业务代码拼绝对路径
- [x] Node 模型 + 硬件探测 + schedule（latest_run_time / 自动暂停）
- [x] 节点实验环境管理（conda env / 显式 python，实验可指定 environment）
- [x] Queue + 调度器（target_node / 资源检查 / 调度窗口）
- [x] 手动 start / stop；异常关闭恢复（RECOVERABLE）
- [x] Checkpoint / Resume（原子写、校验和、manifest、断电续跑）
- [x] Run 与 Research Project 分离；失败 retry 建新 run
- [x] Model / Dataset / Evaluation 适配器与项目内脚本
- [x] Git provenance（platform_git_commit / config snapshot / environment）
- [x] Experiment Authoring Skill（skills/experiment-authoring/SKILL.md）
- [x] 平台事实接口 `rexp platform info --json`（稳定 schema；Handfree 插件据此核对根目录）
- [x] 服务端代码分层：`rexp/server`、`rexp/core`（共享）
- [x] 服务层 `rexp.server.services`（CLI 与本机 MCP 共用）
- [x] SSH MCP 分支移除旧 HTTP 监听命令及其 host/port 配置
- [x] 服务端原生 MCP（`rexp mcp`）；Handfree SSH MCP 插件承担跨主机控制和文件传输
- [x] Toy Experiment 模板 + DLM KV Staleness Demo 模板
- [x] 测试：submit / queue / start / run / checkpoint / kill / recover / resume / stop /
      restart / schedule block / auto pause / retry / target_node / resource mismatch /
      artifact / evaluation / analysis / offline / provenance / v1v2 共存 / 多 run 共存 /
      failed run 不覆盖 / 产物不污染项目目录

## 下一阶段（v0.2，待用户确认）

- [ ] 扩充 Handfree REXP 插件的服务端命令覆盖面与多主机端到端测试
- [ ] 多主机按 SSH `connectionName` 选择，保持各主机平台根目录独立
- [ ] 多 Node（每 Node 独立实例，仓库间同步解耦）
- [ ] LLaDA / Dream 真实权重接入与 KV 分析 demo 完整跑通（需要 CUDA 环境）
- [ ] 可选存储后端（NAS / SSH / 远程同步，失败不影响实验）
- [ ] 未来：搜索/过滤/统计 domain，UI

## 明确不做（第一版）

Kubernetes / Ray / Airflow / Kafka / Redis / 复杂微服务 / 复杂 Web UI / 分布式数据库 /
自动 SSH 管理实验室 GPU / 开机自动运行实验。
