# 开发路线图（v0.1）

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
- [x] Model / Dataset / Evaluation / Plugin 接口与注册表
- [x] Git provenance（platform_git_commit / config snapshot / environment）
- [x] Experiment Authoring Skill（skills/experiment-authoring/SKILL.md）
- [x] 平台事实接口 `lab platform info --json`（稳定 schema；Handfree 插件据此核对根目录）
- [x] 服务端代码分层：`rexp/server`、`rexp/core`（共享）
- [x] 服务层 `rexp.server.services`（CLI 与 API 共用）
- [x] 可选 HTTP API `rexp.server.api` + `lab server`
- [x] 服务端 host/port 可配置（`lab init --port` / `lab server set-port|set-host`）
- [x] 服务端 API 覆盖全部 CLI 操作（项目/上传/提交/控制/评测/分析/结果/配置/Skill）
- [x] 服务端原生 MCP（`lab mcp`）；Handfree SSH MCP 插件承担跨主机控制和文件传输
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
- [ ] Storage 插件（NAS / SSH / 远程同步，失败不影响实验）
- [ ] 未来：搜索/过滤/统计 domain，UI

## 明确不做（第一版）

Kubernetes / Ray / Airflow / Kafka / Redis / 复杂微服务 / 复杂 Web UI / 分布式数据库 /
自动 SSH 管理实验室 GPU / 开机自动运行实验。
