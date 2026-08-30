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
- [x] 平台事实接口 `lab platform info --json`（稳定 schema；未来客户端/服务端复用同一接口）
- [x] 服务端/客户端代码分层：`rexp/server`、`rexp/client`、`rexp/core`（共享）
- [x] 服务层 `rexp.server.services`（CLI 与 API 共用）
- [x] 预留 HTTP API `rexp.server.api` + 客户端库 `rexp.client.api` + `lab server`
- [x] 服务端 host/port 可配置（`lab init --port` / `lab server set-port|set-host`）与
      客户端连接地址可配置（`lab client config set` / `ping` / `info`）
- [x] 服务端 API 覆盖全部 CLI 操作（项目/上传/提交/控制/评测/分析/结果/配置/Skill）
- [x] 客户端 MCP Server（`lab client mcp`）：Agent 全链路自动化（拉取 facts/skills → 设计 → 上传 → 提交 → 监控 → 取结果）
- [x] 独立轻量客户端包 `client/`（rexp-client）：MacBook 等只装客户端，`pip install rexp-client`
- [x] Toy Experiment 模板 + DLM KV Staleness Demo 模板
- [x] 测试：submit / queue / start / run / checkpoint / kill / recover / resume / stop /
      restart / schedule block / auto pause / retry / target_node / resource mismatch /
      artifact / evaluation / analysis / offline / provenance / v1v2 共存 / 多 run 共存 /
      failed run 不覆盖 / 产物不污染项目目录

## 下一阶段（v0.2，待用户确认）

- [ ] MacBook Controller / 真正多节点客户端：复用 `rexp.client` 与 `/api/v1/*`，
      把本地 CLI 命令映射为远程调用（服务端已具备 HTTP API 骨架）
- [ ] 客户端/服务端模式下，`lab platform info` 同一 JSON schema 由服务端提供
- [ ] 多 Node（每 Node 独立实例，仓库间同步解耦）
- [ ] LLaDA / Dream 真实权重接入与 KV 分析 demo 完整跑通（需要 CUDA 环境）
- [ ] Storage 插件（NAS / SSH / 远程同步，失败不影响实验）
- [ ] 未来：搜索/过滤/统计 domain，UI

## 明确不做（第一版）

Kubernetes / Ray / Airflow / Kafka / Redis / 复杂微服务 / 复杂 Web UI / 分布式数据库 /
自动 SSH 管理实验室 GPU / 开机自动运行实验。

