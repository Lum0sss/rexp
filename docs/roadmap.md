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
- [x] Toy Experiment 模板 + DLM KV Staleness Demo 模板
- [x] 测试：submit / queue / start / run / checkpoint / kill / recover / resume / stop /
      restart / schedule block / auto pause / retry / target_node / resource mismatch /
      artifact / evaluation / analysis / offline / provenance / v1v2 共存 / 多 run 共存 /
      failed run 不覆盖 / 产物不污染项目目录

## 下一阶段（v0.2，待用户确认）

- [ ] MacBook Controller / Remote API（Application Service 已按此分层，CLI 不直连底层）
- [ ] 客户端/服务端模式：`lab platform info` 同一 JSON schema 改由服务端提供，
      客户端代理给 Agent 获取平台事实
- [ ] 多 Node（每 Node 独立实例，仓库间同步解耦）
- [ ] LLaDA / Dream 真实权重接入与 KV 分析 demo 完整跑通（需要 CUDA 环境）
- [ ] Storage 插件（NAS / SSH / 远程同步，失败不影响实验）
- [ ] 未来：搜索/过滤/统计 domain，UI

## 明确不做（第一版）

Kubernetes / Ray / Airflow / Kafka / Redis / 复杂微服务 / 复杂 Web UI / 分布式数据库 /
自动 SSH 管理实验室 GPU / 开机自动运行实验。

