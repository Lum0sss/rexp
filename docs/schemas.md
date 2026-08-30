# Schema 说明（v0.1）

## 平台配置 configs/platform.yaml

```yaml
platform_root: D:\ResearchPlatform
node_id: dorm-5060ti
timezone: Asia/Shanghai
poll_interval_seconds: 2.0
heartbeat_timeout_seconds: 30.0
stop_timeout_seconds: 120.0
default_estimate_minutes: 30.0
auto_evaluate: true
platform_version: 0.1.0
git_commit: abc1234
platform_repo: <repo-root>   # 代码仓库位置（运行 lab 的机器；空则用安装包内置 skills/模板）
```

## 节点配置 configs/nodes.yaml

```yaml
node_id: dorm-5060ti
schedule:
  enabled: true
  timezone: Asia/Shanghai
  latest_run_time: "23:00"     # 最晚运行时间，属节点配置而非实验配置
  pause_before_minutes: 5      # 23:00 前 5 分钟开始优雅暂停
environments:
  default:
    conda_env: llm-platform
    description: 主要实验环境
  dream-env:
    conda_env: dream
```

`conda_env` 与 `python`（显式解释器路径）二选一或都给；`python` 优先。

## 实验配置（YAML，顶层 `experiment:` 可选）

```yaml
experiment:
  name: kv_temporal_locality
  version: 1
  seed: 42
  domain: [dlm, kv-cache]
  environment: llm-platform      # 可选；省略则用节点 default 环境
  estimated_minutes: 120          # 可选，调度窗口判断用
  target:
    node: dorm-5060ti             # 或 auto；默认 auto，且默认不迁移
  resources:
    gpu_count: 1
    min_vram_gb: 16
    cpu_cores: 4
    ram_gb: 16
  model: {provider: llada, name: LLaDA-8B, checkpoint: models_store/llada}
  dataset: {provider: local_jsonl, path: datasets/example.jsonl, max_samples: 100}
  generation:
    steps: 20
    batch_size: 1
    max_length: 512
    total_samples: 1000          # 自定义字段，实验代码自己读
  checkpoint:
    enabled: true
    interval_samples: 10
  save:
    kv:
      enabled: true
      mode: selected             # none | summary | selected | full
      layers: [0, 8, 16, 24]
      steps: all
  evaluation: [kv_error, accuracy]
  analysis: [analyze]
```

`experiment:` 顶层键存在时自动解包；字段允许 extra，实验代码通过 `config.generation` 等读自定义项。

## Run 记录（SQLite runs 表）

run_id / project / version / experiment_name / status / target_node / environment / seed /
config_snapshot / resources(JSON) / submitted_at / started_at / finished_at / pid / exit_code /
error_message / wait_reason / git_commit / prev_run_id / progress / checkpoint_meta /
heartbeat_at / python_executable / evaluation_results / resume_requested。

## Run 目录

```
runs/<project>/<version>/<run_id>/
├── metadata/    config.yaml + provenance.json + environment.json
├── logs/        experiment.log + runner.out/err
├── checkpoints/ ckpt_<progress>.json/.pt + manifest.jsonl
├── artifacts/   *.json / *.pt / 其他实验产物
├── evaluation/  metrics.json
└── analysis/    summary.json + plots/
```

