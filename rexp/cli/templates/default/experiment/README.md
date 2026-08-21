# Experiment

`experiment.py` 是 {{project}}/{{version}} 的执行入口，平台 runner 会调用
`Experiment.setup/run/resume/finalize/cleanup`。

- 所有运行产物只写入 `runs/{{project}}/{{version}}/<run_id>/`，禁止写到这里或项目根目录。
- checkpoint 通过 `ctx.checkpoint(progress, payload)` 保存；暂停/断电后续跑。
- 需要 GPU 的 experiment 请把 `configs/*.yaml` 的 `resources.gpu_count` 设为 1，
  并确保 `environment` 指向带 CUDA PyTorch 的环境。

