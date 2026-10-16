# Experiment

`experiment.py` 是 {{project}}/{{version}} 的执行入口，平台 runner 会调用
`Experiment.setup/run/resume/finalize/cleanup`。

- 所有运行产物只写入 `runs/{{project}}/{{version}}/<run_id>/`，禁止写到这里或项目根目录。
- 进度用 `ctx.report_progress(progress)` 上报，无需每条样本保存断点。
- checkpoint 通过 `ctx.checkpoint(progress, payload)` 保存；模板按配置间隔、结束或暂停请求触发。
  按实验开销调整间隔；暂停/断电后 `lab start` 自动接续有有效断点的任务。
- 需要 GPU 的 experiment 请把 `configs/*.yaml` 的 `resources.gpu_count` 设为 1，
  并确保 `environment` 指向带 CUDA PyTorch 的环境。

