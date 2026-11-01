# Experiment

`experiment.py` 是 {{project}}/{{version}} 的执行入口，平台 runner 会调用
`Experiment.setup/run/resume/finalize/cleanup`。

- 所有运行产物只写入 `runs/{{project}}/{{version}}/<run_id>/`，禁止写到这里或项目根目录。
- 进度用 `ctx.report_progress(progress)` 上报，无需每条样本保存断点。
- checkpoint 通过 `ctx.checkpoint(progress, payload)` 保存；模板按配置间隔、结束或暂停请求触发。
  按实验开销调整间隔；暂停/断电后 `rexp start` 自动接续有有效断点的任务。
- 需要 GPU 的 experiment 请把 `configs/*.yaml` 的 `resources.gpu_count` 设为 1，
  并确保 `environment` 指向带 CUDA PyTorch 的环境。


## 多文件与路径

模板入口实际使用 `from experiment_helpers import sample_record` 导入同目录辅助模块。
runner 自动将 `experiment/` 放入导入路径，并保留到进程退出，延迟导入也可用。
不要使用相对包导入 `from .xxx ...`；不要给辅助模块起标准库或第三方包的名字。
runner 工作目录为平台代码导入目录（安装时通常在 `cache/runner_import/<版本>/`），不是这里。
输入用 `Path(__file__).resolve().parent` 定位，输出使用 `ctx.run_dir`。

`experiment_helpers.run_logged_subprocess` 是科学子进程的可选示例：使用所选实验环境的
`sys.executable` 与脚本绝对路径，`cwd=ctx.run_dir`，将完整输出写入 run 的 `logs/`。
失败时向 runner 抛出异常摘要、退出码和日志路径，避免只返回“子进程退出”。

依赖检查只核对安装版本，不验证入口或业务逻辑；导入阶段不得加载大模型。
把配置、校准文件、信号等预检查放在 setup 中。短测必须覆盖正式实验的关键机制，
需要多步才能触发的分支要相应延长短测，不能只机械地用 1 层、2 步。
