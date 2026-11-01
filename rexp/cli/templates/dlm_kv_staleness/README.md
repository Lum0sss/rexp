# {{project}} / {{version}} — DLM KV Staleness Demo

## Research Question

Diffusion steps 之间的 KV state 是否存在 temporal locality / sparsity？

## Hypothesis

（待填写）

## Method

在不同 diffusion step 保存 selected layer 的 KV，随后运行 Evaluation（kv_error）与 Analysis。

## 运行步骤

1. 确认 CUDA 环境（`rexp doctor`，环境需 cu128 wheel 的 PyTorch）。
2. 把 LLaDA checkpoint 放到 `PLATFORM_ROOT/models_store/llada`。
3. `rexp submit {{project}} {{version}} --config <PLATFORM_ROOT>/research/{{project}}/{{version}}/configs/smoke.yaml`
4. `rexp start` / `rexp status`
5. Smoke 通过后跑 `configs/full.yaml`。

## 注意

当前 `rexp.models.llada` 只提供基础加载适配，KV 捕获能力需按 Model Plugin 实现后再启用
（`check_capability(provider, "kv")` 会先做前置校验，避免跑一半才发现不支持）。

