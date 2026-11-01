# {{project}} / {{version}}

## Research Question

（待填写）

## Hypothesis

（待填写）

## Motivation

（待填写）

## Method

（待填写）

## Baseline

（待填写）

## Variables

（待填写）

## Metrics

（待填写）

## Expected Result

（待填写）

## Current Result

（待填写）

## Current Conclusion

（待填写）

## Known Problems

（待填写）

## Future Work

（待填写）

## 使用

```bash
rexp submit {{project}} {{version}} --config <PLATFORM_ROOT>/research/{{project}}/{{version}}/configs/smoke.yaml
rexp start
rexp status
rexp run eval <run_id>
rexp run analyze <run_id>
```

Smoke Test 通过后再跑 `configs/full.yaml`。

