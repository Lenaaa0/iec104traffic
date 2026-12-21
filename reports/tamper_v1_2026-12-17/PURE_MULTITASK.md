# 去掉预计算时间特征 + 单权重多任务

## 之前的问题

之前的选点 prompt 由程序计算并提供了 `t_minus_start`、`end_minus_t`，模型只做 0/1 比较。
这确实把主要时间关系计算放在了程序里。

## 去掉预计算特征

`selection_raw_12` 只提供原始 `condition`（含 start_ms/end_ms）和 `SAMPLE idx t_ms`；
不再提供时间差。模型自己比较 t 与窗口。

结果（100 chunk）：

- chunk exact：0.88（单独 raw 模型）
- sample accuracy：0.9797
- precision / recall：0.9217 / 0.9953

对比：带程序预计算时间差的 selection 是 100%。去掉后选点下降，但模型现在确实自己判断，
且 recall 接近 1.0，主要误差是窗口外边界被误选（precision 0.92）。

## 单权重多任务

用**同一个 ChatGLM2 适配器**训练三个任务：

- select：condition + 原始样本 t -> 0/1
- set：OP set / BASE / TARGET_VALUE / TYPE -> 值
- add：OP add / BASE / DELTA / TYPE -> 值

`field_multitask_v1` 结果：

| 任务 | shared 权重 |
|---|---:|
| select chunk exact（raw） | 0.89 |
| set exact | 1.0000 |
| add 逐样本 exact | 0.8974 |

所以可以共用一个权重；代价是：
- 选点从“程序预计算时间差”的 100% 降到 raw 的 89%；
- add 从 separate 的 90.81% 略降到 89.74%；
- set 保持 100%。

shared 模型在 fresh normal demo 上选点 19/19 全对，set 1234 全对。
