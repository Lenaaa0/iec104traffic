# SANDI 逐字段续写第二轮

实现位于训练机 `trafficLLM` 的 `iec104_native/sandi_fields/`。新权重和验收结果位于 `iec104_native/output/sandi_fields/v2/`。原逐字段权重、整包型 PEFT 和 sandi2 可独立复跑。

## 实验设计

- 两组均从原逐字段 LoRA 权重继续训练 500 步，沿用 211 / 11 / 21 条流的切分和 8 种 TypeID。输入增加从历史推导的总召唤阶段、经过时间、已返回数据量和时钟同步状态。不同组使用相同种子、批大小、学习率及目标窗口。
- `absolute` 直接生成绝对测量值。 `delta` 在近 32 条事件有同测点读数时生成相对上次读数的增量，其他情况生成绝对值。两个版本使用相同长度的数值表示。符号和数值各字节均由字段模型采样。
- `raw` 使用通用字段语法。 `points` 还检查站点内训练观测到的方向、TypeID、COT、源地址、公共地址与 IOA 兼容性，SQ 模式同时检查地址连续。 `transactions` 还约束请求、确认、数据和结束，并在连接包预算边界保证可闭合。 `timed` 额外以各站点训练段完整总召唤时长的 P99 限制事务持续时间。真实站点点表另行核验。
- 解析后按 TypeID 和测点统计数值变化及复访。既有对照使用相同匿名站点 6 和相同种子。对照留出段分位数使用非重叠 64 包窗口。TypeID 30 条件续写来自训练段历史，单列回读。

## 训练与验收

```bash
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
PY=/root/miniconda3/bin/python
D=iec104_native/output/sandi_fields

for representation in absolute delta; do
  "$PY" -m iec104_native.sandi_fields.train --init "$D/adapter.pt" \
    --batch 4 --steps 500 --validate-every 125 --lr 0.00035 \
    --representation "$representation" --out "$D/v2/$representation.pt"
done

"$PY" -m iec104_native.sandi_fields.benchmark absolute
"$PY" -m iec104_native.sandi_fields.benchmark delta --rare
"$PY" -m iec104_native.sandi_fields.benchmark packet
"$PY" -m iec104_native.sandi_fields.benchmark sandi2
"$PY" -m iec104_native.sandi_fields.generate --adapter "$D/v2/delta.pt" \
  --constraints timed --station 6 --seed 927 --packets 500 --out "$D/v2/delta-timed-927-500.pcap"

for representation in absolute delta; do
  "$PY" -m iec104_native.sandi_fields.evaluate --adapter "$D/v2/$representation.pt" \
    --out "$D/v2/teacher-$representation.json"
done

T="$PYTHONUSERBASE/opt/tshark/usr"
LD_LIBRARY_PATH="$T/lib/x86_64-linux-gnu" "$PY" -m iec104_native.sandi_fields.compare \
  --tshark "$T/bin/tshark"
```

## 结果

匿名站点 6 的三组 500 包配对样本使用种子 927、928 和 929。下表的数值变化为 TypeID 34/36 的混合原始单位，明细 JSON 包含逐类型和逐测点数据。总召唤时间为已完成事务的中位数。

| 读盘指标 | 真实留出段 | sandi2 | 整包型 PEFT | 绝对值版 | 增量版 |
|---|---:|---:|---:|---:|---:|
| 同测点复访 P90，64 包窗口（ms） | 42.07 | 95.00 | 46.14 | 269.97 | 32.59 |
| 同测点绝对变化中位数 | 1.00 | 1.00 | 1.05 | 4.00 | 1.00 |
| 同测点绝对变化 P90 | 27.00 | 3.04 | 1.94 | 44.00 | 2.00 |
| 总召唤完整数 / 请求数 | 78/83 | 0/4 | 6/6 | 6/6 | 4/4 |
| 完整总召唤耗时中位数（ms） | 11.90 | — | 23.24 | 4,122.49 | 775.83 |

带点位和事务约束的两版在三组 500 包里都没有目录外测点。绝对值版的 2,226 个信息对象形成 125 个训练整包结构中未见的 I 帧记录，增量版的 1,760 个信息对象形成 44 个。种子 927 的自由续写中，绝对值版有 677/1,450 个信息对象使用目录外测点，增量版有 284/1,108 个。自由续写的绝对值版未完成 6 次请求中的任何一次，增量版未完成 3 次请求中的任何一次。

增量版种子 927 加训练时限后，完整总召唤耗时从 841.88 ms 下降到 26.1 ms，有 3 个事件位置触发强制推进条件。返回数据从 3 个增加到 6 个 ASDU，本站训练段的典型值为 12 个。时限带来的改进为一次固定种子下的规则辅助结果。增量版 1,000 包的普通事务约束样本仍有一笔耗时 21.68 s 的总召唤，同测点复访 P90 在 64 包窗口中达到 463.95 ms。

TypeID 30 条件续写从带 64 条训练段真实历史的匿名站点 1 开始，写盘包含生成事件和连接控制包。TShark 解出 13 条模型续写的 TypeID 30 ASDU，文件覆盖全部八种类型。该样本单列于同站点无前缀对照之外。

TShark 共核验 20 份 PCAP，其中四份为种子 927 的 1,000 包对照。各文件的 TCP 包数、已解码载荷和 TypeID 计数均与独立回读一致。长序列两份基线先因并发时限实验占用显存而失败，随后串行复跑成功。协议及回归测试共 558 项通过。

留出历史消融使用相同的 758 条目标事件。绝对值版在有序、打乱和末四条历史下的字段 token NLL 分别为 1.090、1.106、1.096。增量版分别为 0.893、0.907、0.889。两种数值表示的 token 标签不同，跨表示 NLL 只用于参考。单组内部的结果尚不足以证明模型学到长程事务依赖。

两种权重仍通过独立逐字段入口使用。增量版可作为后续实验起点，继续检查大幅数值变化的尾部概率，以及总召唤中按时覆盖所需测点的能力。点位目录来自训练采集观测，设备级语义仍需独立点表验证。
