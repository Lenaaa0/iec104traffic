# 生成质量评价 v4

适用于仓库现有的离线合成 PCAP。协议内核保持 v3 的 15 种 TypeID、总召唤和时钟同步检查。任务要求、语义与交互、参考分布和下游用途分别报告。一个维度满分无法替代其他维度的证据。

## 怎样评价

在训练机仓库根目录使用既有 Python 环境。单文件示例使用本次实测数据，在临时目录写新报告。

```bash
export PYTHONPATH=. PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PATH=/root/miniconda3/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
R=reports/quality_audit_2026-12-12
T="$PYTHONUSERBASE/opt/tshark/usr/bin/tshark"
D=$(mktemp -d)
echo '{"traffic_view":"full_bidirectional","packets":1000,"flows":1,"packet_scope":"all"}' > "$D/normal.json"
echo '{"traffic_view":"server_i_only","packets":512,"flows":1,"packet_scope":"all"}' > "$D/flood.json"
for scene in normal flood; do
  python -m iec104_native.evaluation.quality "$R/captures/$scene-26121.pcap" \
    --expectations "$D/$scene.json" --capture-mode synthetic --tshark "$T" --out "$D/$scene.quality.json"
done
python -m iec104_native.scripts.evaluate_portscan_annex "$R"/captures/portscan-*.pcap \
  --packets 1000 --targets 1 --tshark "$T" --out "$D/scan.json"
```

完整批次从 `cohort.json` 读取期望值、种子和哈希。下面的命令只读取已生成的文件。完整评分包括 16、32、64 条 APDU 三种窗口，连接分组、标签置换、同预算对照及扫描分来源回溯。

```bash
python -m iec104_native.scripts.assess_generation_regression \
  --captures "$R/captures" --out "$D/batch" --scenes normal flood portscan \
  --flood-view server_i_only \
  --expanded-flood reports/evaluation_v3_2026-12-11/reference/flood-retrospective-4flows.pcap \
  --scan-reference /root/autodl-tmp/users/zln/data/sandi2024/raw_iec104/raw/iec104/attack-data/capture104-portscanattack.pcap
python -m pytest -q
```

`--scenes` 也支持分阶段运行。正常与洪泛需在同一次命令中评估才能产生两类下游对比。历史全会话洪泛须声明 `--flood-view full_bidirectional`。早期 `run_generation_regression` 只生成前三个种子的扫描，复评旧批次时应在清单副本中按原实验计划设置 `scan_seeds`，新运行会自动记录。重复哈希、缺文件、未完成的种子、包数声明与请求不一致会阻止批次验收。核对的是清单所列文件，不能证明清单本身的真实性。

## 判定口径

- `traffic_view` 可选。未配置时保留原有通用 PCAP 语义评估。三个专用视图针对合成文件，全部包都要能归属到已选服务端口的连接，两个端点都匹配时拒绝猜方向。
- `bidirectional` 要求每条连接双向都有解码出的 APDU，且有 I 帧。仅观察到 TCP ACK 或把两条相反方向的单向流拼起来均不算双向。
- `full_bidirectional` 额外要求本项目有序、无丢失的完整 TCP 会话，核对握手、序列连续、确认范围、双方 FIN 及最终确认。这个合成约束不适用于含重传、乱序或中途截取的现场 PCAP。
- `server_i_only` 要求每包来自服务端，载有 I 帧，无反向包、纯 ACK、S/U、重传或缺口。单向文件只有发送侧证据。交互未知、覆盖率 0% 时，保留 `primary_pass_interaction_partial`。
- `scan.evaluate_scan` 检查项目 IPv4 无载荷、纯 SYN、单一来源、目标数、探测数、线缆校验和时间顺序。无可用间隔时分位数为 null。独立解码核对端点、端口、TCP 标志、载荷长度。端口去重数、时间分段数分别报告，不打 IEC 语义分，也不推断接收方状态。
- `independent_tshark` 额外比对每包 Tx、Rx、U 列表。TShark 缺失或不适合比较会单列状态。应用层分片、重叠等条件不能宣称双解码一致。
- 优先看逐项证据。通用的超过 90% 语义门槛保留。批量相似性另要求每份文件无语义错误，通过声明的视图且满足相应交互条件，失败的批次会明确列出受影响文件。单时间戳无法验证速率，返回 unknown。

## 统计口径与边界

主分类器保留 v2 特征词表。比较正常 I/S 和洪泛发送端 I。测试时按连接分组，单个 PCAP 的 JS、KS 可描述偏差，单文件不做跨连接真假分类。JS 为以 2 为底的 Jensen–Shannon 距离。分类 AUC 衡量可分性，0.5 附近只能说明当前分类器的区分能力有限。参考和训练场景见 [v3 证据审计](EVALUATION_V3.md)。

1. 等预算点位统计不再跨重组缺口。点位通道使用方向、CA、兼容类型族和 IOA，新增 5/32 和 9/21/34 的对齐。原始类型频率仍按 TypeID 独立统计。单列训练来源已有和未见的测试通道。连续变化量只在相同片段内计算，无效测量会中断该通道的变化链。
2. 等长对照每次任选一个真实连续片段，同另一条真实连接和一份合成片段分别比较，长度 256 条 APDU。200 次抽取只描述波动，独立连接数量不增加。
3. 原有内容查重去掉时间等字段，保留这一口径。新增按训练端所有起点查询 32 条连续报文，比较原始 ASDU 字节、方向和 I/S 类别，再加微秒级相对间隔。两者均无法单独证明记忆或隐私安全。
4. 附加时间分类任务将间隔先四舍五入到微秒再归一化，避免大纪元时间浮点误差。每个分组至少需两条可用连接。特征归一化仅用于诊断。单一来源、标签捷径和条件样本不足均须披露。
5. 扫描再读原始 SANDI，按历史时间切分逐条核对测试语料。以至少一秒暂停分段，剔除与验证集同段的首段。单列其他来源的原测试切片，不混作盲测。提供段内间隔、128 次探测固定窗口的端口去重数、端口频段和精确端口距离。精确端口 JS 受样本量影响，附同预算及真实对真实的描述对照。单一观测或单一批次均不支持推断独立泛化。

当前回归入口自动跳过 `reports/` 的归档源代码和导入时会执行的历史实验。正式测试仍在 `tests/`、`iec104_generation/` 和 `iec104_native/`。本次实证及限制见[实测报告](../reports/quality_audit_2026-12-12/README.md)。
