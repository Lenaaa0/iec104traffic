# IEC104 评价器 v3：扩大可检查范围，区分证据强弱

v3 延续 v2 的语义合规率、交互语义合规率和覆盖率定义。旧代码封存在 `reports/evaluation_v3_2026-12-11/baseline/evaluation/`；旧 PCAP 与旧结果保留。修改评价器没有修改生成器、共享 `scene.pt`、包数/速率控制。

## 协议范围

完整元素解析支持从 12 种扩展到 15 种 TypeID：1、3、5、9、11、13、21、30、31、32、34、35、36、100、103。新增 5（步位）、21（无品质描述符的归一化测量值）、32（带 CP56 时间戳的步位），补齐原始 SANDI 洪泛抓包出现而旧评价器不支持的类型。

- Type 5：两个元素字节，7 位带符号步位 -64..63，加暂态标志和独立品质字节。暂态不是错误。
- Type 21：两个数值字节；没有品质字节，不能将正常数值位当成品质保留位。
- Type 32：两个步位/品质字节加七字节 CP56；检查品质保留位、有效时间的日历范围和时间保留位。
- 所有新增类型继续检查 VSQ、SQ、对象长度、地址溢出、宽泛 COT 原因族、序号等已有规则。未支持类型仍然 Unknown，不能算通过。

可追溯实现依据：[lib60870 信息对象实现](https://github.com/mz-automation/lib60870/blob/master/lib60870-C/src/iec60870/cs101/cs101_information_objects.c)、[lib60870 类型表](https://github.com/mz-automation/lib60870/blob/master/user_guide.adoc)、[Beckhoff 步位元素图](https://infosys.beckhoff.com/content/1031/ts650x_tcplc_iec60870-5-10x/11728931723.html)。这不是逐条完成 IEC TS 60870-5-604 的认证。应用事务仍以总召、时钟同步为主；遥控选择/执行、文件传输、私有类型不在完整检查范围。

## 现场业务真值

新增独立输出 `site_semantics`，不混入通用协议分数。`--profile` JSON 可携带 `site_contract`：

- `evidence`：证据种类、文件路径、SHA256、审核人、适用范围。
- `capture_sha256`：明确声明该现场合同适用的 PCAP 哈希，避免拿别的站点点表检查当前数据。
- `points`：以 `TypeID:CA:IOA` 为键，记录点名、单位、比例/偏置、工程值范围、枚举值、允许 COT、是否必需。
- `complete_point_table`：只有确认为完整点表，才把表外点判为违反合同；不完整点表的表外点为 Unknown。

只有 `external_reviewed`、文件哈希匹配、PCAP 明确绑定时才给正式现场分数。审核人的真实性及合同权威性须由外部审核保证，文件哈希只能证明文件没有换掉。`observed`（抓包推断）和 `example`（示例）最多给诊断；没有现场合同则 `not_assessed_missing_site_truth`，分数为 null。异常/未知报文、无效品质、不可用数值不会被当成正确现场数值。必需点覆盖率与逐项通过率分开。

当前代码提供的是点表/工程值约束能力，不是电网潮流模型，也不能从 PCAP 单独知道操作是否获授权、断路器是否真的动作、攻击是否造成设备损害。旧 `point_limits` 仍是用户配置的兼容性检查，不会因此获得现场真值地位。

## 真实参考数据

“洪泛参考两条连接”是旧测试切分的两个 TCP 会话（原始 tcp.stream 37、39），共 1301 个 I 帧，不是两个包，也不是两次独立电站实验。

新增参考审计保存原始流编号、类型数量、源 PCAP 哈希和历史训练暴露：

1. 原始两流测试：保留，已参与开发，属于回溯测试。
2. 四流回溯检查：加 29、35 两流，排除历史训练和验证使用过的连接。来自同一抓包，而且此前已经检查过，不能称为盲测。
3. 全源压力检查：20 条带 I 帧连接，包含训练来源；用于暴露类型/覆盖不足，不作为独立泛化成绩。

窗口数、连接数、原始抓包/来源数分别报告。不能靠切出更多窗口虚增独立样本。全源结果即使更好，也不能替换旧测试成绩。真正补足独立洪泛参考，需要额外的独立采集/来源及可信标签；攻击方向、类型、速率条件不同的数据不能随意合并。

## 更困难的下游任务

保留原始 TRTR、TSTR、混合训练及 COT 单特征基线；固定 v2 特征词表，防止新增协议类型暗中改变旧分类器输入列。

新增四个明确定义的任务，均使用双方可比的 server→master I 帧视图：

| 任务 | 模型能看到什么 | 排除什么捷径 |
|---|---|---|
| sender_timing | I 帧间隔统计和相关性 | COT、类型、IP/地址、数值、包大小、方向 |
| sender_shape | 全部 I 帧间隔除以各窗口平均间隔后的形状 | 进一步排除平均速率差异，仍不控制类型组成 |
| type1_single_timing | 只在 Type 1、单对象子集看间隔 | 进一步排除不同类型/对象组成 |
| type1_single_shape | 同一子集的平均间隔归一化后的形状 | 进一步排除平均速率差异 |

归一化只在附加任务的特征中进行，不修改 PCAP，不修改主要相似性评价。过滤后的间隔由实际时间戳重算。窗口不跨捕获缺口；按连接均衡抽样；固定真实测试连接；三种随机种子；四种训练模式统一预算比较，混合训练与双倍真实训练比较是否真有增益。连接 bootstrap 只反映当前抓包的条件不确定性，不代表跨站点置信度。条件子集不足则明确不评测。低分也如实保留。

标签仍是 SANDI 抓包标签，不是逐包恶意证据或设备受损证据。完成这些附加任务不等于已经证明实战 IDS 效果。

## 重现

在训练机项目目录运行：

```bash
PYTHONPATH=. PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/miniconda3/bin/python iec104_native/scripts/assess_evaluation_v3.py
```

单个 PCAP：

```bash
python -m iec104_native.evaluation.semantic INPUT.pcap --out report.json
```

现场配置用 `--profile path/to/profile.json`；示例见 `docs/site_contract.example.json`，它标记为 example，不能用于宣称现场合规。

## 外部数据接入与标签审计

已取得 [UOWM 2022 数据集](https://zenodo.org/records/7108614) 中 `20200425_UOWM_IEC104_Dataset_m_sp_na_1_DoS.7z`，发布方 MD5 为 `6b5747455eeda9bef97a7d1ea76a1185`，实测匹配。源为 CC-BY-4.0；作者、文件、许可证及哈希在 `external_source.json` 中。这个来源仅用于评价，不进入生成器训练。

固定选中央 HMI 和编号第一个服务器的视角；它们是一次实验的两个观察位置，不计作两次独立实验。HMI 的 IEC104-only 抓包含 181249 包、7 个 TCP 会话；服务器视角与之重叠。通用报文语义及解码覆盖均 100%。交互中仍有不可确认的 ACK 义务，Unknown 保留。

**不能直接作为新增洪泛真值**：发布的两个 HMI CSV 共各 637 行全标为 DoS，但检查的 IEC104-only 文件和 server1 原始 201573 包抓包没有出现拓扑图列出的攻击主机 IPv4 地址（.27/.28/.29）。这不证明实验没有攻击（例如源地址伪装或未捕获视角仍可能存在），只说明无法凭这些材料确认逐流/逐包攻击身份。当前仅作为外部协议与来源差异审计，禁止整段当成独立洪泛测试集灌入相似性或下游训练。

外部来源准备与复现：

```bash
python iec104_native/scripts/prepare_external_reference.py /path/to/m_sp_na_1_DoS.7z --out /root/autodl-tmp/users/zln/data/iec104_external_uowm
PYTHONPATH=. python iec104_native/scripts/assess_external_iec104.py --view qtester
PYTHONPATH=. python iec104_native/scripts/assess_external_iec104.py --view iecserver1
```

准备脚本依赖 `py7zr`。依旧需要有明确攻击端、时间段、方向和实验条件的多次独立洪泛采集，才能真正解决洪泛参考统计证据薄弱的问题。
