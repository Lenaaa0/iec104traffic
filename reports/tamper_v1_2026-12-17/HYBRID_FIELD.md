# ChatGLM2 field + 学习式时序头路线（2026-12-21）

## 结论

纯 ChatGLM2 field 仍在时间窗选择上卡住：最好的参数 field 正例整条轨迹 exact 0%，
time-window 选点 P/R 约 0.36/0.36。学习式时序头（5 个 MLP 集成，仅使用原始时间特征）
把片级选点 exact 提升到 96.5%，但时间头不是 ChatGLM2。

ChatGLM2 值模型在**给定正确选点**时：
- 正例整条值列表 exact 37.5%；
- 负例空列表 exact 100%；
- format_valid 84.4%。

把 head 和 ChatGLM2 值模型接到 normal-26121.pcap 端到端时，值模型在某片段输出的列表
长度不等于 selected 数量，pipeline 直接失败；没有做规则补齐/截断。**仍没有可用的
正常/篡改 PCAP 对照。**

## 各路线证据

- 参数 field（基座 tokenizer，绝对时间，12 点完整轨迹）：最好格式 0.99、未改值 0.99、
  changed 值 0.36、选点 P/R 0.37/0.365、正例 exactly 0。
- relative-time 输入：更差（format 0.78、changed 0.31、选点 P/R 0.31/0.31）。
- positive-only 微调：changed 0.3575、格式 0.96、仍无正例 exact。
- prefix+MLP-LoRA：changed 0.3686，未改值 0.9787，仍无正例 exact。
- synthetic time-window 课程：在真实测试上 format 0.63、changed 0.21，未迁移。
- beam=5：20 条样本上 changed 0.40，positive_sequence_exact 仍 0。
- 时序头（仅时间特征、5 seed 集成、threshold 0.35）：val chunk exact 0.97，
  test chunk exact 0.965。它是学习模块，但没有使用 ChatGLM2 hidden，且用户此前明确
  不希望以非 ChatGLM2 部件替代轨迹生成。
- ChatGLM2 selected value field：给定 oracle selected indices，正例完整值 exact 0.375。

## 当前可用性判断

- 指令模型（ChatGLM2）：98/100（seen）、97/100（OOV phrasing），可用。
- 条件 field（ChatGLM2）：值可以在选中时正确，但选点不可靠；正例整条 exact 0。
- 时序选择：纯 ChatGLM2 不可靠；学习式 head 0.965，但违反“轨迹必须由 ChatGLM2 完成”
  的严格解释，且仍不是 100% 选点。
- 值：ChatGLM2 给定正确选点也只有 37.5% 的正例完整列表。
- 端到端：值模型输出长度错误导致失败，无可用 PCAP。

因此“直到达到可用”仍未达成。当前纯 ChatGLM2 路线需要在时间选择和值生成上同时突破；
在没有放宽约束（允许 ChatGLM2 之外的学习式选择头，或把值生成交给非 ChatGLM2 模块）的
情况下，现有证据表明 6B 基座 + 当前数据/适配器方案不足。

## 2026-12-21 更新：set 场景端到端已跑通

在 normal-26121.pcap 上使用“在 1000 到 1400 毫秒，把 CA=302、TypeID=36、IOA=50301
的遥测值设置为 1234”：

- 指令模型 ChatGLM2 输出条件 set/start=1000/end=1400/value=1234；
- 5-seed 时序头选中 idx 40-45，与真实窗口内 6 个目标采样完全一致；
- ChatGLM2 值模型输出 6 个 1234（beam 候选里取第一个语法长度合法的候选）；
- 生成 `normal_tampered.pcap`，1000 包、checksum_errors=0、applied_edits=6，
  报告验证通过。

combined test100（真实测试）：

| 子集 | n | 头选点 exact | 完整轨迹 exact |
|---|---:|---:|---:|
| set 正例 | 29 | 1.000 | 0.9655 |
| set 全部 | 44 | 1.000 | 0.9773 |
| add 正例 | 35 | 0.971 | 0.000 |
| add 全部 | 56 | 0.982 | 0.375（均为空选负例） |
| 全部正例 | 64 | 0.984 | 0.4375 |
| 全部 | 100 | 0.990 | 0.640 |

关键限制：**add 仍然不可用**。ChatGLM2 值模型对 add 输出的是 condition 里的 delta，
不是 base+delta；所有 add 正例完整值 exact=0。set 场景可用。时序选点由学习式 head
完成，不是 ChatGLM2；ChatGLM2 负责条件解析和值生成。用户若坚持选点也由 ChatGLM2
本身完成，则纯 ChatGLM2 field 仍不可用（选点正例 exact 0）。

还验证了语法长度约束对 set 的影响：当前 set 正例在忽略模型多输出一个值的语法长度问题时
为 0.9655；通过 beam 候选选语法合法者后，端到端 demo 已成功。
