# IEC-104 中文指令生成交接

当前默认模型、三项改进及复跑方式见同目录 SANDI_V2_HANDOFF.md。下文为历史实验记录。

当前中文生成入口默认使用 SANDI 统一适配器。后续交接见同目录 SANDI_UNIFIED_FLOW_HANDOFF.md。下文为 Sherlock 第一版历史记录，复用旧引擎时指定 --engine sherlock。

2026-11-20，第一版验收已通过。训练机 SSH 别名为 trafficLLM，用户 zln。项目根目录为 /root/autodl-tmp/users/zln/workspace/trafficLLM。新 agent 可从项目内 docs/IEC104_V1_TODO.md 继续。所有相关训练和验收任务均已结束。

## 已完成

- [x] 核对 TrafficLLM 论文 arXiv 2504.04222 和官方训练脚本。原版指令阶段预测任务名，本版对普通 IEC-104 离线生成抽取 sessions、packets、scope，保留现有 Sherlock Header 和 Payload PEFT。
- [x] 同一组 13 条开发指令，基座 ChatGLM2 加少样本提示通过 5 条，指令 prefix 通过 8 条。统计按三个字段完全匹配或正确拒绝，不可行的包数在两组均作拒绝处理。
- [x] 用 960 条模板生成训练样本训练独立 prefix，固定随机种子 171，训练 180 步。另生成 64 条验证样本。训练脚本使用固定步数，未用验证集选择最佳 checkpoint。
- [x] 接入中文数词与计数范围核对、多连接预算、普通 TypeID 13 遥测模板选择和载荷重试。最终 PCAP 在临时路径写出，重读通过后替换目标。报告分别保存模型预测和实际采用的参数。
- [x] 额外留出的 10 条指令上，单独使用指令 PEFT 和可行性检查通过 8 条，完整解析入口通过 10 条。该组只评解析，端到端生成单独验收。
- [x] 三种“单连接 32 包”说法各产出 32 包。“两条合计 33 包”产出 17 和 16 包，“两条各 21 包”产出 21 和 21 包。五份均通过逐连接字段、APDU、消息顺序、TCP、校验和及流完整性检查。
- [x] 本机 TShark 4.6.9 重读五份 PCAP，按 tcp.stream 独立确认以上数量，识别到 IEC-104，各文件均未标记 malformed、重传或丢段。六个新增用例与 35 个相关既有测试均通过。

## 入口和复跑

从上述项目根目录执行，输出报告默认与指定的 PCAP 同目录。

```bash
env PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local /root/miniconda3/bin/python \
  -m iec104_native.scripts.make_demo_pcap \
  --instruction '一共三十三个包，分给两个会话。' \
  --out iec104_native/output/instruction_v1/example.pcap
```

- 用户入口在 iec104_native/scripts/make_demo_pcap.py。指令定义在 iec104_native/packet_instruction.py，预算与重试在 iec104_native/scripts/build_planner_flow.py，独立读盘和对现有协议检查器的调用在 iec104_native/verify_packet_budget.py。
- 用同一个 Python 运行模块 iec104_native.scripts.accept_packet_instruction 可复跑五份 PCAP。默认全量生成，--retry-failed 复跑失败项并重新检查成功项。
- 训练入口为 iec104_native.scripts.train_packet_instruction，数据、训练日志和权重都在 iec104_native/output/instruction_v1/，权重目录名为 instruction_peft。当前已训练完成，日常生成直接加载即可。
- 对照脚本为 iec104_native.scripts.eval_packet_instruction，支持 --peft、--holdout 和 --report。结果目录中 base.json、peft.json、holdout.json 含逐条原始模型输出。acceptance.json 记录五份 PCAP 的分连接校验，tshark_acceptance.json 记录本机独立复核。
- 复跑测试使用同一 Python 的 -m pytest -q，指定 iec104_generation/tests/ 下的 test_packet_budget.py、test_planner_flow.py 和 test_asdu_validator.py。

## 接手时需要知道

“包”按 PCAP 全记录计数。精确模式使用完整关闭的 TCP 连接，最小 8 包对应三次握手、两帧 STARTDT 和三包关闭。多连接合计时均分，余数优先给前面的连接。当前精确模式筛选普通 TypeID 13 监视方向模板。之前默认随机抽取全体模板，会出现缺少目标方向遥测的失败，已在指令模式的模板选择处解决。

第一版训练、解析和五份抓包验收已完成。以下为后续研究待办。

- [ ] 加入独立用户撰写的真实措辞，扩展数量关系和难例。保留当前留出集，继续分别记录模型字段匹配、核对后的解析结果和真实 PCAP 结果。
- [ ] 如要扩展正常业务语义，先选一个可独立解码验证的遥测条件，再增加相应数据标签、生成条件和逐包验证。当前指令字段仅覆盖连接数、包数与作用范围。
