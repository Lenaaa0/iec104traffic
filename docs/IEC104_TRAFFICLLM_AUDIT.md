# TrafficLLM 代码审查报告 — IEC104 有状态流量生成改造前置审查

> 审查对象：`/root/autodl-tmp/users/zln/workspace/trafficLLM`
> 审查时间：2026-11-01
> 审查方法：通读源码 + 在本机实际执行验证（命令与输出见各节「实测证据」）
> 审查结论：**TrafficLLM 原生能力无法直接产出符合 IEC104 语义的流级流量**，必须新增独立模块。

本报告全部结论均来自实际代码路径与实际执行结果，不做推测性描述。

---

## 0. 审查环境事实

| 项 | 实测值 | 取得方式 |
|---|---|---|
| Python | 3.12.3 | `python --version` |
| scapy | 2.7.0 | `import scapy` |
| torch | 2.8.0+cu128 | `import torch` |
| transformers | 4.57.6 | `import transformers` |
| jsonschema | 4.25.0 | `import jsonschema` |
| pytest | 9.2.0（本次新装） | `pip install pytest` |
| `tshark` | **未安装** | `which tshark` → 空 |
| `text2pcap` | **未安装** | `which text2pcap` → 空 |
| `mergecap` | **未安装** | `which mergecap` → 空 |
| `flowcontainer` | **未安装**（requirements.txt 已声明） | `import flowcontainer` → ModuleNotFoundError |
| `fire` | **未安装**（`tutorials/generation.py` 需要） | `import fire` → ModuleNotFoundError |
| pymodbus | 3.16.1（**已移除 IEC104 模块**） | `grep -rl 60870` 无命中 |
| scapy.contrib.iec104 | **不存在** | `ModuleNotFoundError` |

---

## 1. TrafficLLM 的训练数据实际格式是什么？

### 1.1 结论

训练数据是 **JSONL（每行一个 JSON 对象）**，字段固定为 `instruction` / `output` 两键。流量本体以**明文字符串**形式塞在 `instruction` 里或直接作为 `output` 的值。

### 1.2 证据

`preprocess/preprocess_utils.py:write_dataset()` 逐行 `json.dump(data, fin)`：

```45:52:preprocess/preprocess_utils.py
def write_dataset(dataset, output_path):
    random.shuffle(dataset)
    with open(output_path, "w", encoding="utf-8") as fin:
        for data in dataset:
            json.dump(data, fin)
            fin.write("\n")
        # json.dump(dataset, fin, indent=4, separators=(',', ': '))
```

`preprocess/preprocess_utils.py:build_tg_text_dataset()`（生成任务）与 `build_td_text_dataset()`（检测任务）产出 `instruction`/`output` 对：

```171:182:preprocess/preprocess_utils.py
def build_tg_text_dataset(traffic_data, traffic_label, granularity=None):
    """Building the text datasets of traffic generation task"""
    instruction = "Please generate a " + granularity + " of " + traffic_label + " traffic."

    dataset = []
    for data in traffic_data:
        dataset.append(
            {
                "instruction": instruction,
                "output": data
            }
        )
```

实测样本（`datasets/ustc-tfc-2016/ustc-tfc-2016_detection_packet_train.json` 首行，截断）：

```json
{"instruction": "Given the following traffic data <packet> that contains protocol fields, traffic features, and payloads. Please conduct the ENCRYPTED MALWARE DETECTION TASK ...\n<packet>: frame.encap_type: 1, frame.time: Jan  1, 1970 08:13:56.125909000 CST, ... tcp.srcport: 139, tcp.dstport: 50871, ...", "output": "..."}
```

Stage1 指令集 `datasets/instructions/instruction.json` 同格式，输出为**任务名字符串**：

```json
{"instruction": "What type of application might this network traffic belong to? Please distinguish between normal application and harmful application.", "output": "Malware Traffic Detection"}
```

### 1.3 对 IEC104 改造的直接影响

- 生成任务的 `output` 是**流量字符串**，不是 JSON。TrafficLLM 的生成任务范式是「文本→文本」，天然不是「文本→结构化 JSON」。
- 现有 MTG（Malware Traffic Generation）PEFT 的训练目标是复现 `output` 里的流量串，**不具备**输出 IEC104 结构化 JSON 的能力。必须新增独立的适配与训练路径。

---

## 2. Header Generation 与 Payload Generation 的输入输出分别是什么？

### 2.1 结论

| 阶段 | 输入 | 输出 | 产物格式 |
|---|---|---|---|
| Stage1 (NLP) | 纯自然语言指令 | 任务名（如 `Malware Traffic Generation`） | 纯文本 |
| Stage2a (Header) | 同一条自然语言指令 | `{'src','dst','proto','sport','dport'}` | **Python dict 字面量**（单引号） |
| Stage2b (Payload) | 同一条自然语言指令 | 十六进制字符串 | 十六进制串 |

### 2.2 证据

`tutorials/generation.py:105-120`（三段 chat 调用，全部传同一个 `prompt`）：

```105:120:tutorials/generation.py
    # Stage 1: task understanding
    ptuning_path = os.path.join(config["peft_path"], config["peft_set"]["NLP"])
    model_nlp = load_model(model, ptuning_path)

    model_nlp = model_nlp.eval()

    response, history = model_nlp.chat(tokenizer, prompt, history=[])
    print(response)

    # Stage 2: task-specific traffic learning
    task = config["tasks"][response]
    ptuning_path = os.path.join(config["peft_path"], config["peft_set"][task][0])
    model_downstream = load_model(model, ptuning_path)
    model_downstream = model_downstream.eval()
    header, history = model_downstream.chat(tokenizer, prompt, history=[])
    print(header)

    ptuning_path = os.path.join(config["peft_path"], config["peft_set"][task][1])
    model_downstream = load_model(model, ptuning_path)
    model_downstream = model_downstream.eval()
    payload, history = model_downstream.chat(tokenizer, prompt, history=[])
    print(payload)
```

Header 解析靠**字符串替换**，不是 JSON 解析（`tutorials/generation.py:66-71`）：

```66:71:tutorials/generation.py
def generation(header, payload, output_path):
    header = header.replace("'", "\"")
    # print(header)
    header = json.loads(header)
    packet_pcap_generation(header, payload, output_path)
```

`config.json` 中 `MTG` 是唯一被注册为**二元组**的任务（header + payload 两个 checkpoint）：

```11:13:tutorials/config.json
      "MTG": ["ustc-tfc-2016-generation-packet-header/checkpoint-10000/",
      "ustc-tfc-2016-generation-packet-payload/checkpoint-10000/"]
```

### 2.3 关键缺陷

Header 用 `replace("'", "\"")` 后 `json.loads`，遇到模型输出含撇号（如 `"eth.dst: 02:1a..."` 里的引号上下文）或自然语言说明就会抛 `JSONDecodeError`，且 `generation()` 内**无 try/except**，直接崩溃。

### 2.4 对 IEC104 改造的直接影响

Stage2 的 header/payload 拆分对 IEC104 **不适用**：IEC104 需要的是 `(ASDU 字段集 + 方向 + 时序)`，而不是「五元组 header + 十六进制 payload」。必须让模型输出**单个结构化 JSON 事件对象**。

---

## 3. Flow-level 预处理是否真正按照五元组划分流？

### 3.1 结论

**否。** 三种 flow 特征中：

- `flow bytes`：**完全不划分流**，把整个 pcap 的所有包按顺序首尾相连当作一条「流」。
- `flow sequence` / `payload bytes`：**确实按五元组划分**（经 `flowcontainer.extract`，`split_flag=False`），但强依赖 tshark。

### 3.2 证据 —— `flow bytes` 不分流

`preprocess/flow_data_preprocess.py:14-35`：

```14:35:preprocess/flow_data_preprocess.py
    if flow_feature == "flow bytes":

        # flow bytes feature
        build_data = []
        packets = scapy.rdpcap(pcap_file)
        hex_stream = []
        for i, packet in enumerate(packets):
            if i >= MAX_PACKET_NUMBER:
                break
            packet_data = packet.copy()
            data = (binascii.hexlify(bytes(packet_data)))

            packet_string = data.decode()

            # byte_list = re.findall(".{2}", packet_string)
            # packet_string = " ".join(byte_list)

            hex_stream.append(packet_string[HEX_PACKET_START_INDEX:min(len(packet_string), MAX_PACKET_LENGTH_IN_FLOW)])

        flow_data = "<pck>" + "<pck>".join(hex_stream)
        build_data.append(flow_data)
```

无任何五元组判断，`build_data` 只 `append` **一次**。实测（构造 2 条五元组不同的流、各 3/2 包）：

```
=== flow bytes ===
'<pck>ffffffffffff...0a0000010a000002c3500964...414141<pck>...0a0000020a0000010964c350...424242<pck>...0a0000010a000002c3500964...434343<pck>...0a0000030a000004c3510964...444444<pck>...0a0000040a0000030964c351...454545'
```

可见 **5 个不同五元组的包被拼进同一条记录**，且返回列表长度为 1。

### 3.3 证据 —— `flow sequence` / `payload bytes` 分流但依赖 tshark

`preprocess/flow_data_preprocess.py:36-78` 使用 `flowcontainer.extractor.extract(..., filter='tcp or udp', split_flag=False)`，遍历 `flows.items()`，每个 flow 产出一条记录。

实测在本机**直接失败**（`flowcontainer` 依赖 tshark 执行 `tshark -T fields`）：

```
OSError: tshark is not installed or added to environment path.
  File ".../flowcontainer/reader.py", line 100, in read
    raise EnvironmentError('tshark is not installed or added to environment path.')
```

### 3.4 附带发现

`flow_data_preprocess.py` 的 `else:` 分支（payload bytes）在 `build_data` 为空的 pcap 上会直接返回空列表；而 `flow bytes` 分支中 `MAX_PACKET_LENGTH_IN_FLOW = 256`（字符数，即 128 字节）会**截断**每个包，尾部 payload 被切掉。

---

## 4. flow bytes、flow sequence、payload bytes 分别怎么提取？

| 特征 | 提取函数 | 粒度 | 实现要点 |
|---|---|---|---|
| `flow bytes` | `build_flow_data()` 同名分支 | **整个 pcap 当作 1 条记录** | `scapy.rdpcap()` → `binascii.hexlify(bytes(packet))` → 取 `[0:256]` 字符 → `<pck>` 拼接 |
| `flow sequence` | `build_flow_data()` 同名分支 | 每五元组 1 条 | `flowcontainer.extract` → `flow.lengths`（**每包总长度**）→ 取前 10 个 → 空格分隔 |
| `payload bytes` | `build_flow_data()` `else` 分支 | 每五元组 1 条 | `flow.extension.values()[0]`（**仅取第一个扩展，即第一个方向的 payload**）→ 取 `[0:256]` 字符 → `<pck>` 拼接 |

### 4.1 证据 —— `payload bytes` 只取单向

`preprocess/flow_data_preprocess.py:60-78`：

```60:78:preprocess/flow_data_preprocess.py
    else:
        # payload bytes feature
        flows = extract(pcap_file,
                        filter='tcp or udp',
                        extension=["tcp.payload", "udp.payload"],
                        split_flag=False,
                        verbose=True)

        for key, flow in flows.items():
            if len(flow.extension.values()) == 0:
                continue
            packet_list = list(flow.extension.values())[0]
            hex_stream = []
            for i, packet in enumerate(packet_list):
                if i >= MAX_PACKET_NUMBER:
                    break
                hex_stream.append(packet[0][:min(len(packet[0]), MAX_PACKET_LENGTH_IN_FLOW)])
            flow_data = "<pck>" + "<pck>".join(hex_stream)
            # print(flow_data)
            build_data.append(flow_data)
```

`list(flow.extension.values())[0]` 只取**第一个方向**（通常是发起方向），**反向方向的 payload 被整体丢弃**。这直接违反「双向流」要求。

### 4.2 证据 —— `flow sequence` 只是长度序列

`preprocess/flow_data_preprocess.py:36-56`：

```36:56:preprocess/flow_data_preprocess.py
    elif flow_feature == "flow sequence":
        flows = extract(pcap_file,
                        filter='tcp or udp',
                        extension=["tcp.payload", "udp.payload"],
                        split_flag=False,
                        verbose=True)

        # flow sequence feature
        for key, flow in flows.items():
            flow_seq = []

            length_seq = flow.lengths
            for i, packet_length in enumerate(length_seq):
                if i >= MAX_PACKET_NUMBER:
                    break
                flow_seq.append(str(packet_length))

            flow_data = " ".join(flow_seq)
            build_data.append(flow_data)
```

`flow.lengths` 是**包长序列**，不含方向、不含时序、不含 TCP 标志位。

---

## 5. Flow-level 训练数据是否与 Flow-level 推理生成能力匹配？

### 5.1 结论

**不匹配，且现状下 flow-level 链路整体不可用。**

### 5.2 证据 —— 仓库内没有任何 flow 级数据集

```
$ find datasets -name "*flow*"
（无输出）
```

`datasets/` 下 11 个数据集目录**全部只有 `*_detection_packet_{train,test}.json`**：

```
app53-2023/app53-2023_detection_packet_{test,train}.json
csic-2010/csic-2010_detection_packet_{test,train}.json
cstnet-2023/cstnet-2023_detection_packet_{test,train}.json
cw100-2018-2024/..., dapt-2020/..., dohbrw-2020/..., iscx-botnet-2014/..., iscx-tor-2016/..., iscx-vpn-2016/..., ustc-tfc-2016/...
```

即：**仓库中不存在任何 flow 级训练数据**。

### 5.3 证据 —— flow 分支在数据构造阶段就断掉

`preprocess/preprocess_utils.py:42-55`：

```42:55:preprocess/preprocess_utils.py
def build_dataset(args, path, file):
    build_data = []
    files_path = os.path.join(path, file)
    pcaps = os.listdir(files_path)
    for pcap in pcaps:
        if args.granularity == "flow":
            pcap_data = build_flow_data(os.path.join(files_path, pcap))
        else:
            pcap_data = build_packet_data(os.path.join(files_path, pcap))
        build_data.extend(pcap_data)
```

`build_flow_data()` **不传 `flow_feature` 参数**，走默认值 `"flow bytes"`，因此**只有不分流的 `flow bytes` 会被真正用于训练**。`flow sequence` / `payload bytes` 两个分支在训练路径中**从未被调用**。

### 5.4 证据 —— 推理入口硬编码 packet 粒度

`tutorials/generation.py:120`：

```120:tutorials/generation.py
    generation(header, payload, output_path="")
```

`generation()` 只调用 `packet_pcap_generation()`。`flow_pcap_generation()` 虽在同文件定义（`tutorials/generation.py:43-63`），但**在官方链路里没有任何调用点**。

`config.json` / `tutorials/config.json` 的 `MTG` 也只注册了 `-generation-packet-header` 与 `-generation-packet-payload` 两个 **packet** 级 checkpoint，无 flow 级权重。

### 5.5 汇总

| 环节 | flow-level 现状 |
|---|---|
| 预处理 `flow bytes` | 可跑，但**不分流**，语义错误 |
| 预处理 `flow sequence` / `payload bytes` | 代码存在，但训练路径不调用；依赖 tshark |
| 训练数据 | 仓库中**完全不存在** flow 级数据集 |
| PEFT 权重 | **不存在** flow 级 checkpoint |
| 推理入口 | 硬编码 `packet_pcap_generation()` |

结论：TrafficLLM 的 flow-level 能力是**未完成的脚手架**，不是可用能力。

---

## 6. `flow_pcap_generation()` 具体做了什么？

### 6.1 结论

它把 LLM 生成的**一串十六进制包**拆成独立 pcap 文件，再**用 `mergecap` 拼成一个文件**。它**不**建立任何 TCP 会话状态、**不**维护 Seq/Ack、**不**区分方向。

### 6.2 源码

`tutorials/generation.py:43-63`：

```43:63:tutorials/generation.py
def flow_pcap_generation(header, hex_data, output_path):
    remove_tmp_files("tmp/packet_generation")
    remove_tmp_files("tmp/flow_generation")

    packets = hex_data[5:].split("<pck>")
    for i, packet in enumerate(packets):
        remove_tmp_files("tmp/packet_generation")

        header = build_header(header, packet)

        with open("tmp/packet_generation/hexfile", "w") as fin:
            fin.write(header + packet)

        os.system("xxd -r -p tmp/packet_generation/hexfile tmp/packet_generation/binaryfile")
        os.system("od -Ax -tx1 -v tmp/packet_generation/binaryfile > tmp/packet_generation/hexdump")
        os.system("text2pcap -d tmp/packet_generation/hexdump " + "tmp/flow_generation/" + str(i) + ".pcap")

    files = os.listdir("tmp/flow_generation/")
    paths = [os.path.join("tmp/flow_generation/", file) for file in files]

    os.system("mergecap -a " + " ".join(paths) + " -w " + os.path.join(output_path, "synthetic_flow.pcap") + " -F pcap")
```

### 6.3 逐条行为分析

1. `hex_data[5:]` —— **硬编码偏移 5**，用来跳过 `"<pck>"`（5 个字符）。这是脆弱的字符串假设。
2. `split("<pck>")` —— 按分隔符拆出各包的十六进制串。
3. `build_header(header, packet)` —— **所有包共用同一个 header**（同一 src/dst/port）。循环内没有做任何方向或序列号变化。
4. 每包单独 `text2pcap` 转成 pcap，再 `mergecap -a` 按时间戳合并。

### 6.4 硬性缺陷

- **所有包源/目的地址、端口完全相同** → 合并后是一条「自环」单向记录，不是双向会话。
- **TCP Seq 恒为 0**：`build_header()` 构造 `TCP(sport=..., dport=...)` 未指定 `seq`/`ack`，scapy 默认 `seq=0, ack=0`，且 `flags` 默认 `S`。
- **无握手、无 ACK、无 FIN**。
- **`mergecap` 与 `text2pcap` 本机不存在** → 该函数在本机无法执行。`os.system()` 对返回码不做检查，失败时**静默产生空/损坏文件**。
- **`mergecap` 不做去重，纯粹按时间戳拼接**，且各包 pcap 由 `text2pcap` 生成时时间戳全为 0。

### 6.5 附带发现 —— `build_header()` 的 IP 长度字段错误

`tutorials/generation.py:18-28`：

```18:28:tutorials/generation.py
def build_header(header, hex_data):
    ip_pkt_len = 16 + int(len(hex_data) / 2)
    if header["proto"] == 6:
        pkt = Ether() / IP(src=header["src"], dst=header["dst"], len=ip_pkt_len) / TCP(sport=header["sport"], dport=header["dport"])
    else:
        pkt = Ether() / IP(src=header["src"], dst=header["dst"], len=ip_pkt_len) / UDP(sport=header["sport"], dport=header["dport"])
    hexdump(pkt)
    pkt.show()
    header = str(bytes_hex(pkt))[2:-1]
    return header
```

`ip_pkt_len = 16 + payload_len` —— 把 **IP 头算成 16 字节**（实际 IPv4 头是 20 字节），也**没有加 TCP 头 20 字节**。实测：

```
HEADER: ffffffffffff0242ac11000608004500002000010000400666d50a0000010a000002c3500964000000000000000050022000af330000
IP.len field = 32  actual IP bytes = 56
frame len = 70
```

- 写入 `IP.len` = 32，真实 IP 层长度 = 56 → **IP 长度字段错误**。
- 更严重：真实 TCP 段长 = 36 字节（20 头 + 16 payload），`IP.len` 声明 32，`Ether(raw)` 重新解析时 **TCP 层直接丢失**：`IndexError: Layer ['TCP'] not found`。

这说明官方 `packet_pcap_generation` 产出的 PCAP **本身就不是一个合法的 IPv4/TCP 包**（Wireshark 能显示部分字段是宽容解析的结果，不代表合规）。

---

## 7. 当前代码能否生成具有双向通信关系的 TCP Flow？

### 7.1 结论

**不能。** 存在三重阻断：

| # | 阻断点 | 证据 |
|---|---|---|
| 1 | 生成层：所有包共用同一 header，方向恒定 | `tutorials/generation.py:49-50`，循环内 `build_header(header, packet)` 复用同一 `header` |
| 2 | 传输层：Seq 恒 0、无 ACK、无握手 | `build_header()` 未传 `seq`/`ack`，scapy 默认 0 |
| 3 | 工具层：`text2pcap`/`mergecap` 缺失，函数静默失败 | `which text2pcap` / `which mergecap` → 空 |

### 7.2 语义层说明

即使上述都修好，`flow_pcap_generation` 产出的也只是「若干独立 TCP 包的拼接」，**不是 TCP 会话**。TCP 的会话性体现在 Seq/Ack 的**因果链**上：`SYN(seq=x)` → `SYN-ACK(seq=y, ack=x+1)` → `ACK(seq=x+1, ack=y+1)` → 数据包 `seq` 连续递增、`ack` 指向对端已收字节数。`flow_pcap_generation` 对这些**一个都不维护**。

---

## 8. 哪些可以复用，哪些必须重构？

### 8.1 可复用（直接沿用，不改动）

| 资产 | 路径 | 复用方式 |
|---|---|---|
| PEFT 加载逻辑 | `tutorials/generation.py:76-87`、`inference_dual_stage.py:42-55` | `load_model()` 可直接抽到新模块的 model adapter |
| Stage1 任务理解 | `inference_dual_stage.py:96-99` | 「生成一个 IEC104 攻击流」→ 任务名匹配，可作为新任务的注册位 |
| 前缀调优训练脚本 | `dual-stage-tuning/main.py`、`trafficllm_stage1.sh`、`trafficllm_stage2.sh` | 结构化事件数据集可沿用同一套 prefix-tuning 训练流程 |
| 指令数据集格式 | `datasets/instructions/instruction.json` | 新任务指令沿用 `instruction`/`output` 格式追加即可 |
| scapy 依赖 | `requirements.txt` | PCAP 构造与解析均基于 scapy，已安装 |
| PCAP 目录约定 | `tutorials/` | 新模块独立目录，不污染原目录 |

### 8.2 必须重构（不复用，另起模块）

| 目标能力 | 现状 | 处理方式 |
|---|---|---|
| **结构化事件输出** | 模型输出十六进制串 | 新增 JSON Schema + Prompt + 解析 + 校验层（`schema.py` / `event_validator.py`） |
| **IEC104 字节编码** | 完全没有 | 新增 `apdu_encoder.py` / `asdu_encoder.py`，基于 IEC 60870-5-104 规范实现 |
| **N(S)/N(R) 状态** | 完全没有 | 新增 `protocol_state.py` |
| **TCP 会话状态** | Seq 恒 0，无握手 | 新增 `tcp_flow_builder.py`，严格按 payload 长度递增 Seq、按对端已发字节数设置 Ack |
| **PCAP 写出** | 依赖 `text2pcap`/`mergecap`（本机缺失） | 新增 `pcap_writer.py`，直接用 scapy `wrpcap()` |
| **合规性评估** | 完全没有 | 新增 `flow_validator.py` / `evaluator.py` |
| **Flow 划分** | `flow bytes` 不分流 | 新模块内自行按双向五元组分桶 |

### 8.3 明确不应改动的文件

按工程约束，以下文件**保持原样**：

```
preprocess/packet_data_preprocess.py
preprocess/flow_data_preprocess.py
preprocess/preprocess_dataset.py
preprocess/preprocess_utils.py
preprocess/specfic_dataset_utils.py
tutorials/generation.py
tutorials/config.json
config.json
dual-stage-tuning/**
models/**
datasets/**
```

---

## 9. 本机环境对方案的硬约束

以下约束直接决定了新模块的实现选择（**不是推测，均为实测**）：

1. **`text2pcap` / `mergecap` 不可用** → 原 `flow_pcap_generation` 在本机无法工作 → 新模块**必须**用 scapy `wrpcap()` 直接写 PCAP。
2. **`tshark` 不可用**（conda-forge 无此包，apt 无 root 权限）→ `flowcontainer` 的 flow 分支不可用 → 新模块**不能**依赖 `flowcontainer`；且**不能用 tshark 做验收**。
3. **`scapy.contrib.iec104` 不存在**（scapy 2.7.0 contrib 列表中无该项）。
4. **无成熟 IEC104 Python 库**：PyPI 上 `iec104` / `iec-104` / `iec60870` / `iec-60870` / `opcua-iec104` 均无发行版；`pymodbus` 3.16.1 已移除 IEC104 模块（2.5.3 的 sdist 中 `grep -rl "60870"` 亦无命中）。`pyiec104` 存在（21.6.20）但其核心是 **Windows/Linux 动态库封装**（`libx86_x64-iec104.so` + `ctypes`），且协议编解码在 C 库内部，Python 侧只暴露对象模型，**不适合做逐字节确定性编码**。
   → 结论：**必须自实现最小 IEC104 编码器**，不引入大型依赖。
5. **`fire` 未安装** → `tutorials/generation.py` 当前无法直接 `import`；新模块 CLI 用 `argparse` 实现，不引入 `fire`。
6. **`jsonschema` 4.25.0 已安装** → 可直接用于事件 Schema 校验，无需新增依赖。
7. **Wireshark 上游没有 IEC104 的测试抓包** → 经 GitHub API 枚举 `wireshark/wireshark` v4.2.0 的
   `test/captures` 目录（149 个文件），**无任何 IEC/104 相关抓包**（含 `iec104-*.pcap`）。
   因此「用 tshark 解析官方参考 PCAP 做对照」这条路**在源头就不存在**，不是网络或权限问题。
   替代方案：直接对照 Wireshark 的 **dissector 源码**（`packet-iec104.c`，已成功获取），
   它就是解析规则的权威定义——见 §9.1。

### 9.1 协议参考依据

本项目的 IEC104 字节布局**不靠记忆实现**，依据为可公开验证的权威来源：

- **Wireshark 官方 dissector `epan/dissectors/packet-iec104.c`（v4.2.0）** —— 已下载至 `/tmp/iec104_dissector.c`（117 KB，3212 行）并逐条比对：
  - `APCI_START = 0x68`、`APCI_LEN = 6`、`APDU_MIN_LEN = 4`、`APDU_MAX_LEN = 253`
  - `I_TYPE = 0`、`S_TYPE = 1`、`U_TYPE = 3`
  - `U_STARTDT_ACT 0x01`、`U_STARTDT_CON 0x02`、`U_STOPDT_ACT 0x04`、`U_STOPDT_CON 0x08`、`U_TESTFR_ACT 0x10`、`U_TESTFR_CON 0x20`
  - N(S)/N(R) 掩码：Tx `0x0000FFFE`（低 15 位），Rx `0xFFFE0000`（高 15 位）
  - COT 掩码：`F_TEST 0x80`、`F_NEGA 0x40`、`F_CAUSE 0x3F`；VSQ `F_SQ 0x80`
  - QDS 位：`OV 0x01`、`BL 0x10`、`SB 0x20`、`NT 0x40`、`IV 0x80`
  - SIQ 位：`SPI 0x01`、`BL 0x10`、`SB 0x20`、`NT 0x40`、`IV 0x80`
  - ASDU 头长：`TypeID(1) + VSQ(1) + COT(1) + OA(1) + CA(2)`，IOA 3 字节（IEC104 固定值）
  - I-frame 固定：CA=2 字节、IOA=3 字节、COT=2 字节
  - Scaled value = 2 字节小端有符号；Normalized value = 2 字节小端有符号 /32768；Short float = 4 字节 IEEE754 小端
  - `asdu_length[]` 元素长度表（本模块已实现的 11 个 TypeID 全部逐条吻合）
  - 命令字节掩码：`hf_sco_qu = 0x7C`、`hf_dco_qu = 0x7C`（QL 占 bit2-6）、`hf_sco_se = hf_dco_se = 0x80`
  - 累计量标志：`hf_bcr_sq = 0x1F`、`hf_bcr_cy = 0x20`、`hf_bcr_ca = 0x40`、`hf_bcr_iv = 0x80`
  - 总召唤命令：`case C_IC_NA_1: get_QOI(tvb, &offset, trSignal);` —— QOI 是 IOA 之后的独立 1 字节
- **Wireshark `epan/proto.c` / `epan/proto.h`（v4.2.0）** —— 用于确认掩码的**移位语义**：
  - `hfinfo_bitshift(hfinfo) = ws_ctz(hfinfo->bitmask)`，即右移量为掩码最低置位的索引
  - `proto_tree_add_item_ret_uint()` 实际执行 `retval = (raw & bitmask) >> hfinfo_bitshift()`
  - 三个掩码的 `ws_ctz` 分别为 1 / 17 / 2，与本模块的 N(S)/N(R)/U 功能码右移量完全一致
- **`pyiec104` 21.6.20（`libiec104` C 库，FreyrSCADA）** —— **独立第二来源**，语义级交叉校验：
  - 安装：`pip install pyiec104==21.6.20`（PyPI 可达；GitHub raw 在本机被限流，故改走 PyPI CDN）
  - `eIEC870TypeID` —— TypeID 取值逐项吻合：`M_SP_NA_1=1`、`M_DP_NA_1=3`、`M_ME_NA_1=9`、
    `M_ME_NB_1=11`、`M_ME_NC_1=13`、`M_IT_NA_1=15`、`C_SC_NA_1=45`、`C_DC_NA_1=46`、
    `C_SE_NA_1=48`、`C_SE_NB_1=49`、`C_IC_NA_1=100`
  - `eIEC870COTCause` —— COT 原因码逐项吻合：`PERCYC=1 … ACTTERM=10`，
    以及总召唤相关 `INROGEN=20`（总召唤）、`INRO1=21 … INRO16=36`（组召唤）
  - QOI 语义 —— `INROGEN=20` 正是 IEC 60870-5-101 §7.2.6.22 的
    「召唤限定词 QOI = 20（总召唤）」，**证实**了本模块把 QOI 放在 IOA 之后
    独立 1 字节、且总召唤取 20 的实现正确
  - `eIEC870QualityFlags`（`IV 0x0001`、`NT 0x0002`、`SB 0x0004`、`BL 0x0008`、
    `OV 0x0010`）与 dissector 的线路字节掩码（`IV 0x80`、`NT 0x40`、
    `SB 0x20`、`BL 0x10`、`OV 0x01`）**方向相反**——但这**不是冲突**：
    前者是 libiec104 的**内部 API 枚举**（供 C 回调使用），
    后者是**线路字节**布局。本模块采用线路字节布局，与 dissector 一致。

两个来源在 COT 数值与 ASDU 字段顺序上一致。

> **对照 dissector 源码的实际收益**：在拿到 `packet-iec104.c` 源码之前，
> 本模块的元素编码依据标准文字描述实现，比对后发现并修复了 **4 处真实协议缺陷**
> （详见 `IEC104_GENERATION_DESIGN.md` §3.3.1）：`C_IC_NA_1` 缺 QOI 字节、
> SCO 的 QL 位偏移 1 bit、SIQ/DIQ 品质位被静默丢弃、BCR 标志位位置错误。
> 其中前两项直接改变线路字节布局——说明「实现与自研校验器互相印证」不足以
> 保证协议正确，必须与**独立实现**逐字节对照。

> **为什么用 dissector 源码而不是参考 PCAP**：原本计划用 Wireshark 官方
> `test/captures/iec104-1.pcap` 做端到端对照，但经 GitHub API 枚举 v4.2.0 的
> `test/captures` 目录全部 149 个文件后确认：**上游根本没有 IEC104 测试抓包**，
> 反复下载失败是「文件不存在」而非网络问题。dissector 源码本身就是解析规则的
> 权威定义，且可**离线、逐字节**对照（`verify_against_dissector.py`，68 个检查项），
> 比依赖一个抓包文件更严谨。

### 9.2 三角验证：Wireshark dissector × pyiec104

单一来源只能证明「与某个实现一致」，不能排除「三者共同犯错」。
本模块因此接入**两个相互独立**的来源：

| 层 | 来源 | 粒度 | 检查项 | 脚本 |
|---|---|---|---|---|
| 字节级 | Wireshark `packet-iec104.c` v4.2.0 | 位/掩码/字段顺序 | 68 | `verify_against_dissector.py` |
| 语义级 | pyiec104 21.6.20（libiec104） | TypeID/COT/QOI 取值 | 29 | `verify_against_pyiec104.py` |

合并运行：

```bash
python3 -m iec104_generation.verify_against_dissector
#   检查项数: 68
#   其中 pyiec104 语义对照: 29 项
#   失败数:   0
```

**pyiec104 一节是可选的**：未安装 `pyiec104` 时自动跳过并以退出码 0 结束，
不影响 CI。安装方式 `pip install pyiec104==21.6.20`。

**反向回归已验证**：把本模块的 `CotCause.INROGEN` 从 20 篡改为 21 后，
检查立刻报出 2 条失败：

```
- COT INROGEN 不一致: 本模块 21 vs pyiec104 20
- 总召唤语义不一致: COT.INROGEN=21 vs QOI(总召唤)=20
```

这证明检查是**有效的**，而不是「永远通过」的摆设。

**未能完成的一环（如实记录）**：原计划让真实的 pyiec104 客户端连本模块的
PCAP 做端到端抓包对照，但 `libiec104` 随 PyPI 分发的是 **Trial 版**
（`IEC104GetLibraryLicenseInfo()` 返回
`"Trial - FreyrSCADA Embedded Solution Pvt Ltd"`），
`IEC104Create()` 直接返回 `-4502`，无法建立连接：

```
strings libx86_x64-iec104.so | grep -i trial
  IEC104_APP_ERRORVALUE_TRIAL_EXPIRED
  Point Count exceeds 100, reconfigure the point list / Trial software expired
```

因此**「真实第三方客户端解析本模块产出的 PCAP」这一层仍然缺失**。
这不影响当前结论的依据强度（两个独立来源的离线逐字节对照已覆盖全部
协议布局），但它确实是一个未被关闭的缺口；补上它需要一个 Trial 有效期内的
`libiec104` 授权版本，或改用其他可自由分发的 IEC104 栈。

---

## 10. 审查结论汇总

| # | 结论 | 严重度 |
|---|---|---|
| 1 | 训练数据为 JSONL `{instruction, output}`，流量以明文字符串承载，无结构化协议字段 | 架构性 |
| 2 | Header 生成产出 dict 字面量，靠 `replace("'", "\"")` 解析，无容错 | 高 |
| 3 | `flow bytes` **完全不划分五元组**，整个 pcap 拼成一条记录 | 架构性 |
| 4 | `payload bytes` 只取 `extension.values()[0]`，**丢弃反向方向** | 高 |
| 5 | `flow sequence` / `payload bytes` 依赖 tshark，本机不可用 | 高（环境） |
| 6 | 仓库内**不存在任何 flow 级训练数据集与 checkpoint** | 架构性 |
| 7 | 训练路径只调用 `flow bytes`（默认值），另两个分支从未被使用 | 高 |
| 8 | 推理入口硬编码 `packet_pcap_generation()`，`flow_pcap_generation()` 无调用点 | 高 |
| 9 | `flow_pcap_generation()` 所有包共用同一 header，方向恒定，Seq 恒 0，无握手/ACK/FIN | 架构性 |
| 10 | `build_header()` 的 `IP.len` 计算错误（16 字节头、漏加 TCP 头），导致 IP 长度字段错误且 TCP 层无法被正确解析 | 高 |
| 11 | 依赖 `text2pcap`/`mergecap`/`tshark`/`fire`/`flowcontainer` 等本机缺失的外部程序或包 | 高（环境） |
| 12 | 项目内**不存在任何 IEC104 相关代码**（全仓 grep `iec104|ASDU|APDU` 仅命中无关数字） | 事实 |

**总体判断**：TrafficLLM 适合作为「结构化攻击事件生成」的 LLM 前端，但**必须**在其之上新增独立的 IEC104 协议层（编码 / 状态机 / PCAP 构造 / 合规评估）。原项目核心文件保持不动。

---

## 11. 后续文档

- 架构设计：`docs/IEC104_GENERATION_DESIGN.md`
- 本报告：`docs/IEC104_TRAFFICLLM_AUDIT.md`
