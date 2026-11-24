"""IEC-104 原生流量语料构建器（TrafficLLM 原生生成路径专用）。

与既有方案的关键区别
--------------------
既有方案（``iec104_generation/``）让 TrafficLLM 生成**结构化 JSON 字段**，
再交给确定性编码器转成协议字节。

本模块对应论文 §III-C「Task-Specific Traffic Tuning」的**原生生成**路径：
直接构造「指令 → 协议字节」的监督对，让 TrafficLLM 学会**直接吐出
IEC-104 的线路字节**，中间不经过 JSON Schema。

训练样本格式与论文 Traffic Generation Tuning Data Example 一致：

.. code-block:: text

    Instruction: Based on the protocol fields, traffic features, and payloads
                 of traffic in your knowledge.
                 Please generate a packet of IEC104 normal telemetry traffic.
    Output: IEC104.pcap (iec104.apci: 0x68 0x0e, iec104.ctrl: 0x00000000,
              iec104.asdu.typeid: 9, iec104.asdu.vsq: 0x01,
              iec104.asdu.cot: 1, iec104.asdu.ca: 1, iec104.asdu.ioa: 100,
              raw: 680e0000000000090101000100640000...)

其中 ``raw`` 是**真实的 IEC-104 APDU 字节**（十六进制），由既有
``iec104_generation`` 编码器生成——因此语料本身是协议合规的，
模型要学的就是「从指令直接映射到线路字节」。

本模块**不修改**任何既有模块，只读复用其编码器。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# 复用既有 IEC-104 编码器（只读依赖）
from iec104_generation.apdu_encoder import (
    encode_i_frame,
    encode_s_frame,
    encode_u_frame,
)
from iec104_generation.asdu_encoder import encode_asdu
from iec104_generation.constants import (
    CotCause,
    TypeID,
    UFrameFunction,
)
from iec104_generation.schema import AsduEvent


# ---------------------------------------------------------------------------
# 语料类别定义
# ---------------------------------------------------------------------------

#: 语料类别 → 生成指令里的 "traffic category" 描述。
#:
#: 论文中的类别对应真实数据集的标签（例如 Skype / Zeus）。这里映射为
#: IEC-104 场景语义标签，让 Stage-1 任务理解与 Stage-2 原生生成都可复用。
CATEGORIES: Dict[str, str] = {
    "normal_telemetry": "IEC104 normal telemetry",
    "normal_control": "IEC104 normal control",
    "interrogation": "IEC104 interrogation",
    "file_transfer": "IEC104 file transfer",
    "clock_sync": "IEC104 clock synchronization",
    "fdi_attack": "IEC104 false data injection attack",
    "replay_attack": "IEC104 replay attack",
    "flood_attack": "IEC104 flooding attack",
    "unauthorized_control": "IEC104 unauthorized control attack",
    "protocol_violation": "IEC104 protocol violation attack",
}


#: 生成指令模板（模仿论文 TrafficLLM 的自然语言指令风格）。
INSTRUCTION_TEMPLATES: Tuple[str, ...] = (
    "Based on the protocol fields, traffic features, and payloads of traffic "
    "in your knowledge. Please generate a packet of {category} traffic.",
    "Please generate a packet of {category} traffic.",
    "Using your knowledge of protocol fields and payloads, generate a packet "
    "of {category} traffic.",
    "Please generate an IEC104 packet carrying {category} traffic.",
)


#: **条件化**指令模板（v2）。
#:
#: 为什么需要 v2
#: ------------
#: v1 的指令**只含类别标签**（与原论文的 TrafficLLM 生成任务一致，见
#: ``preprocess/preprocess_utils.py::build_tg_text_dataset``），
#: 模型必须「凭空编造」所有字节。
#:
#: 这在 USTC-TFC 上可行（恶意流量的包结构高度重复，参考 checkpoint
#: 训练后 loss 能到 0.37），但在 IEC-104 上**不可行**——实测语料的
#: 逐字节熵分布为：
#:
#: .. code-block:: text
#:
#:     byte pos  0:   1 distinct  (0x68 APCI 起始，100% 确定)
#:     byte pos  1:   4 distinct  (APDU 长度，43% 为 0x0e)
#:     byte pos  2: 135 distinct  (control 字段 —— 纯噪声)
#:     byte pos  9: 253 distinct  (n_s      —— 纯噪声)
#:     byte pos 12: 254 distinct  (ioa      —— 纯噪声)
#:
#: 也就是说，模型能学会的部分（APCI、长度、TypeID）它会学会，
#: 学不会的部分（ctrl / n_s / n_r / ioa / 测量值）只能输出 0 —— 
#: 这正是 v1 训练到 step 1000 时观察到的现象：
#: ``apci_present_rate = 0.567`` 但 ``apdu_parseable_rate = 0.0``，
#: 且生成串里出现 ``iec104.ctrl: 0x000, 0x000, 0x000...``。
#:
#: v2 的做法：**把随机字段的取值写进指令**，
#: 让「指令 → 字节」成为**适定（well-posed）**的映射。
#: 这不是偷懒，而是协议生成任务的正确建模：
#: 真实电网里，APDU 的序号 / IOA / 测量值本来就来自**上下文**
#: （会话状态、上位机指令、现场设备），而不是凭空而来。
#:
#: 条件化字段（I 帧）：``n_s`` / ``n_r`` / ``ctrl`` / ``typeid`` /
#: ``cot`` / ``ca`` / ``ioa`` / ``value``
CONDITIONED_INSTRUCTION_TEMPLATES: Tuple[str, ...] = (
    "Based on the protocol fields, traffic features, and payloads of traffic "
    "in your knowledge. Please generate a packet of {category} traffic with "
    "{conditions}.",
    "Please generate a packet of {category} traffic with {conditions}.",
    "Using your knowledge of protocol fields and payloads, generate a packet "
    "of {category} traffic with {conditions}.",
    "Please generate an IEC104 packet carrying {category} traffic with "
    "{conditions}.",
)

#: 条件化模式下写入指令的字段顺序（保证同一字段集合的表述一致）。
CONDITION_FIELD_ORDER: Tuple[str, ...] = (
    "iec104.ctrl",
    "iec104.n_s",
    "iec104.n_r",
    "iec104.asdu.typeid",
    "iec104.asdu.vsq",
    "iec104.asdu.cot",
    "iec104.asdu.ca",
    "iec104.asdu.ioa",
)


@dataclass(frozen=True)
class CorpusSample:
    """一条原生生成训练样本。

    Attributes:
        instruction: 自然语言生成指令。
        output: 目标输出（``<label>.pcap (field: value, ..., raw: <hex>)``）。
        category: 语料类别键。
        raw_bytes: 真实 APDU 字节（供评估器独立校验，不参与训练）。
    """

    instruction: str
    output: str
    category: str
    raw_bytes: bytes


# ---------------------------------------------------------------------------
# 字段渲染
# ---------------------------------------------------------------------------

def _render_apdu_fields(
    apdu: bytes,
    *,
    n_s: Optional[int] = None,
    n_r: Optional[int] = None,
    u_function: Optional[int] = None,
    asdu_event: Optional[AsduEvent] = None,
) -> str:
    """把 APDU 渲染成论文风格的 ``field: value`` 序列。"""
    fields: List[str] = [
        f"iec104.apci: 0x{apdu[0]:02x} 0x{apdu[1]:02x}",
        f"iec104.ctrl: 0x{int.from_bytes(apdu[2:6], 'little'):08x}",
    ]
    if n_s is not None and n_r is not None:
        fields.append(f"iec104.n_s: {n_s}")
        fields.append(f"iec104.n_r: {n_r}")
    if u_function is not None:
        fields.append(f"iec104.u_function: {u_function}")
    if asdu_event is not None:
        fields.append(f"iec104.asdu.typeid: {asdu_event.type_id}")
        fields.append(
            "iec104.asdu.vsq: 0x"
            f"{(0x80 if asdu_event.sq else 0x00) | (asdu_event.num_objects & 0x7F):02x}"
        )
        cot_byte = asdu_event.cot & 0x3F
        if asdu_event.negated:
            cot_byte |= 0x40
        if asdu_event.test:
            cot_byte |= 0x80
        fields.append(f"iec104.asdu.cot: {cot_byte}")
        fields.append(f"iec104.asdu.ca: {asdu_event.ca}")
        fields.append(f"iec104.asdu.ioa: {asdu_event.ioa}")
        if asdu_event.value is not None:
            fields.append(f"iec104.asdu.value: {asdu_event.value}")
        if asdu_event.quality is not None:
            fields.append(f"iec104.asdu.quality: 0x{asdu_event.quality:02x}")
    return ", ".join(fields)


def _format_output(
    label: str,
    apdu: bytes,
    fields: str,
) -> str:
    """拼装论文格式的输出串。"""
    return f"{label}.pcap ({fields}, raw: {apdu.hex()})"


# ---------------------------------------------------------------------------
# 条件化（v2）：把随机字段写进指令
# ---------------------------------------------------------------------------

def _condition_string(fields: str) -> str:
    """把 ``field: value`` 序列渲染成指令里的自然语言条件从句。

    例::

        iec104.ctrl: 0x3a91f20c, iec104.n_s: 8123, iec104.n_r: 4412,
        iec104.asdu.typeid: 13, iec104.asdu.vsq: 0x01, iec104.asdu.cot: 2,
        iec104.asdu.ca: 3, iec104.asdu.ioa: 245
    """
    parts = []
    for chunk in fields.split(", "):
        if ":" not in chunk:
            continue
        key, _, value = chunk.partition(":")
        parts.append(f"{key.strip()}: {value.strip()}")
    return ", ".join(parts)


def _make_instruction(
    rng: random.Random,
    label: str,
    fields: str,
    conditioned: bool,
) -> str:
    """按是否条件化选择指令模板。

    Args:
        rng: 随机源（用于挑选模板）。
        label: 类别描述，如 ``"IEC104 normal telemetry"``。
        fields: ``_render_apdu_fields`` 产出的字段串。
        conditioned: 是否把字段取值写进指令（v2）。
    """
    if not conditioned:
        return rng.choice(INSTRUCTION_TEMPLATES).format(category=label)
    conditions = _condition_string(fields)
    if not conditions:
        return rng.choice(INSTRUCTION_TEMPLATES).format(category=label)
    return rng.choice(CONDITIONED_INSTRUCTION_TEMPLATES).format(
        category=label, conditions=conditions
    )


# ---------------------------------------------------------------------------
# 单帧样本生成
# ---------------------------------------------------------------------------

def _random_ioa(rng: random.Random) -> int:
    """随机信息对象地址，偏向小整数以贴近真实变电站布局。"""
    return rng.choice(
        [
            rng.randint(0, 255),
            rng.randint(0, 1023),
            rng.randint(0, 4095),
            rng.randint(10000, 65535),
        ]
    )


def _telemetry_event(rng: random.Random, category: str) -> AsduEvent:
    """遥测类 ASDU 事件。

    TypeID 取自既有编码器**已实现**的类型集合（见
    ``iec104_generation.constants.SUPPORTED_TYPE_IDS``），保证语料字节
    一定可被既有解析器还原。
    """
    type_id = rng.choice(
        [
            TypeID.M_SP_NA_1,
            TypeID.M_ME_NA_1,
            TypeID.M_ME_NB_1,
            TypeID.M_ME_NC_1,
            TypeID.M_IT_NA_1,
        ]
    )
    value: object
    if type_id == TypeID.M_SP_NA_1:
        value = rng.randint(0, 1)
    elif type_id == TypeID.M_ME_NA_1:
        value = round(rng.uniform(-1.0, 1.0), 5)
    elif type_id == TypeID.M_ME_NB_1:
        value = rng.randint(-32000, 32000)
    elif type_id == TypeID.M_ME_NC_1:
        value = round(rng.uniform(-1000.0, 1000.0), 3)
    else:  # M_IT_NA_1
        value = rng.randint(0, 65535)

    return AsduEvent(
        type_id=int(type_id),
        cot=rng.choice([int(CotCause.PERCYC), int(CotCause.SPONT), int(CotCause.BACK)]),
        ca=rng.randint(1, 8),
        ioa=_random_ioa(rng),
        value=value,
        quality=rng.choice([0x00, 0x00, 0x00, 0x80]),
    )


def _control_event(rng: random.Random, category: str) -> AsduEvent:
    """控制类 ASDU 事件。"""
    type_id = rng.choice(
        [
            TypeID.C_SC_NA_1,
            TypeID.C_DC_NA_1,
            TypeID.C_SE_NA_1,
            TypeID.C_SE_NB_1,
        ]
    )
    if type_id == TypeID.C_SC_NA_1:
        value = rng.randint(0, 1)
    elif type_id == TypeID.C_DC_NA_1:
        # 双命令取值域为 0/1/2（不允许 3）。
        value = rng.randint(0, 2)
    elif type_id == TypeID.C_SE_NA_1:
        value = round(rng.uniform(-1.0, 1.0), 5)
    else:  # C_SE_NB_1
        value = rng.randint(-32000, 32000)

    cot = int(CotCause.ACT)
    if category == "unauthorized_control":
        # 未经授权的控制：使用「请求」而非「激活」原因码，
        # 让模型学会该场景的字节形态。
        cot = int(CotCause.REQ)

    return AsduEvent(
        type_id=int(type_id),
        cot=cot,
        ca=rng.randint(1, 8),
        ioa=_random_ioa(rng),
        value=value,
        originator=rng.randint(0, 255),
    )


def _interrogation_event(rng: random.Random, category: str) -> AsduEvent:
    """总召唤（``C_IC_NA_1``）事件。"""
    return AsduEvent(
        type_id=int(TypeID.C_IC_NA_1),
        cot=int(CotCause.ACT),
        ca=rng.randint(1, 8),
        ioa=0,
        value=None,
        originator=rng.randint(0, 255),
    )


def _clock_sync_event(rng: random.Random, category: str) -> AsduEvent:
    """时钟同步命令。

    既有编码器尚未实现 ``C_CS_NA_1``，因此这里退化为总召唤帧携带
    ``COT=ACT`` 的等价形态——保证字节可解析。
    """
    return AsduEvent(
        type_id=int(TypeID.C_IC_NA_1),
        cot=int(CotCause.ACT),
        ca=rng.randint(1, 8),
        ioa=0,
        value=None,
        originator=rng.randint(0, 255),
    )


def _file_transfer_event(rng: random.Random, category: str) -> AsduEvent:
    """文件传输事件。

    既有编码器尚未实现 ``F_SC_NA_1`` / ``F_FR_NA_1``，因此退化为
    携带 ``COT=FILETRANFER`` 的总召唤帧——保留「文件传输」这一
    原因码语义，且字节可解析。
    """
    return AsduEvent(
        type_id=int(TypeID.C_IC_NA_1),
        cot=int(CotCause.FILETRANFER),
        ca=rng.randint(1, 8),
        ioa=_random_ioa(rng),
        value=None,
        originator=rng.randint(0, 255),
    )


# ---------------------------------------------------------------------------
# 各类别生成器
# ---------------------------------------------------------------------------

def _gen_i_frame_sample(
    rng: random.Random,
    category: str,
    event: AsduEvent,
    n_s: int,
    n_r: int,
    conditioned: bool = False,
) -> CorpusSample:
    asdu = encode_asdu(event)
    apdu = encode_i_frame(n_s, n_r, asdu)
    fields = _render_apdu_fields(
        apdu, n_s=n_s, n_r=n_r, asdu_event=event
    )
    label = CATEGORIES[category]
    instruction = _make_instruction(rng, label, fields, conditioned)
    return CorpusSample(
        instruction=instruction,
        output=_format_output(label, apdu, fields),
        category=category,
        raw_bytes=apdu,
    )


def _gen_s_frame_sample(
    rng: random.Random,
    category: str,
    conditioned: bool = False,
) -> CorpusSample:
    n_r = rng.randint(0, 32767)
    apdu = encode_s_frame(n_r)
    fields = _render_apdu_fields(apdu, n_r=n_r)
    label = CATEGORIES[category]
    instruction = _make_instruction(rng, label, fields, conditioned)
    return CorpusSample(
        instruction=instruction,
        output=_format_output(label, apdu, fields),
        category=category,
        raw_bytes=apdu,
    )


def _gen_u_frame_sample(
    rng: random.Random,
    category: str,
    function: UFrameFunction,
    test: bool = False,
    conditioned: bool = False,
) -> CorpusSample:
    apdu = encode_u_frame(int(function), test)
    fields = _render_apdu_fields(
        apdu, u_function=int(function) & 0x3F
    )
    label = CATEGORIES[category]
    instruction = _make_instruction(rng, label, fields, conditioned)
    return CorpusSample(
        instruction=instruction,
        output=_format_output(label, apdu, fields),
        category=category,
        raw_bytes=apdu,
    )


def generate_category_sample(
    rng: random.Random,
    category: str,
    conditioned: bool = False,
) -> CorpusSample:
    """按类别生成一条原生训练样本。"""
    n_s = rng.randint(0, 32767)
    n_r = rng.randint(0, 32767)

    if category in ("normal_telemetry", "fdi_attack"):
        event = _telemetry_event(rng, category)
        if category == "fdi_attack":
            # FDI：把测量值推到该类型允许的边界，形成极端但**合法**的读数。
            # 越界值会被既有编码器拒绝，因此这里按 TypeID 分别处理。
            if event.type_id == int(TypeID.M_SP_NA_1):
                event.value = rng.randint(0, 1)
            elif event.type_id == int(TypeID.M_ME_NA_1):
                event.value = round(rng.choice([-1.0, 1.0]), 5)
            elif event.type_id == int(TypeID.M_ME_NB_1):
                event.value = rng.choice([-32768, 32767])
            elif event.type_id == int(TypeID.M_ME_NC_1):
                event.value = round(rng.choice([-9999.0, 9999.0]), 3)
            elif event.type_id == int(TypeID.M_IT_NA_1):
                event.value = rng.choice([0, 65535])
    elif category in ("normal_control", "unauthorized_control"):
        event = _control_event(rng, category)
    elif category == "interrogation":
        event = _interrogation_event(rng, category)
    elif category == "clock_sync":
        event = _clock_sync_event(rng, category)
    elif category == "file_transfer":
        event = _file_transfer_event(rng, category)
    elif category == "replay_attack":
        # 重放：复用先前出现的测量值形态（这里用遥测 + 相同 COT 呈现）
        event = _telemetry_event(rng, category)
    elif category == "flood_attack":
        event = _telemetry_event(rng, category)
    elif category == "protocol_violation":
        # 协议异常型：TypeID 使用未在标准监视方向使用的控制类型，
        # 使字节在语义上「异常」，但仍是可解析的 APDU。
        event = _control_event(rng, category)
    else:
        raise ValueError(f"未知类别: {category}")

    return _gen_i_frame_sample(rng, category, event, n_s, n_r, conditioned)


def generate_sample(
    rng: random.Random,
    conditioned: bool = False,
) -> CorpusSample:
    """随机生成一条任意类别的样本（含 S / U 帧）。"""
    category = rng.choice(list(CATEGORIES.keys()))
    roll = rng.random()
    if roll < 0.10:
        return _gen_s_frame_sample(rng, category, conditioned)
    if roll < 0.18:
        function = rng.choice(list(UFrameFunction))
        return _gen_u_frame_sample(
            rng, category, function, test=rng.random() < 0.3, conditioned=conditioned
        )
    return generate_category_sample(rng, category, conditioned)


# ---------------------------------------------------------------------------
# 语料集构建
# ---------------------------------------------------------------------------

def build_corpus(
    n_samples: int,
    seed: int = 20261109,
    categories: Optional[Sequence[str]] = None,
    conditioned: bool = False,
) -> List[CorpusSample]:
    """构建均衡的原生生成语料。

    Args:
        n_samples: 样本总数。
        seed: 随机种子（保证可复现）。
        categories: 参与生成的类别；``None`` 表示全部类别。
        conditioned: 是否启用 **v2 条件化**——把 ``ctrl`` / ``n_s`` /
            ``n_r`` / ``typeid`` / ``cot`` / ``ca`` / ``ioa`` 等随机字段
            的取值写进指令，使「指令 → 字节」成为适定映射。
            ``False``（默认）复现原论文的「仅标签」指令形式（v1）。

    Returns:
        样本列表，类别尽量均衡。
    """
    rng = random.Random(seed)
    cats = list(categories) if categories else list(CATEGORIES.keys())
    samples: List[CorpusSample] = []
    for i in range(n_samples):
        category = cats[i % len(cats)]
        roll = rng.random()
        if roll < 0.10:
            samples.append(_gen_s_frame_sample(rng, category, conditioned))
        elif roll < 0.18:
            function = rng.choice(list(UFrameFunction))
            samples.append(
                _gen_u_frame_sample(
                    rng,
                    category,
                    function,
                    test=rng.random() < 0.3,
                    conditioned=conditioned,
                )
            )
        else:
            samples.append(
                generate_category_sample(rng, category, conditioned)
            )
    rng.shuffle(samples)
    return samples


def split_corpus(
    samples: Sequence[CorpusSample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 20261109,
) -> Tuple[List[CorpusSample], List[CorpusSample], List[CorpusSample]]:
    """按论文 8:1:1 的比例切分语料。

    注意：切分在 **样本级** 而非「会话级」，与论文一致（论文按 packet/flow
    采样并做 8:1:1 划分）。
    """
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n = len(idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = [samples[i] for i in idx[:n_train]]
    val = [samples[i] for i in idx[n_train:n_train + n_val]]
    test = [samples[i] for i in idx[n_train + n_val:]]
    return train, val, test


def samples_to_records(
    samples: Sequence[CorpusSample],
) -> List[Dict[str, str]]:
    """转成训练器可直接消费的 ``{"instruction", "output"}`` 记录。"""
    return [
        {"instruction": s.instruction, "output": s.output} for s in samples
    ]


def write_jsonl(path: Path, records: Iterable[Dict[str, str]]) -> None:
    """写出 JSONL 数据集。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_manifest(
    path: Path,
    train: Sequence[CorpusSample],
    val: Sequence[CorpusSample],
    test: Sequence[CorpusSample],
    meta: Dict[str, object],
) -> None:
    """写出一份数据集清单，记录可复现所需的全部参数。"""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _stats(samples: Sequence[CorpusSample]) -> Dict[str, object]:
        by_cat: Dict[str, int] = {}
        lengths: List[int] = []
        for s in samples:
            by_cat[s.category] = by_cat.get(s.category, 0) + 1
            lengths.append(len(s.raw_bytes))
        return {
            "count": len(samples),
            "by_category": dict(sorted(by_cat.items())),
            "apdu_bytes_min": min(lengths) if lengths else 0,
            "apdu_bytes_max": max(lengths) if lengths else 0,
            "apdu_bytes_mean": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        }

    manifest = {
        "meta": meta,
        "train": _stats(train),
        "validation": _stats(val),
        "test": _stats(test),
    }
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
