"""IEC-104 **APCI 头生成**语料构建器（v3 架构）。

与 :mod:`iec104_native.corpus_builder`（v1/v2）的根本区别
=========================================================

v1/v2 让模型生成**完整的 APDU**（APCI + ASDU）。实测（ckpt-7000，
100 样本）结果为 ``apci_valid_rate = 0.0`` —— 原因是模型被迫生成
15 位随机数（N(S)/N(R)）、24 位 IOA、浮点测量值这些**高熵字段**，
学不会的字段退化成 ``0x00`` 刷屏，把 token 预算耗尽，
``raw:`` 字段从未被输出。

v3 把模型的任务**收缩到 APCI 头这 6 个字节**：

======================  ================================================
字段                    谁负责
======================  ================================================
``APCI[0] = 0x68``     **模型**（IEC-104 的唯一签名）
``APCI[1] = 长度``      规则回填（``= 4 + len(ASDU)``，纯算术）
``APCI[2..5]`` 帧类型  **模型**（bit0-1）+ U 功能码（bit2-7）
``N(S)`` / ``N(R)``     占位 0，组流时由 ``protocol_state.py`` 覆盖
ASDU 全部字段           **规则随机**（结构合法，语义不保证）
======================  ================================================

这与原始 TrafficLLM **同构**：原始方案模型生成 IP/TCP 头的语义字段
（src/dst/proto/sport/dport），scapy 负责重算 IP 长度与 TCP 校验和；
本方案模型生成 APCI 的语义字段，拼接器负责重算长度字段。

详见 ``docs/IEC104_APCI_HEADER_GENERATION_PLAN.md``。
"""

from __future__ import annotations

import json
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# 复用既有 IEC-104 编码器 / 常量（只读依赖）
from iec104_generation.apdu_encoder import _pack_control
from iec104_generation.asdu_encoder import encode_asdu
from iec104_generation.constants import (
    APDU_LENGTH_FIELD_COVERAGE,
    APCI_LEN,
    APCI_START,
    ApduType,
    CotCause,
    SUPPORTED_TYPE_IDS,
    TypeID,
    UFrameFunction,
    U_FRAME_TEST_BIT,
)
from iec104_generation.schema import AsduEvent


# ---------------------------------------------------------------------------
# 类别定义
# ---------------------------------------------------------------------------

#: 语料类别 → 指令里的场景描述。
#:
#: 前 10 类沿用 v1/v2（保持跨版本可比），新增 ``u_frame_control``
#: 以覆盖 U 帧的 6 种功能码（v1/v2 里 U 帧只占 8%，且功能码覆盖不全）。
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
    "u_frame_control": "IEC104 unnumbered control frame",
}

#: 生成指令模板（论文风格）。
INSTRUCTION_TEMPLATES: Tuple[str, ...] = (
    "Based on the protocol fields, traffic features, and payloads of traffic "
    "in your knowledge. Please generate a packet of {category} traffic.",
    "Please generate a packet of {category} traffic.",
    "Using your knowledge of protocol fields and payloads, generate a packet "
    "of {category} traffic.",
    "Please generate an IEC104 packet carrying {category} traffic.",
)

#: U 帧类别专用的指令模板（显式说明功能码，帮助模型学会 U 帧语义）。
U_FRAME_TEMPLATES: Tuple[str, ...] = (
    "Please generate an IEC104 {u_desc} control frame.",
    "Please generate a packet of {category} traffic ({u_desc}).",
    "Using your knowledge of protocol fields and payloads, generate an IEC104 "
    "{u_desc} control frame.",
    "Based on the protocol fields, traffic features, and payloads of traffic "
    "in your knowledge. Please generate an IEC104 {u_desc} control frame.",
)

#: U 帧功能码 → 人类可读描述。
U_FUNCTION_DESCRIPTIONS: Dict[int, str] = {
    int(UFrameFunction.STARTDT_ACT): "STARTDT activation",
    int(UFrameFunction.STARTDT_CON): "STARTDT confirmation",
    int(UFrameFunction.STOPDT_ACT): "STOPDT activation",
    int(UFrameFunction.STOPDT_CON): "STOPDT confirmation",
    int(UFrameFunction.TESTFR_ACT): "TESTFR activation",
    int(UFrameFunction.TESTFR_CON): "TESTFR confirmation",
}

#: 帧类型 → 指令里的可读名称。
FRAME_TYPE_NAMES: Dict[int, str] = {
    int(ApduType.I): "I",
    int(ApduType.S): "S",
    int(ApduType.U): "U",
}


# ---------------------------------------------------------------------------
# 随机 ASDU 生成器
# ---------------------------------------------------------------------------

def _random_value(rng: random.Random, type_id: int) -> Optional[object]:
    """按 TypeID 返回**合法的**随机业务值。

    各 TypeID 的元素编码器对 value 的类型/取值域有约束
    （见 ``iec104_generation.asdu_encoder._encode_element``），
    直接随机填会大量失败（实测 ``ok=27/300``）。

    取值域表（实测自 ``_encode_element``）：

    ==================  ===================================
    TypeID              value 取值域
    ==================  ===================================
    ``M_SP_NA_1``       ``randint(0, 1)``
    ``M_DP_NA_1``       ``randint(0, 3)``
    ``M_ME_NA_1``       ``uniform(-1, 1)``
    ``M_ME_NB_1``       ``randint(-32000, 32000)``
    ``M_ME_NC_1``       ``uniform(-1000, 1000)``
    ``M_IT_NA_1``       ``randint(0, 65535)``
    ``C_SC_NA_1``       ``randint(0, 1)``
    ``C_DC_NA_1``       ``randint(0, 2)``（**不允许 3**）
    ``C_SE_NA_1``       ``uniform(-1, 1)``
    ``C_SE_NB_1``       ``randint(-32000, 32000)``
    ``C_IC_NA_1``       ``None``（元素区是 1 字节 QOI）
    ==================  ===================================
    """
    if type_id == int(TypeID.M_SP_NA_1):
        return rng.randint(0, 1)
    if type_id == int(TypeID.M_DP_NA_1):
        return rng.randint(0, 3)
    if type_id == int(TypeID.M_ME_NA_1):
        return round(rng.uniform(-1.0, 1.0), 5)
    if type_id == int(TypeID.M_ME_NB_1):
        return rng.randint(-32000, 32000)
    if type_id == int(TypeID.M_ME_NC_1):
        return round(rng.uniform(-1000.0, 1000.0), 3)
    if type_id == int(TypeID.M_IT_NA_1):
        return rng.randint(0, 65535)
    if type_id == int(TypeID.C_SC_NA_1):
        return rng.randint(0, 1)
    if type_id == int(TypeID.C_DC_NA_1):
        # 双命令取值域是 0/1/2，**不允许 3**。
        return rng.randint(0, 2)
    if type_id == int(TypeID.C_SE_NA_1):
        return round(rng.uniform(-1.0, 1.0), 5)
    if type_id == int(TypeID.C_SE_NB_1):
        return rng.randint(-32000, 32000)
    if type_id == int(TypeID.C_IC_NA_1):
        # 总召唤的元素区是 1 字节 QOI，用 originator 承载。
        return None
    raise ValueError(f"未处理的 TypeID: {type_id}")


def _random_ioa(rng: random.Random) -> int:
    """随机 IOA，覆盖多个量级区间（贴近真实变电站布局）。"""
    return rng.choice(
        [
            rng.randint(0, 255),
            rng.randint(0, 1023),
            rng.randint(0, 4095),
            rng.randint(10000, 65535),
            rng.randint(0, 0xFFFFFF),
        ]
    )


def _random_ca(rng: random.Random) -> int:
    """随机公共地址，覆盖 1..65535（不限于 v1/v2 的 1..8）。"""
    return rng.choice(
        [
            rng.randint(1, 8),
            rng.randint(1, 256),
            rng.randint(1, 4096),
            rng.randint(1, 65535),
        ]
    )


def _random_cot(rng: random.Random) -> int:
    """随机传送原因，覆盖 0..63 全域。"""
    return rng.randint(0, 63)


def _random_quality(rng: random.Random, type_id: int) -> int:
    """随机品质描述符。

    **控制类 TypeID 的 quality 会被当作「命令限定词 QL」编码**，
    只有 5 bit（0..31），超范围会抛 ``AsduEncodingError``。
    这正是 v1/v2 语料里控制类样本「ok 率仅 24/200」的原因。
    """
    if type_id in (
        int(TypeID.C_SC_NA_1),
        int(TypeID.C_DC_NA_1),
        int(TypeID.C_SE_NA_1),
        int(TypeID.C_SE_NB_1),
    ):
        return rng.randint(0, 31)
    return rng.choice([0x00, 0x00, 0x00, 0x80])


@dataclass(frozen=True)
class RandomAsdu:
    """一条随机生成的 ASDU。

    Attributes:
        asdu_bytes: 编码后的 ASDU 字节（**不含** APCI）。
        type_id: ASDU 类型标识。
        cot: 传送原因。
        ca: 公共地址。
        ioa: 信息对象地址。
    """

    asdu_bytes: bytes
    type_id: int
    cot: int
    ca: int
    ioa: int


def generate_random_asdu(rng: random.Random) -> RandomAsdu:
    """随机生成一条**结构合法**的 ASDU（不考虑业务语义）。

    TypeID 从 **全部 11 个已实现类型** 中均匀采样
    （v1/v2 语料缺 ``M_DP_NA_1``，覆盖面不足）。
    """
    type_ids = sorted(SUPPORTED_TYPE_IDS)
    type_id = rng.choice(type_ids)

    event = AsduEvent(
        type_id=type_id,
        cot=_random_cot(rng),
        ca=_random_ca(rng),
        ioa=_random_ioa(rng),
        value=_random_value(rng, type_id),
        quality=_random_quality(rng, type_id),
        originator=rng.randint(0, 255),
    )
    asdu_bytes = encode_asdu(event)
    return RandomAsdu(
        asdu_bytes=asdu_bytes,
        type_id=type_id,
        cot=event.cot,
        ca=event.ca,
        ioa=event.ioa,
    )


# ---------------------------------------------------------------------------
# APCI 头生成
# ---------------------------------------------------------------------------

def build_apci_header(
    frame_type: ApduType,
    *,
    u_function: Optional[int] = None,
    test: bool = False,
    declared_length: Optional[int] = None,
) -> bytes:
    """构造 6 字节 APCI 头。

    Args:
        frame_type: 帧类型（I / S / U）。
        u_function: U 帧功能码（仅 U 帧有意义）。
        test: U 帧 TEST 位（IEC 60870-5-104 §5.2 表 5，位于控制域第 2 字节最高位）。
        declared_length: 写入长度字段的值。``None`` 时写占位 ``0x00``。

    Returns:
        6 字节 APCI 头。

    .. note::
       **N(S) / N(R) 恒为 0**（占位）。它们是会话级流状态，
       组装成流时由 ``iec104_generation.protocol_state`` 覆盖。
    """
    ctrl = _pack_control(
        frame_type,
        n_s=0 if frame_type == ApduType.I else None,
        n_r=0 if frame_type in (ApduType.I, ApduType.S) else None,
        u_function=u_function if frame_type == ApduType.U else None,
        test=test if frame_type == ApduType.U else False,
    )
    length = APDU_LENGTH_FIELD_COVERAGE if declared_length is None else declared_length
    return bytes([APCI_START, length]) + ctrl


def render_apci_fields(
    frame_type: ApduType,
    *,
    u_function: Optional[int] = None,
    test: bool = False,
    declared_length: Optional[int] = None,
) -> str:
    """把 APCI 头渲染成论文风格的 ``field: value`` 序列。

    **只包含 APCI 相关字段** —— ASDU 字段完全不出现在训练目标里，
    这是 v3 相对 v1/v2 的关键改动（避免高熵字段挤掉 token 预算）。
    """
    parts = [
        f"iec104.apci: 0x{APCI_START:02x} 0x{(declared_length or 0):02x}",
        f"iec104.frame_type: {FRAME_TYPE_NAMES[int(frame_type)]}",
    ]
    if frame_type == ApduType.U:
        parts.append(f"iec104.u_function: {u_function}")
        parts.append(f"iec104.test: {int(test)}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# 语料样本
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ApciCorpusSample:
    """一条 APCI 头生成的训练样本。

    Attributes:
        instruction: 自然语言生成指令。
        output: 目标输出（``<label>.pcap (field: value, ..., raw: <hex>)``）。
            ``raw`` 里是 **6 字节 APCI 头**（不含 ASDU）。
        category: 语料类别键。
        frame_type: 帧类型。
        apci_bytes: 6 字节 APCI 头。
        asdu_bytes: 配套的随机 ASDU（**不进训练目标**，仅供评估/拼接）。
        declared_length: 写入长度字段的值（真实值 = ``4 + len(ASDU)``）。
    """

    instruction: str
    output: str
    category: str
    frame_type: ApduType
    apci_bytes: bytes
    asdu_bytes: bytes
    declared_length: int


def _make_instruction(
    rng: random.Random,
    label: str,
    *,
    u_desc: Optional[str] = None,
) -> str:
    """按类别挑选指令模板。"""
    if u_desc:
        return rng.choice(U_FRAME_TEMPLATES).format(category=label, u_desc=u_desc)
    return rng.choice(INSTRUCTION_TEMPLATES).format(category=label)


def _format_output(label: str, fields: str, apci_bytes: bytes) -> str:
    """拼装论文格式的输出串。"""
    return f"{label}.pcap ({fields}, raw: {apci_bytes.hex()})"


def generate_sample(rng: random.Random) -> ApciCorpusSample:
    """随机生成一条 APCI 头语料样本。

    帧类型分布：**I 60% / S 15% / U 25%**。
    U 帧占比较 v1/v2（8%）显著提高 —— 6 种 U 功能码需要足够样本量
    才能被学会。
    """
    roll = rng.random()
    category = rng.choice(list(CATEGORIES.keys()))

    # ---- U 帧 ----
    if roll < 0.25:
        function = rng.choice([int(f) for f in UFrameFunction])
        test = rng.random() < 0.30
        asdu = generate_random_asdu(rng)
        # U 帧不携带 ASDU，长度字段恒为 4。
        declared_length = APDU_LENGTH_FIELD_COVERAGE
        apci = build_apci_header(
            ApduType.U, u_function=function, test=test,
            declared_length=declared_length,
        )
        label = CATEGORIES["u_frame_control"]
        u_desc = U_FUNCTION_DESCRIPTIONS[function]
        instruction = _make_instruction(rng, label, u_desc=u_desc)
        return ApciCorpusSample(
            instruction=instruction,
            output=_format_output(
                label,
                render_apci_fields(
                    ApduType.U, u_function=function, test=test,
                    declared_length=declared_length,
                ),
                apci,
            ),
            category="u_frame_control",
            frame_type=ApduType.U,
            apci_bytes=apci,
            asdu_bytes=b"",
            declared_length=declared_length,
        )

    # ---- S 帧（只有 N(R)，无 ASDU，长度恒为 4）----
    if roll < 0.40:
        declared_length = APDU_LENGTH_FIELD_COVERAGE
        apci = build_apci_header(ApduType.S, declared_length=declared_length)
        label = CATEGORIES[category]
        instruction = _make_instruction(rng, label)
        return ApciCorpusSample(
            instruction=instruction,
            output=_format_output(
                label,
                render_apci_fields(ApduType.S, declared_length=declared_length),
                apci,
            ),
            category=category,
            frame_type=ApduType.S,
            apci_bytes=apci,
            asdu_bytes=b"",
            declared_length=declared_length,
        )

    # ---- I 帧（携带 ASDU）----
    asdu = generate_random_asdu(rng)
    declared_length = APDU_LENGTH_FIELD_COVERAGE + len(asdu.asdu_bytes)
    apci = build_apci_header(ApduType.I, declared_length=declared_length)
    label = CATEGORIES[category]
    instruction = _make_instruction(rng, label)
    return ApciCorpusSample(
        instruction=instruction,
        output=_format_output(
            label,
            render_apci_fields(ApduType.I, declared_length=declared_length),
            apci,
        ),
        category=category,
        frame_type=ApduType.I,
        apci_bytes=apci,
        asdu_bytes=asdu.asdu_bytes,
        declared_length=declared_length,
    )


# ---------------------------------------------------------------------------
# 语料集构建
# ---------------------------------------------------------------------------

def build_corpus(
    n_samples: int,
    seed: int = 20261111,
) -> List[ApciCorpusSample]:
    """构建 v3 语料（APCI 头生成）。

    Args:
        n_samples: 样本总数。
        seed: 随机种子（保证可复现）。

    Returns:
        样本列表（已打乱）。
    """
    rng = random.Random(seed)
    samples = [generate_sample(rng) for _ in range(n_samples)]
    rng.shuffle(samples)
    return samples


def split_corpus(
    samples: Sequence[ApciCorpusSample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 20261111,
) -> Tuple[List[ApciCorpusSample], List[ApciCorpusSample], List[ApciCorpusSample]]:
    """按论文 8:1:1 的比例切分语料（样本级，与论文一致）。"""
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
    samples: Sequence[ApciCorpusSample],
) -> List[Dict[str, str]]:
    """转成训练器可直接消费的 ``{"instruction", "output"}`` 记录。

    **只输出 instruction / output 两个键** —— ASDU 字节不进训练目标，
    但会写进 ``manifest.json`` 的统计里（供评估阶段复现）。
    """
    return [
        {"instruction": s.instruction, "output": s.output} for s in samples
    ]


def write_jsonl(path: Path, records: Iterable[Dict[str, str]]) -> None:
    """写出 JSONL 数据集。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _stats(samples: Sequence[ApciCorpusSample]) -> Dict[str, object]:
    """统计一个切片的分布（用于 manifest）。"""
    from collections import Counter

    by_cat: Counter = Counter()
    by_frame: Counter = Counter()
    by_typeid: Counter = Counter()
    by_length: Counter = Counter()
    by_u_func: Counter = Counter()
    asdu_lens: List[int] = []

    for s in samples:
        by_cat[s.category] += 1
        by_frame[FRAME_TYPE_NAMES[int(s.frame_type)]] += 1
        by_length[s.declared_length] += 1
        if s.frame_type == ApduType.I and s.asdu_bytes:
            by_typeid[s.asdu_bytes[0]] += 1
            asdu_lens.append(len(s.asdu_bytes))
        if s.frame_type == ApduType.U:
            ctrl = int.from_bytes(s.apci_bytes[2:6], "little")
            by_u_func[(ctrl >> 2) & 0x3F] += 1

    return {
        "count": len(samples),
        "by_category": dict(sorted(by_cat.items())),
        "by_frame_type": dict(sorted(by_frame.items())),
        "by_typeid": dict(sorted(by_typeid.items())),
        "by_apci_length_field": {
            f"0x{k:02x}": v for k, v in sorted(by_length.items())
        },
        "by_u_function": dict(sorted(by_u_func.items())),
        "asdu_len_min": min(asdu_lens) if asdu_lens else 0,
        "asdu_len_max": max(asdu_lens) if asdu_lens else 0,
        "distinct_apci_length_values": len(by_length),
        "distinct_typeids": len(by_typeid),
        "distinct_u_functions": len(by_u_func),
    }


def write_manifest(
    path: Path,
    train: Sequence[ApciCorpusSample],
    val: Sequence[ApciCorpusSample],
    test: Sequence[ApciCorpusSample],
    meta: Dict[str, object],
) -> None:
    """写出一份数据集清单，记录复现所需的全部参数与分布统计。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "meta": meta,
        "train": _stats(train),
        "validation": _stats(val),
        "test": _stats(test),
    }
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
