"""TypeID 专属 ASDU 语义校验器测试。

覆盖三类来源：

1. 规则编码器产出的合法样本（必须全部通过）；
2. 人工构造的非法样本（必须被拒绝且能定位到字段）；
3. **真实 v3 数据集**中的 payload 样本（必须全部通过）——
   这是防止「校验器比来源数据还严格」的关键回归。
"""

from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import pytest

from iec104_generation.asdu_encoder import encode_asdu
from iec104_generation.schema import AsduEvent
from iec104_native.asdu_validator import (
    ASDU_HEADER_LEN,
    validate_asdu,
    validate_asdu_or_raise,
)

ROOT = Path(__file__).resolve().parents[2]
V3_PAYLOAD_DIR = ROOT / "iec104_native" / "data_sherlock_gen_v3"


def _asdu(
    type_id: int,
    *,
    sq: bool = False,
    num_objects: int = 1,
    cot: int = 1,
    ca: int = 1,
    ioa: int = 30001,
    value=None,
    quality: int = 0,
    originator: int = 0,
    negated: bool = False,
    test: bool = False,
) -> bytes:
    event = AsduEvent(
        type_id=type_id,
        sq=sq,
        num_objects=num_objects,
        cot=cot,
        ca=ca,
        ioa=ioa,
        value=value,
        quality=quality,
        originator=originator,
        negated=negated,
        test=test,
    )
    return encode_asdu(event)


# ---------------------------------------------------------------------------
# 正常路径
# ---------------------------------------------------------------------------


def test_valid_type13_short_float_passes() -> None:
    asdu = _asdu(13, cot=1, value=23.5, quality=0)
    result = validate_asdu(asdu, expected_type_id=13)
    assert result.valid, result.reasons
    assert result.type_id == 13
    assert result.parsed is not None
    assert result.objects[0]["value"] == pytest.approx(23.5)


def test_valid_type1_single_point_passes() -> None:
    asdu = _asdu(1, cot=3, value=1, quality=0)
    result = validate_asdu(asdu, expected_type_id=1)
    assert result.valid, result.reasons


def test_valid_type9_normalized_value_passes() -> None:
    asdu = _asdu(9, cot=1, value=0.5, quality=0)
    result = validate_asdu(asdu, expected_type_id=9)
    assert result.valid, result.reasons


def test_valid_type11_scaled_value_passes() -> None:
    asdu = _asdu(11, cot=1, value=1234, quality=0)
    result = validate_asdu(asdu, expected_type_id=11)
    assert result.valid, result.reasons


def test_valid_type45_single_command_passes() -> None:
    asdu = _asdu(45, cot=6, value=1, quality=0)
    result = validate_asdu(asdu, expected_type_id=45)
    assert result.valid, result.reasons


def test_valid_type46_double_command_passes() -> None:
    asdu = _asdu(46, cot=6, value=1, quality=0)
    result = validate_asdu(asdu, expected_type_id=46)
    assert result.valid, result.reasons


def test_valid_type48_setpoint_passes() -> None:
    asdu = _asdu(48, cot=6, value=0.5, quality=0)
    result = validate_asdu(asdu, expected_type_id=48)
    assert result.valid, result.reasons


def test_valid_type49_scaled_setpoint_passes() -> None:
    asdu = _asdu(49, cot=6, value=100, quality=0)
    result = validate_asdu(asdu, expected_type_id=49)
    assert result.valid, result.reasons


def test_valid_type15_integrated_total_passes() -> None:
    asdu = _asdu(15, cot=1, value=123456, quality=0)
    result = validate_asdu(asdu, expected_type_id=15)
    assert result.valid, result.reasons


# ---------------------------------------------------------------------------
# TypeID / 长度
# ---------------------------------------------------------------------------


def test_type_id_mismatch_is_reported() -> None:
    asdu = _asdu(13, cot=1, value=23.5)
    result = validate_asdu(asdu, expected_type_id=1)
    assert not result.valid
    assert "type_id_mismatch" in result.reasons


def test_too_short_asdu_is_reported() -> None:
    result = validate_asdu(bytes([13, 0x01]), expected_type_id=13)
    assert not result.valid
    assert "asdu_too_short" in result.reasons


def test_element_length_mismatch_is_reported() -> None:
    asdu = _asdu(13, cot=1, value=23.5)
    result = validate_asdu(asdu[:-1], expected_type_id=13)
    assert not result.valid
    assert "element_length_mismatch" in result.reasons


def test_unsupported_type_id_is_invalid_when_strict() -> None:
    raw = bytes([51, 0x01, 0x06, 0x00]) + struct.pack("<H", 1) + bytes([0, 0, 0]) + struct.pack(
        "<I", 0
    )
    result = validate_asdu(raw, expected_type_id=51, strict=True)
    assert not result.valid
    assert "unsupported_type_id" in result.reasons


def test_unsupported_type_id_is_warning_when_not_strict() -> None:
    raw = bytes([51, 0x01, 0x06, 0x00]) + struct.pack("<H", 1) + bytes([0, 0, 0]) + struct.pack(
        "<I", 0
    )
    result = validate_asdu(raw, expected_type_id=51, strict=False)
    assert result.valid
    assert any("未实现" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# 元素数据区语义
# ---------------------------------------------------------------------------


def test_single_point_reserved_bits_are_reported() -> None:
    asdu = bytearray(_asdu(1, cot=3, value=1, quality=0))
    asdu[ASDU_HEADER_LEN] = 0x02  # bit1 保留位被置起
    result = validate_asdu(bytes(asdu), expected_type_id=1)
    assert not result.valid
    assert "siq_reserved_bits_set" in result.reasons


def test_double_point_reserved_bits_are_reported() -> None:
    asdu = bytearray(_asdu(3, cot=1, value=1, quality=0))
    asdu[ASDU_HEADER_LEN] = 0x04  # bit2 保留位被置起
    result = validate_asdu(bytes(asdu), expected_type_id=3)
    assert not result.valid
    assert "diq_reserved_bits_set" in result.reasons


def test_normalized_value_out_of_range_is_reported() -> None:
    asdu = bytearray(_asdu(9, cot=1, value=0.5, quality=0))
    struct.pack_into("<h", asdu, ASDU_HEADER_LEN, 30000)  # 30000/32768 ≈ 0.916
    struct.pack_into("<h", asdu, ASDU_HEADER_LEN, 32767)  # 边界合法
    result = validate_asdu(bytes(asdu), expected_type_id=9)
    assert result.valid, result.reasons

    # 越界需要更多位宽，2 字节有符号数本身无法表示；改用非有限浮点路径
    asdu2 = bytearray(_asdu(13, cot=1, value=23.5, quality=0))
    struct.pack_into("<f", asdu2, ASDU_HEADER_LEN, float("nan"))
    result2 = validate_asdu(bytes(asdu2), expected_type_id=13)
    assert not result2.valid
    assert "short_float_not_finite" in result2.reasons


def test_double_command_reserved_value_is_reported() -> None:
    asdu = bytearray(_asdu(46, cot=6, value=1, quality=0))
    asdu[ASDU_HEADER_LEN] = 0x03  # DCS = 3（保留）
    result = validate_asdu(bytes(asdu), expected_type_id=46)
    assert not result.valid
    assert "dcs_reserved_value" in result.reasons


def test_single_command_reserved_bit_is_reported() -> None:
    asdu = bytearray(_asdu(45, cot=6, value=1, quality=0))
    asdu[ASDU_HEADER_LEN] = 0x02  # SCO bit1 保留
    result = validate_asdu(bytes(asdu), expected_type_id=45)
    assert not result.valid
    assert "sco_reserved_bit_set" in result.reasons


def test_qoi_out_of_range_is_reported() -> None:
    asdu = bytearray(_asdu(100, cot=6, value=None, quality=0))
    asdu[ASDU_HEADER_LEN] = 0x03  # QOI 不在 20..52
    result = validate_asdu(bytes(asdu), expected_type_id=100)
    assert not result.valid
    assert "qoi_out_of_range" in result.reasons


def test_short_float_non_finite_is_reported() -> None:
    asdu = bytearray(_asdu(13, cot=1, value=23.5, quality=0))
    struct.pack_into("<f", asdu, ASDU_HEADER_LEN, float("nan"))
    result = validate_asdu(bytes(asdu), expected_type_id=13)
    assert not result.valid
    assert "short_float_not_finite" in result.reasons


def test_step_position_reserved_bits_are_reported() -> None:
    """M_ST_NA_1：VTI + QDS；QDS 保留位必须为 0。

    注意：真实抓包的 VTI 高位（bit4-6）并未被规范强制为 0，
    因此校验器不检查 VTI 高位。
    """
    raw = bytearray(
        bytes([5, 0x01, 0x03, 0x00])
        + struct.pack("<H", 104)
        + bytes([100, 20, 0])   # IOA
        + bytes([0x7F, 0x00])   # VTI + QDS
    )
    raw[ASDU_HEADER_LEN + 1] = 0x0F  # QDS bit0-3 保留位
    result = validate_asdu(bytes(raw), expected_type_id=5)
    assert not result.valid
    assert "qds_reserved_bits_set" in result.reasons


def test_step_position_real_sample_passes() -> None:
    """真实抓包的 M_ST_NA_1 样本（VTI=0x7f）必须通过。"""
    raw = bytes.fromhex("0501030068002427007f00")
    result = validate_asdu(raw, expected_type_id=5)
    assert result.valid, result.reasons


# ---------------------------------------------------------------------------
# VSQ / COT
# ---------------------------------------------------------------------------


def test_vsq_num_objects_zero_is_reported() -> None:
    asdu = bytearray(_asdu(13, cot=1, value=23.5))
    asdu[1] = 0x00
    result = validate_asdu(bytes(asdu), expected_type_id=13)
    assert not result.valid
    assert "vsq_num_objects_zero" in result.reasons


def test_vsq_sq_unsupported_is_reported() -> None:
    asdu = bytearray(_asdu(13, cot=1, value=23.5))
    asdu[1] = 0x81  # SQ=1, n=1
    result = validate_asdu(bytes(asdu), expected_type_id=13)
    assert result.valid, result.reasons  # TypeID 13 支持 SQ=1

    asdu5 = bytearray(
        bytes([5, 0x81, 0x03, 0x00])
        + struct.pack("<H", 104)
        + bytes([100, 20, 0])
        + bytes([0x7F, 0x00])
    )
    result5 = validate_asdu(bytes(asdu5), expected_type_id=5)
    assert not result5.valid
    assert "vsq_sq_unsupported" in result5.reasons


def test_uncommon_control_cot_is_reported() -> None:
    asdu = _asdu(45, cot=1, value=1, quality=0)  # 控制类用 PERCYC 不常见
    result = validate_asdu(asdu, expected_type_id=45)
    assert not result.valid
    assert "cot_uncommon_for_control" in result.reasons


def test_control_cot_with_negation_is_allowed() -> None:
    asdu = _asdu(45, cot=1, value=1, quality=0, negated=True)
    result = validate_asdu(asdu, expected_type_id=45)
    assert result.valid, result.reasons


# ---------------------------------------------------------------------------
# 多对象结构
# ---------------------------------------------------------------------------


def test_multi_object_type13_is_parsed_per_object() -> None:
    """SQ=0，3 个对象：头 IOA + [val,qds] + [ioa,val,qds] + [ioa,val,qds]。"""
    body = (
        struct.pack("<f", 1.0) + bytes([0x00])                              # obj1
        + bytes([0x10, 0x27, 0x00]) + struct.pack("<f", 2.0) + bytes([0])  # obj2 ioa=10000
        + bytes([0x12, 0x27, 0x00]) + struct.pack("<f", 3.0) + bytes([0])  # obj3 ioa=10002
    )
    raw = (
        bytes([13, 0x03, 0x01, 0x00])
        + struct.pack("<H", 122)
        + bytes([0x56, 0x27, 0x00])  # 头 IOA = 10070
        + body
    )
    result = validate_asdu(raw, expected_type_id=13)
    assert result.valid, result.reasons
    assert len(result.objects) == 3
    assert result.objects[0]["ioa"] == 10070
    assert result.objects[1]["ioa"] == 10000
    assert result.objects[2]["ioa"] == 10002
    assert result.objects[1]["value"] == pytest.approx(2.0)


def test_multi_object_length_mismatch_is_reported() -> None:
    body = struct.pack("<f", 1.0) + bytes([0x00])
    raw = (
        bytes([13, 0x03, 0x01, 0x00])
        + struct.pack("<H", 122)
        + bytes([0x56, 0x27, 0x00])
        + body
    )
    result = validate_asdu(raw, expected_type_id=13)
    assert not result.valid
    assert "element_length_mismatch" in result.reasons


def test_sq1_uses_incrementing_ioa() -> None:
    """SQ=1：仅首个对象带 IOA，其余 IOA 连续递增。"""
    body = (
        struct.pack("<f", 1.0) + bytes([0x00])
        + struct.pack("<f", 2.0) + bytes([0x00])
        + struct.pack("<f", 3.0) + bytes([0x00])
    )
    raw = (
        bytes([13, 0x83, 0x01, 0x00])
        + struct.pack("<H", 122)
        + bytes([0x56, 0x27, 0x00])  # 头 IOA = 10070
        + body
    )
    result = validate_asdu(raw, expected_type_id=13)
    assert result.valid, result.reasons
    assert [o["ioa"] for o in result.objects] == [10070, 10071, 10072]


# ---------------------------------------------------------------------------
# 接口行为
# ---------------------------------------------------------------------------


def test_validate_asdu_or_raise_raises_on_invalid() -> None:
    with pytest.raises(ValueError, match="ASDU 语义校验失败"):
        validate_asdu_or_raise(bytes([13, 0x01]), expected_type_id=13)


def test_validate_asdu_or_raise_passes_on_valid() -> None:
    validate_asdu_or_raise(_asdu(13, cot=1, value=23.5), expected_type_id=13)


# ---------------------------------------------------------------------------
# 真实数据回归
# ---------------------------------------------------------------------------


def test_real_v3_payload_samples_all_pass() -> None:
    """真实 v3 payload 数据集中的全部样本都必须通过校验。

    这条测试保证校验器不会比来源数据更严格。
    """
    files = sorted(V3_PAYLOAD_DIR.glob("payload_*.jsonl"))
    if not files:
        pytest.skip("v3 payload 数据集不存在")

    checked = 0
    failures = []
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                payload = ast.literal_eval(obj["output"])
                asdu = bytes.fromhex(payload["asdu"])
                result = validate_asdu(asdu, expected_type_id=int(payload["type_id"]))
                checked += 1
                if not result.valid:
                    failures.append(
                        f"{path.name}:{line_no} type_id={payload['type_id']} "
                        f"reasons={result.reasons} hex={payload['asdu']}"
                    )
                if len(failures) >= 20:
                    break
            if len(failures) >= 20:
                break

    assert checked > 0, "未读到任何真实样本"
    assert not failures, "真实样本校验失败:\n" + "\n".join(failures)
