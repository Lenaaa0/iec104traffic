"""Header/Payload PEFT provider 解析与冲突审计测试。"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from iec104_native.peft_providers import (
    PeftHeaderProvider,
    PeftPayloadProvider,
    extract_longest_hex,
    extract_payload_dict,
    parse_header_dict,
)


@dataclass
class _Record:
    raw_output: str


class _Backend:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls = 0

    def generate_with_record(self, prompt: str) -> _Record:
        output = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return _Record(output)


def test_parse_header_dict_accepts_single_quoted_output() -> None:
    value = parse_header_dict(
        "{'src': '10.0.0.1', 'dst': '10.0.0.2', 'sport': 5000, "
        "'dport': 2404, 'apci': '680401000200'}"
    )
    assert value is not None
    assert value["src"] == "10.0.0.1"
    assert value["sport"] == 5000


def test_parse_header_dict_rejects_invalid_output() -> None:
    assert parse_header_dict("not a dict") is None


def test_extract_payload_dict_from_json_like_output() -> None:
    payload = extract_payload_dict("{'type_id': 13, 'asdu': '0d010101753075d859'}")
    assert payload is not None
    assert payload["type_id"] == 13
    assert payload["asdu"] == "0d010101753075d859"


def test_extract_longest_hex_prefers_asdu() -> None:
    assert extract_longest_hex("type 13 asdu 0d010101753075d859") == (
        "0d010101753075d859"
    )


def test_header_provider_records_frame_type_candidate_conflict() -> None:
    backend = _Backend(
        [
            "{'src': '10.0.0.1', 'dst': '10.0.0.2', 'sport': 5000, "
            "'dport': 2404, 'apci': '680400010200'}"
        ]
    )
    provider = PeftHeaderProvider(backend)
    candidate = provider.candidate("S")
    assert candidate.src == "10.0.0.1"
    assert provider.failures[0].reason == "frame_type_candidate_conflict"
    assert provider.failures[0].metadata["model_frame_type"] == "I"


def test_payload_provider_records_type_id_conflict() -> None:
    backend = _Backend(["{'type_id': 45, 'asdu': '2d010101'}"])
    provider = PeftPayloadProvider(backend)
    with pytest.raises(ValueError, match="type_id_conflict"):
        provider.asdu(13)
    assert provider.failures[0].reason == "type_id_conflict"


def test_payload_provider_accepts_matching_type_id() -> None:
    # 取自真实 v3 数据集的一条合法 TypeID 13 样本（4 个对象）。
    backend = _Backend(
        [
            "{'type_id': 13, 'asdu': '0d0401007a005627000000803f00602700d53a9c46006a270000000000007427000000000000'}"
        ]
    )
    provider = PeftPayloadProvider(backend)
    asdu = provider.asdu(13)
    assert len(asdu) == 38
    assert provider.failures == []


def test_payload_provider_rejects_semantically_invalid_asdu() -> None:
    """TypeID 13 但元素数据区只有 1 字节 —— 长度不符，必须被拒绝。"""
    backend = _Backend(["{'type_id': 13, 'asdu': '0d010101753075'}"])
    provider = PeftPayloadProvider(backend)
    with pytest.raises(ValueError, match="asdu_semantic_violation"):
        provider.asdu(13)
    assert provider.failures[0].reason == "asdu_semantic_violation"
    violations = provider.failures[0].metadata["violations"]
    assert any(
        v["code"] in ("element_length_mismatch", "asdu_too_short")
        for v in violations
    )


def test_payload_provider_can_disable_semantic_validation() -> None:
    backend = _Backend(["{'type_id': 13, 'asdu': '0d010101753075'}"])
    provider = PeftPayloadProvider(backend, validate_asdu=False)
    asdu = provider.asdu(13)
    assert asdu[0] == 13
    assert provider.failures == []


def test_payload_provider_accepts_real_v3_sample() -> None:
    """真实 v3 数据集中的一条合法 TypeID 13 样本必须通过。"""
    backend = _Backend(
        ["{'type_id': 13, 'asdu': '0d0401007a005627000000803f00602700d53a9c46006a270000000000007427000000000000'}"]
    )
    provider = PeftPayloadProvider(backend)
    asdu = provider.asdu(13)
    assert len(asdu) == 38
    assert provider.failures == []


def test_header_provider_caches_session_candidate() -> None:
    """同一会话内 Header PEFT 只应调用一次模型，五元组保持稳定。"""
    backend = _Backend(
        [
            "{'src': '10.0.0.1', 'dst': '10.0.0.2', 'sport': 5000, "
            "'dport': 2404, 'apci': '680400010200'}",
            "{'src': '10.9.9.9', 'dst': '10.8.8.8', 'sport': 6000, "
            "'dport': 2404, 'apci': '680400010200'}",
        ]
    )
    provider = PeftHeaderProvider(backend)
    first = provider.candidate("I")
    second = provider.candidate("S")
    assert first.src == second.src == "10.0.0.1"
    assert backend.calls == 1
    provider.reset_session()
    third = provider.candidate("I")
    assert third.src == "10.9.9.9"
    assert backend.calls == 2
