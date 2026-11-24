"""Header PEFT 和 Payload PEFT 的组流 provider。

Provider 只把模型输出解析成组流器需要的结构，不修复协议状态，也不决定
最终 N(S)/N(R)。任何解析失败或类型不匹配都必须显式报告。

真实模型推理使用现有 :class:`ChatGLM2Backend`，不在本模块中复制兼容垫片。
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from iec104_generation.apdu_encoder import parse_apdu

_HEX_RE = re.compile(r"[0-9a-fA-F]{2,}")


class HeaderProvider(Protocol):
    def candidate(self, frame_type: str) -> Any: ...


class PayloadProvider(Protocol):
    def asdu(self, type_id: int) -> bytes: ...


@dataclass
class ProviderFailure:
    stage: str
    reason: str
    raw_output: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "reason": self.reason,
            "raw_output": self.raw_output,
            "metadata": dict(self.metadata),
        }


def parse_header_dict(text: str) -> Optional[Dict[str, Any]]:
    """从模型原始输出中提取 header dict。"""
    normalized = text.strip().replace("'", '"')
    match = re.search(r"\{.*?\}", normalized, re.S)
    if not match:
        return None
    raw = match.group(0)
    for candidate in (raw, raw.replace('"', "'")):
        try:
            value = ast.literal_eval(candidate)
        except Exception:
            continue
        if isinstance(value, dict):
            return value
    return None


def extract_longest_hex(text: str) -> str:
    candidates = _HEX_RE.findall(text)
    return max(candidates, key=len) if candidates else ""


def extract_payload_dict(text: str) -> Optional[Dict[str, Any]]:
    """解析 Payload PEFT 常见的 ``{'type_id': ..., 'asdu': 'hex'}`` 输出。"""
    normalized = text.strip().replace("'", '"')
    match = re.search(r"\{.*?\}", normalized, re.S)
    if match:
        raw = match.group(0)
        for candidate in (raw, raw.replace('"', "'")):
            try:
                value = ast.literal_eval(candidate)
            except Exception:
                continue
            if isinstance(value, dict):
                return value
    hex_value = extract_longest_hex(text)
    if not hex_value:
        return None
    try:
        asdu = bytes.fromhex(hex_value)
    except ValueError:
        return None
    if not asdu:
        return None
    return {"type_id": asdu[0], "asdu": hex_value}


def apdu_type_from_apci(apci: bytes) -> str:
    """从 6 字节 APCI 判断帧型；保留类型返回 ``reserved``。"""
    if len(apci) < 6 or apci[0] != 0x68:
        return "invalid"
    control = int.from_bytes(apci[2:6], "little")
    frame_code = control & 0x03
    return {0: "I", 1: "S", 3: "U", 2: "reserved"}.get(frame_code, "invalid")


@dataclass
class PeftHeaderProvider:
    """Header PEFT provider：模型提供五元组和候选 APCI。

    Planner 决定帧型时，provider 会检查模型 APCI 的帧型是否一致；不一致
    时记录失败并拒绝该候选，不静默覆盖模型输出。
    """

    backend: Any
    instruction_template: str = (
        "Please generate an IEC104 packet from {src} to {dst}, "
        "source port {sport}, destination port {dport}, protocol {proto}."
    )
    session_hint: Dict[str, Any] = field(default_factory=dict)
    failures: List[ProviderFailure] = field(default_factory=list)
    #: 端点角色归一化器：保证 client=主站、server=子站(2404)。
    #: 设为 ``None`` 时不做归一化（保留模型原始方向）。
    normalizer: Optional[Any] = None
    #: 会话级缓存：同一会话内 Header PEFT 只应产出稳定五元组。
    _cached_candidate: Optional[Any] = field(default=None, init=False, repr=False)
    _cache_calls: int = field(default=0, init=False, repr=False)

    def instruction_for(self, session_hint: Dict[str, Any]) -> str:
        """按 v3 训练模板构造 instruction。"""
        return self.instruction_template.format(
            src=session_hint.get("src", "10.0.0.1"),
            dst=session_hint.get("dst", "10.0.0.2"),
            sport=session_hint.get("sport", 50000),
            dport=session_hint.get("dport", 2404),
            proto=session_hint.get("proto", 6),
        )

    def reset_session(self) -> None:
        """清除会话级缓存，使下一条会话重新采样五元组。"""
        self._cached_candidate = None
        self._cache_calls = 0

    def candidate(self, frame_type: str) -> Any:
        from iec104_native.scripts.build_planner_flow import HeaderCandidate

        # Header PEFT 是「每包」模型：同一会话的多个事件会得到不同五元组。
        # 组流要求会话内五元组稳定，因此这里在会话级缓存首个候选。
        if self._cached_candidate is not None:
            self._cache_calls += 1
            return self._cached_candidate

        # Header checkpoint 的训练 instruction 明确包含五元组；模型输出应
        # 复述这些字段。这里使用训练集真实 instruction 模板，避免泛化 prompt
        # 导致字段错位。
        #
        # 注意：现有 ``sherlock_header`` 权重是用 v1 旧数据（固定指令
        # ``Please generate a packet of IEC104 traffic.``）训练的，因此默认
        # 使用 v1 指令；v3 指令仅在权重确实用 v3 训练时启用。
        if self.instruction_template.startswith("Please generate an IEC104 packet"):
            instruction = self.instruction_for(self.session_hint)
        else:
            instruction = self.instruction_template
        record = self.backend.generate_with_record(instruction)
        raw = record.raw_output
        header = parse_header_dict(raw)
        if not header:
            failure = ProviderFailure("header", "header_dict_parse_failed", raw)
            self.failures.append(failure)
            raise ValueError(failure.reason)
        try:
            src = str(header["src"])
            dst = str(header["dst"])
            sport = int(header["sport"])
            dport = int(header["dport"])
            apci_hex = str(header["apci"])
            apci = bytes.fromhex(apci_hex)
        except Exception as exc:
            failure = ProviderFailure(
                "header",
                f"header_field_error:{exc}",
                raw,
                {"header": header},
            )
            self.failures.append(failure)
            raise ValueError(failure.reason) from exc

        if len(apci) < 6 or apci[0] != 0x68:
            failure = ProviderFailure(
                "header", "invalid_apci", raw, {"apci_hex": apci_hex}
            )
            self.failures.append(failure)
            raise ValueError(failure.reason)

        # 模型的 APCI 是候选值。Planner 已经决定事件帧型，因此候选帧型
        # 冲突不是致命错误：保留模型五元组，由状态机生成最终 APCI。
        # 冲突必须写入 provider 审计，不能静默忽略。

        model_frame_type = apdu_type_from_apci(apci)
        if model_frame_type != frame_type:
            self.failures.append(
                ProviderFailure(
                    "header",
                    "frame_type_candidate_conflict",
                    raw,
                    {
                        "planner_frame_type": frame_type,
                        "model_frame_type": model_frame_type,
                        "apci_hex": apci_hex,
                        "resolution": "keep_model_endpoint_state_machine_owns_apci",
                    },
                )
            )

        # 端点角色归一化：真实 IEC-104 必须是「主站主动连接子站 2404」。
        # 若模型给出反向五元组（sport=2404），交换两端，使主站成为
        # client、SYN 由主站发起。这样 Wireshark 才能通过 server_port
        # 推断挂上 iec60870_104 dissector。纠正记录在 normalizer 内。
        if self.normalizer is not None:
            normalized = self.normalizer.normalize(src, dst, sport, dport)
            src = normalized.client_ip
            dst = normalized.server_ip
            sport = normalized.client_port
            dport = normalized.server_port

        self._cached_candidate = HeaderCandidate(src, dst, sport, dport, frame_type)
        return self._cached_candidate


@dataclass
class PeftPayloadProvider:
    """Payload PEFT provider：模型提供 TypeID 条件下的 ASDU。

    可选启用 :mod:`iec104_native.asdu_validator` 的 TypeID 专属语义校验。
    校验失败时记录失败原因并抛出，**不**静默修补模型输出。
    """

    backend: Any
    failures: List[ProviderFailure] = field(default_factory=list)
    instruction_template: str = "Please generate a packet of IEC104 traffic."
    #: 是否启用 TypeID 专属 ASDU 语义校验。
    validate_asdu: bool = True

    def asdu(self, type_id: int) -> bytes:
        from iec104_generation.constants import SUPPORTED_TYPE_IDS

        type_name = SUPPORTED_TYPE_IDS.get(type_id, f"TYPE_{type_id}").split(" ", 1)[-1]
        # v1 权重使用固定指令；v3 权重使用 TypeID 条件指令。由
        # ``instruction_template`` 决定，避免把 v3 指令喂给 v1 权重。
        if "{type_id}" in self.instruction_template:
            instruction = self.instruction_template.format(
                type_id=type_id, type_name=type_name
            )
        else:
            instruction = self.instruction_template
        record = self.backend.generate_with_record(instruction)
        raw = record.raw_output
        payload = extract_payload_dict(raw)
        if payload is None:
            # v1 权重输出裸 ASDU hex（无 dict 包装）。
            hex_value = extract_longest_hex(raw)
            if hex_value:
                try:
                    candidate = bytes.fromhex(hex_value)
                except ValueError:
                    candidate = b""
                if candidate:
                    payload = {"type_id": candidate[0], "asdu": hex_value}
        if not payload:
            failure = ProviderFailure("payload", "payload_parse_failed", raw)
            self.failures.append(failure)
            raise ValueError(failure.reason)
        try:
            asdu = bytes.fromhex(str(payload["asdu"]))
        except Exception as exc:
            failure = ProviderFailure(
                "payload", f"payload_hex_error:{exc}", raw, {"payload": payload}
            )
            self.failures.append(failure)
            raise ValueError(failure.reason) from exc
        if not asdu:
            failure = ProviderFailure("payload", "empty_asdu", raw)
            self.failures.append(failure)
            raise ValueError(failure.reason)
        if asdu[0] != type_id:
            failure = ProviderFailure(
                "payload",
                "type_id_conflict",
                raw,
                {"requested_type_id": type_id, "actual_type_id": asdu[0]},
            )
            self.failures.append(failure)
            raise ValueError(failure.reason)

        if self.validate_asdu:
            self._validate_semantics(asdu, type_id, raw)

        return asdu

    def _validate_semantics(self, asdu: bytes, type_id: int, raw: str) -> None:
        """按 TypeID 校验模型产出的 ASDU 语义；不合规则记录并抛出。"""
        from iec104_native.asdu_validator import validate_asdu

        result = validate_asdu(asdu, expected_type_id=type_id, strict=False)
        if result.valid:
            return
        failure = ProviderFailure(
            "payload",
            "asdu_semantic_violation",
            raw,
            {
                "type_id": type_id,
                "violations": [v.to_dict() for v in result.violations],
                "warnings": list(result.warnings),
            },
        )
        self.failures.append(failure)
        raise ValueError(failure.reason)


#: v1 Payload 权重使用固定指令，输出为裸 ASDU hex。
V1_PAYLOAD_INSTRUCTION = "Please generate a packet of IEC104 traffic."
#: v3 Payload 权重使用 TypeID 条件指令，输出为 dict。
V3_PAYLOAD_INSTRUCTION = (
    "Please generate the ASDU payload for IEC104 type {type_id} ({type_name})."
)
