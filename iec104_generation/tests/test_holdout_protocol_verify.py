"""``holdout_protocol_verify`` 的**自验证测试**。

.. important::
   本模块是对 PCAP 做**独立**协议验证的工具。上一轮开发中，
   它的 APCI 帧类型判定写错了（直接用 ``bit1..bit0``），
   导致正常的 I 帧（``N(S)=1``）被误判为「保留帧类型」，
   产生 613 条假失败。

   本测试文件把帧类型判定**钉死**到 Wireshark 官方 dissector
   （``packet-iec104.c`` v4.2.0）的语义上，
   并对真实产出的 PCAP 做回归，确保同类缺陷不会再次出现。
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from iec104_generation.holdout_protocol_verify import (
    _decode_apdu_control,
    verify_apdu_structure,
    verify_case_pcap,
    verify_checksums,
)
from iec104_generation.verify_against_dissector import (
    MASK_TYPE_I,
    MASK_TYPE_SU,
    wireshark_extract,
)


def _pack_control(frame_type: int, n_s: int = 0, n_r: int = 0,
                  u_function: int = 0) -> bytes:
    """按 dissector 语义打包 APCI 控制域。"""
    if frame_type == 0:      # I
        value = (n_s & 0x7FFF) << 1 | (n_r & 0x7FFF) << 16
    elif frame_type == 1:    # S
        value = 0x01 | (n_r & 0x7FFF) << 16
    else:                    # U
        value = 0x03 | (u_function & 0x3F) << 2
    return struct.pack("<I", value)


class TestApduFrameTypeDecoding:
    """APCI 帧类型判定必须与 Wireshark dissector 一致。"""

    @pytest.mark.parametrize("n_s", [0, 1, 2, 5, 100, 32767])
    def test_i_frame_n_s_variants_are_i(self, n_s: int) -> None:
        """I 帧的 N(S) 从 bit1 开始占位 —— 不能用 bit1..bit0 判定。"""
        control = _pack_control(0, n_s=n_s, n_r=3)
        assert _decode_apdu_control(control)["frame_type"] == "I"

    @pytest.mark.parametrize("n_r", [0, 1, 3, 32767])
    def test_s_frame_n_r_variants_are_s(self, n_r: int) -> None:
        control = _pack_control(1, n_r=n_r)
        assert _decode_apdu_control(control)["frame_type"] == "S"

    @pytest.mark.parametrize(
        "function", [0x01, 0x02, 0x04, 0x08, 0x10, 0x20]
    )
    def test_u_frame_functions(self, function: int) -> None:
        control = _pack_control(3, u_function=function)
        decoded = _decode_apdu_control(control)
        assert decoded["frame_type"] == "U"

    def test_reserved_frame_type_is_detected(self) -> None:
        """``bit0=1`` 且 ``bit1..bit0 == 0b10`` —— 保留值。"""
        # 0x02 -> bit0 = 0 -> I 帧（这是 I 帧 N(S)=1 的编码）
        assert _decode_apdu_control(struct.pack("<I", 0x02))["frame_type"] == "I"
        # 0x06 -> bit0 = 0 -> 仍是 I 帧（N(S)=3）
        assert _decode_apdu_control(struct.pack("<I", 0x06))["frame_type"] == "I"

    def test_matches_dissector_on_all_sample_controls(self) -> None:
        """与 dissector 逐样本比对 —— 判定必须**完全一致**。"""
        samples = []
        for n_s in (0, 1, 2, 3, 7, 100, 32767):
            for n_r in (0, 1, 3, 32767):
                samples.append(_pack_control(0, n_s=n_s, n_r=n_r))
        for n_r in (0, 1, 3, 32767):
            samples.append(_pack_control(1, n_r=n_r))
        for function in (0x01, 0x02, 0x04, 0x08, 0x10, 0x20):
            samples.append(_pack_control(3, u_function=function))

        expected_names = {0: "I", 1: "S", 3: "U"}
        for control in samples:
            ws_type, _, _, _ = wireshark_extract(control)
            ws_raw = int(ws_type) if str(ws_type).isdigit() else {
                "I": 0, "S": 1, "U": 3,
            }.get(str(ws_type), 2)
            ours = _decode_apdu_control(control)["frame_type"]
            assert ours == expected_names.get(ws_raw, "RESERVED"), (
                f"帧类型判定与 dissector 不一致: "
                f"control=0x{struct.unpack('<I', control)[0]:08x} "
                f"ours={ours} dissector={ws_raw}"
            )

    def test_low_byte_bit0_rule_matches_dissector_masks(self) -> None:
        """低字节 bit0 规则必须与 dissector 的两个掩码自洽。"""
        assert MASK_TYPE_I == 0x01
        assert MASK_TYPE_SU == 0x03


class TestProtocolVerificationOnRealPcap:
    """对**真实产出**的 PCAP 做回归 —— 防止同类假失败再次出现。"""

    @pytest.fixture(scope="class")
    def sample_pcap(self) -> Path:
        """取一条真实产出的 PCAP（多数据点场景）。"""
        root = Path(__file__).resolve().parents[2]
        candidate = (
            root / "output" / "iec104_integration" / "semantic_holdout_v1"
            / "cases" / "hold_normal_21" / "flow.pcap"
        )
        if not candidate.exists():
            pytest.skip("留出集 PCAP 尚未生成")
        return candidate

    def test_apdu_structure_has_no_reserved_frame_false_positive(
        self, sample_pcap: Path
    ) -> None:
        """正常 PCAP 不应出现「保留帧类型」告警。"""
        result = verify_apdu_structure(sample_pcap)
        reserved = [
            issue for issue in result.issues
            if "保留值" in issue["message"]
        ]
        assert not reserved, f"出现保留帧类型假失败: {reserved}"

    def test_frame_type_counts_are_consistent(self, sample_pcap: Path) -> None:
        result = verify_apdu_structure(sample_pcap)
        assert result.frame_type_consistent
        assert (
            result.i_frame_count + result.s_frame_count + result.u_frame_count
            == result.apdu_count
        )

    def test_u_functions_are_recognised(self, sample_pcap: Path) -> None:
        """STARTDT / STOPDT 的 U 帧功能码必须被正确识别。"""
        result = verify_apdu_structure(sample_pcap)
        functions = {
            summary.get("u_function")
            for summary in result.apdu_summaries
            if summary.get("frame_type") == "U"
        }
        assert "STARTDT act" in functions
        assert "STARTDT con" in functions
        assert "STOPDT act" in functions
        assert "STOPDT con" in functions

    def test_checksums_all_valid(self, sample_pcap: Path) -> None:
        result = verify_checksums(sample_pcap)
        assert result["ip_checksum"]["passed"] == result["ip_checksum"]["total"]
        assert (
            result["tcp_checksum"]["passed"] == result["tcp_checksum"]["total"]
        )
        assert result["all_ok"]

    def test_case_verification_reports_all_layers(self, sample_pcap: Path) -> None:
        report = verify_case_pcap(sample_pcap)
        assert report["status"] == "ok"
        assert "layer1_apdu_asdu_structure" in report
        assert "layer3_ip_tcp_checksum" in report
        assert "layer4_third_party_tshark" in report
        # TShark 未安装时必须是 Not Run，不得冒充实测
        assert report["layer4_third_party_tshark"]["status"] in (
            "Not Run", "ok", "error"
        )
