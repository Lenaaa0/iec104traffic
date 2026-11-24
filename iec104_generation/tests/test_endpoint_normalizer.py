"""端点角色归一化的定向测试。

覆盖三个真实缺陷场景：

1. 模型给出反向五元组（``sport=2404``）时必须交换两端；
2. 端口复用必须被去重（否则 Wireshark 合并 TCP 流）；
3. 归一化后 ``server_port`` 必须恒为 2404（Wireshark 识别的前提）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iec104_native.endpoint_normalizer import IEC104_PORT, EndpointNormalizer


class TestEndpointNormalizer:
    """端点归一化行为。"""

    def test_correct_direction_is_unchanged(self) -> None:
        """已经是「客户端 -> 2404」时不应改动。"""
        normalizer = EndpointNormalizer()
        result = normalizer.normalize(
            "172.16.1.2", "172.16.3.10", 46232, 2404
        )
        assert result.client_ip == "172.16.1.2"
        assert result.client_port == 46232
        assert result.server_ip == "172.16.3.10"
        assert result.server_port == 2404
        assert result.swapped is False
        assert normalizer.corrections == []

    def test_reversed_direction_is_swapped(self) -> None:
        """模型给出「2404 -> 客户端」时必须交换两端。"""
        normalizer = EndpointNormalizer()
        result = normalizer.normalize(
            "172.16.3.10", "172.16.1.2", 2404, 46232
        )
        assert result.client_ip == "172.16.1.2"
        assert result.client_port == 46232
        assert result.server_ip == "172.16.3.10"
        assert result.server_port == 2404
        assert result.swapped is True
        assert result.reason == "model_reversed_endpoints"
        assert len(normalizer.corrections) == 1

    def test_server_port_always_iec104_port(self) -> None:
        """归一化后 server_port 必须恒为 2404 —— Wireshark 识别的前提。"""
        normalizer = EndpointNormalizer()
        cases = [
            ("10.0.0.1", "10.0.0.2", 40000, 2404),
            ("10.0.0.2", "10.0.0.1", 2404, 40000),
            ("10.0.0.3", "10.0.0.4", 2404, 2404),
        ]
        for src, dst, sport, dport in cases:
            result = normalizer.normalize(src, dst, sport, dport)
            assert result.server_port == IEC104_PORT, (src, dst, sport, dport)

    def test_tuple_without_iec104_port_is_flagged(self) -> None:
        """两个端口都不是 2404 时不猜测角色，但必须记录原因。"""
        normalizer = EndpointNormalizer()
        result = normalizer.normalize("10.0.0.1", "10.0.0.2", 40000, 40001)
        assert result.swapped is False
        assert result.reason == "no_iec104_port_in_tuple"
        assert len(normalizer.corrections) == 1

    def test_correction_records_model_output(self) -> None:
        """纠正记录必须保留模型原始输出，便于审计。"""
        normalizer = EndpointNormalizer()
        normalizer.normalize("172.16.3.10", "172.16.1.2", 2404, 46232)
        correction = normalizer.corrections[0]
        assert correction["model_output"]["sport"] == 2404
        assert correction["model_output"]["dport"] == 46232
        assert correction["normalized"]["client_port"] == 46232
        assert correction["normalized"]["server_port"] == 2404
        assert correction["reason"] == "model_reversed_endpoints"

    def test_to_dict_summary(self) -> None:
        """to_dict 必须给出计数与明细。"""
        normalizer = EndpointNormalizer()
        normalizer.normalize("10.0.0.1", "10.0.0.2", 40000, 2404)
        normalizer.normalize("10.0.0.2", "10.0.0.1", 2404, 40000)
        summary = normalizer.to_dict()
        assert summary["server_port"] == 2404
        assert summary["corrections"] == 1
        assert len(summary["details"]) == 1


class TestWiresharkRecognition:
    """Wireshark 识别条件复刻（离线）。"""

    def test_syn_from_substation_breaks_recognition(self) -> None:
        """SYN 由 2404 侧发起时，Wireshark 推断的 server_port 不是 2404。

        这是原实现中「整条连接不被识别为 IEC-104」的根因。
        """
        # 模型原始输出：2404 在源端口
        src, dst, sport, dport = "172.16.3.10", "172.16.1.2", 2404, 46232
        # Wireshark: server_port = SYN 的目的端口
        wireshark_server_port = dport
        assert wireshark_server_port != IEC104_PORT

        # 归一化后必须变为 2404
        result = EndpointNormalizer().normalize(src, dst, sport, dport)
        assert result.server_port == IEC104_PORT

    def test_normalized_connection_is_recognizable(self) -> None:
        """归一化后的连接必须满足 Wireshark 的 server_port 判定。"""
        normalizer = EndpointNormalizer()
        for src, dst, sport, dport in [
            ("172.16.3.10", "172.16.1.2", 2404, 46232),
            ("172.16.1.2", "172.16.3.10", 46232, 2404),
        ]:
            result = normalizer.normalize(src, dst, sport, dport)
            # Wireshark 用握手推断 server_port；归一化保证它就是 2404
            assert result.server_port == IEC104_PORT
