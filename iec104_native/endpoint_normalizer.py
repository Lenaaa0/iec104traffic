"""IEC-104 端点角色归一化。

真实变电站的 IEC-104 连接有两个不变量：

1. **被控站（RTU/IED）监听 2404 端口**；主站（控制站）主动连接它。
2. 因此 TCP 三次握手的 **SYN 必须由主站发起**，子站回 SYN-ACK。
   这条不变量直接决定 Wireshark 能否识别流量：
   Wireshark 的 ``iec60870_104`` dissector 只挂在 TCP 2404 端口上，
   并且用握手推断出的 ``server_port`` 去选 dissector
   （见 ``epan/dissectors/packet-tcp.c`` 中 ``try_server_port`` 分支）。
   若 SYN 由 2404 侧发起，Wireshark 会推断 ``server_port`` 为临时端口，
   从而**整条连接都不会被识别为 IEC-104**。

本模块把模型给出的五元组归一化成「主站=client / 子站=server(dport=2404)」，
并记录纠正审计。纠正**只交换端点角色**，不改写 IP 与端口数值本身——
模型采样的端口分布正是我们想要的真实感来源。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

#: IEC-104 的标准 TCP 端口。
IEC104_PORT = 2404


@dataclass(frozen=True)
class NormalizedEndpoint:
    """归一化后的连接端点。

    Attributes:
        client: 主站（控制站）端点，**主动发起 TCP 连接**。
        server: 子站（被控站）端点，监听 2404 端口，**被动接受连接**。
        swapped: 是否纠正了模型给出的方向。
        reason: 纠正原因（未纠正时为空）。
    """

    client_ip: str
    client_port: int
    server_ip: str
    server_port: int
    swapped: bool = False
    reason: str = ""

    @property
    def src(self) -> str:
        """兼容 :class:`~iec104_native.scripts.build_planner_flow.HeaderCandidate`。"""
        return self.client_ip

    @property
    def dst(self) -> str:
        return self.server_ip

    @property
    def sport(self) -> int:
        return self.client_port

    @property
    def dport(self) -> int:
        return self.server_port

    def to_dict(self) -> Dict[str, Any]:
        return {
            "client_ip": self.client_ip,
            "client_port": self.client_port,
            "server_ip": self.server_ip,
            "server_port": self.server_port,
            "swapped": self.swapped,
            "reason": self.reason,
        }


@dataclass
class EndpointNormalizer:
    """把模型给出的五元组归一化为「主站发起 / 子站 2404 监听」。

    Args:
        server_port: 子站监听端口，默认 2404。
        strict: 为 ``True`` 时，若模型输出既不是 ``dport=2404`` 也不是
            ``sport=2404``（即两个端口都不是 2404），则不做任何纠正，
            保持模型原样并记录原因。真实数据中不会出现这种组合，
            但保留该开关以便审计。
    """

    server_port: int = IEC104_PORT
    strict: bool = False
    corrections: List[Dict[str, Any]] = field(default_factory=list)

    def normalize(
        self,
        src: str,
        dst: str,
        sport: int,
        dport: int,
    ) -> NormalizedEndpoint:
        """归一化一组五元组。

        规则：

        * ``dport == server_port``：模型已给出「客户端→2404」方向，
          **无需纠正**。
        * ``sport == server_port`` 且 ``dport != server_port``：
          模型给出的是反向（「2404→客户端」）。**交换**两端，
          使主站成为 client、子站成为 server。
        * 两个端口都不是 ``server_port``：无法判定角色，
          保持原样并记录原因。
        """
        if dport == self.server_port:
            return NormalizedEndpoint(src, sport, dst, dport, swapped=False)

        if sport == self.server_port:
            self.corrections.append(
                {
                    "model_output": {
                        "src": src,
                        "dst": dst,
                        "sport": sport,
                        "dport": dport,
                    },
                    "normalized": {
                        "client_ip": dst,
                        "client_port": dport,
                        "server_ip": src,
                        "server_port": sport,
                    },
                    "reason": "model_reversed_endpoints",
                }
            )
            return NormalizedEndpoint(
                client_ip=dst,
                client_port=dport,
                server_ip=src,
                server_port=sport,
                swapped=True,
                reason="model_reversed_endpoints",
            )

        reason = "no_iec104_port_in_tuple"
        self.corrections.append(
            {
                "model_output": {
                    "src": src,
                    "dst": dst,
                    "sport": sport,
                    "dport": dport,
                },
                "normalized": {
                    "client_ip": src,
                    "client_port": sport,
                    "server_ip": dst,
                    "server_port": dport,
                },
                "reason": reason,
            }
        )
        return NormalizedEndpoint(
            client_ip=src,
            client_port=sport,
            server_ip=dst,
            server_port=dport,
            swapped=False,
            reason=reason,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "server_port": self.server_port,
            "corrections": len(self.corrections),
            "details": self.corrections,
        }
