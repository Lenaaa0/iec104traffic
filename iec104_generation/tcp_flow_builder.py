"""双向 TCP/IEC104 流构造器。

与 TrafficLLM 原有的 ``tutorials/generation.py::flow_pcap_generation()`` 的
关键区别：

原实现把**若干独立包的十六进制**拼成一个 pcap 文件，所有包共用同一份
IP/TCP 头（同一 src/dst/port），Seq 恒为 0，没有握手、没有 ACK、没有
双向关系。

本模块构造的是**具备因果链的 TCP 会话**：

* 三次握手（SYN / SYN-ACK / ACK），Seq/Ack 严格对应；
* 双向数据传输，**每个方向的 TCP Seq 按该方向实际发出的 payload 长度递增**；
* 每个包的 **Ack 字段 = 对端已发送字节数 + 1**（SYN/FIN 各占 1 序号）；
* 四次挥手（FIN / FIN-ACK / ACK）；
* IP / TCP 校验和由 scapy 真实计算。

.. warning::
   本模块生成的是**离线构造的合成通信记录**，用于 PCAP 评估与检测器测试。
   它**不等同于**真实操作系统 TCP Socket 会话：不包含真实网络中的重传、
   拥塞控制、窗口自适应、乱序等行为。这些行为无法从离线构造的 PCAP 中
   得到证明。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from scapy.all import IP, TCP, Ether, Raw

from .schema import (
    AttackScenario,
    Direction,
)


@dataclass
class TcpEndpoint:
    """TCP 端点。"""

    ip: str
    port: int
    mac: str = "02:00:00:00:00:01"

    def opposite(self) -> "TcpEndpoint":
        """返回对端（IP/端口互换，MAC 也互换）。"""
        return TcpEndpoint(
            ip=self.ip,
            port=self.port,
            mac=self.mac,
        )


@dataclass
class _DirectionState:
    """单向的 TCP 序号状态。"""

    #: 下一个要发送的 Seq。
    next_seq: int
    #: 已经收到的对方字节数（不含 SYN/FIN 占用的序号）。
    acked_bytes: int = 0
    #: 对端已确认到（含 SYN/FIN）的字节数。
    peer_ack: int = 0

    def consume(self, payload_len: int) -> None:
        """发送 ``payload_len`` 字节后推进 Seq。"""
        self.next_seq += payload_len


@dataclass
class TcpFlowBuilder:
    """构造双向 TCP 会话。

    Args:
        client: 控制站侧端点（发起 TCP 连接的一方）。
        server: 被控站侧端点。
        client_isn: 客户端初始序号 (ISN)。
        server_isn: 服务端初始序号 (ISN)。
        base_timestamp: 流的起始时间戳（Unix 时间，秒）。
        mac_client: 客户端 MAC。
        mac_server: 服务端 MAC。
    """

    client: TcpEndpoint
    server: TcpEndpoint
    client_isn: int = 1000
    server_isn: int = 5000
    base_timestamp: float = 0.0
    mac_client: str = "02:00:00:00:00:01"
    mac_server: str = "02:00:00:00:00:02"
    #: 客户端窗口大小。
    window: int = 8192
    #: 训练侧头字段画像 {"server": {...}, "client": {...}}：ttl/window 为
    #: 频率字典，ipid_mode 为 monotonic/random，syn_options 为选项序列列表。
    #: 未提供时保持原有默认头字段行为。
    wire: Optional[Dict] = None
    rng: Optional[random.Random] = None

    _client_state: _DirectionState = field(init=False)
    _server_state: _DirectionState = field(init=False)
    _packets: List[object] = field(init=False, default_factory=list)
    _time: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        """初始化双向序号状态。"""
        # SYN 会消耗 1 个序号，因此初始 next_seq = ISN + 1。
        self._client_state = _DirectionState(next_seq=self.client_isn + 1)
        self._server_state = _DirectionState(next_seq=self.server_isn + 1)
        self._rng = self.rng if self.rng is not None else random.Random(0)
        self._ipid = {True: None, False: None}

    def _sample(self, dist, default):
        """按频率字典加权抽样；空画像回退默认值。"""
        if not dist:
            return default
        keys = list(dist)
        weights = list(dist.values())
        return int(self._rng.choices(keys, weights=weights, k=1)[0])

    @staticmethod
    def _scapy_options(sequence):
        """把画像中的选项序列转成 scapy TCP options。"""
        result = []
        for item in sequence or []:
            if isinstance(item, list) and len(item) == 2:
                result.append((item[0], item[1]))
            elif item == "SAckOK":
                result.append(("SAckOK", b""))
            else:
                result.append((item, None))
        return result

    # -- 时间管理 -------------------------------------------------------

    def _advance_time(self, delta: float) -> None:
        """推进当前流时间。"""
        self._time += delta

    @property
    def current_time(self) -> float:
        """当前流时间（相对 base_timestamp 的偏移）。"""
        return self._time

    # -- 包构造 ---------------------------------------------------------

    def _build_packet(
        self,
        src: TcpEndpoint,
        dst: TcpEndpoint,
        src_mac: str,
        dst_mac: str,
        seq: int,
        ack: int,
        flags: str,
        payload: bytes = b"",
    ) -> object:
        """构造一个 TCP 包（scapy 会自动计算 IP/TCP 校验和与长度）。

        提供 wire 画像时，按训练侧统计设置 TTL、窗口、IP-ID 策略与 SYN
        选项；否则保持原有默认头字段行为。
        """
        is_server = src.ip == self.server.ip
        profile = (self.wire or {}).get("server" if is_server else "client") or {}
        ttl = self._sample(profile.get("ttl"), 64)
        window = self._sample(profile.get("window"), self.window)
        ip_id = None
        if profile.get("ipid_mode") == "monotonic":
            if self._ipid[is_server] is None:
                self._ipid[is_server] = self._rng.randrange(0, 65536)
            else:
                self._ipid[is_server] = (self._ipid[is_server] + 1) % 65536
            ip_id = self._ipid[is_server]
        elif profile.get("ipid_mode") == "random":
            ip_id = self._rng.randrange(0, 65536)
        kwargs = {}
        if ip_id is not None:
            kwargs["id"] = ip_id
        tcp_kwargs = dict(
            sport=src.port,
            dport=dst.port,
            seq=seq,
            ack=ack,
            flags=flags,
            window=window,
        )
        if "S" in flags and profile.get("syn_options"):
            options = self._scapy_options(self._sample(profile["syn_options"], None))
            if options:
                tcp_kwargs["options"] = options
        pkt = (
            Ether(src=src_mac, dst=dst_mac)
            / IP(src=src.ip, dst=dst.ip, ttl=ttl, **kwargs)
            / TCP(**tcp_kwargs)
        )
        if payload:
            pkt = pkt / Raw(load=payload)
        return pkt

    def _emit(self, pkt: object) -> None:
        """把包写入流并设置时间戳。"""
        pkt.time = self.base_timestamp + self._time
        self._packets.append(pkt)

    # -- 握手 / 挥手 ----------------------------------------------------

    def handshake(self, rtt: float = 0.001) -> None:
        """执行 TCP 三次握手。

        序号关系：
          * SYN: seq = client_isn, ack = 0, flags = S
          * SYN-ACK: seq = server_isn, ack = client_isn + 1, flags = SA
          * ACK: seq = client_isn + 1, ack = server_isn + 1, flags = A
        """
        # 1. SYN
        self._emit(
            self._build_packet(
                self.client,
                self.server,
                self.mac_client,
                self.mac_server,
                seq=self.client_isn,
                ack=0,
                flags="S",
            )
        )
        self._advance_time(rtt)

        # 2. SYN-ACK
        self._emit(
            self._build_packet(
                self.server,
                self.client,
                self.mac_server,
                self.mac_client,
                seq=self.server_isn,
                ack=self.client_isn + 1,
                flags="SA",
            )
        )
        self._advance_time(rtt)

        # 3. ACK
        self._emit(
            self._build_packet(
                self.client,
                self.server,
                self.mac_client,
                self.mac_server,
                seq=self.client_isn + 1,
                ack=self.server_isn + 1,
                flags="A",
            )
        )
        self._advance_time(rtt)

    def send_data(
        self,
        direction: Direction,
        payload: bytes,
        delay: float = 0.0,
        flags: str = "PA",
    ) -> None:
        """发送一个带负载的数据包。

        Args:
            direction: 数据方向。
            payload: TCP 负载（IEC104 APDU 字节）。
            delay: 发送前的等待时间（秒，**相对当前时间**）。
            flags: TCP 标志位。
        """
        self._advance_time(delay)

        if direction == Direction.CONTROL_TO_MONITOR:
            src, dst = self.client, self.server
            src_mac, dst_mac = self.mac_client, self.mac_server
            state = self._client_state
            peer_state = self._server_state
        else:
            src, dst = self.server, self.client
            src_mac, dst_mac = self.mac_server, self.mac_client
            state = self._server_state
            peer_state = self._client_state

        seq = state.next_seq
        # ACK = 对端已发送字节数 + 1（SYN/FIN 各占 1 个序号）
        ack = peer_state.next_seq

        self._emit(
            self._build_packet(
                src, dst, src_mac, dst_mac, seq=seq, ack=ack, flags=flags, payload=payload
            )
        )
        state.consume(len(payload))
        peer_state.acked_bytes += len(payload)
        self._advance_time(0.0002)

    def send_data_at(
        self,
        direction: Direction,
        payload: bytes,
        absolute_time: float,
        flags: str = "PA",
    ) -> None:
        """在**绝对时间点**发送一个带负载的数据包。

        .. important::
           与 :meth:`send_data` 的区别：``absolute_time`` 是**相对流起始
           时刻的绝对偏移**，而不是「再等多久」。

           场景模型的 ``offset_seconds`` 字段的契约是
           **「相对流起始的时间偏移」**（见
           :attr:`iec104_generation.schema.AttackEvent.offset_seconds`），
           因此按场景时间轴构造流时**必须**使用本方法。
           若误用 :meth:`send_data` 的累加语义，时间戳会变成偏移量的
           **前缀和**，导致帧间隔随时间线性放大
           （实测缺陷：声明 5ms 间隔的洪泛流，实际间隔从 1.45ms 增长到
           30ms，总跨度 1.20s 而非声明的 0.20s）。

        Args:
            direction: 数据方向。
            payload: TCP 负载（IEC104 APDU 字节）。
            absolute_time: 相对流起始时刻的绝对时间偏移（秒）。
            flags: TCP 标志位。
        """
        # ``self._time`` 是**相对 base_timestamp 的偏移**（秒），
        # 而 ``_emit`` 会把它加上 base_timestamp 得到绝对时间戳。
        # 因此这里必须写入**相对偏移**，不能写绝对时刻，
        # 否则 base_timestamp 会被重复累加一次。
        if absolute_time > self._time:
            self._time = absolute_time

        if direction == Direction.CONTROL_TO_MONITOR:
            src, dst = self.client, self.server
            src_mac, dst_mac = self.mac_client, self.mac_server
            state = self._client_state
            peer_state = self._server_state
        else:
            src, dst = self.server, self.client
            src_mac, dst_mac = self.mac_server, self.mac_client
            state = self._server_state
            peer_state = self._client_state

        seq = state.next_seq
        ack = peer_state.next_seq

        self._emit(
            self._build_packet(
                src, dst, src_mac, dst_mac, seq=seq, ack=ack, flags=flags, payload=payload
            )
        )
        state.consume(len(payload))
        peer_state.acked_bytes += len(payload)
        self._advance_time(0.0002)

    def send_ack(self, direction: Direction, delay: float = 0.0) -> None:
        """发送一个纯 ACK 包（不携带负载）。"""
        self._advance_time(delay)
        if direction == Direction.CONTROL_TO_MONITOR:
            src, dst = self.client, self.server
            src_mac, dst_mac = self.mac_client, self.mac_server
            state = self._client_state
            peer_state = self._server_state
        else:
            src, dst = self.server, self.client
            src_mac, dst_mac = self.mac_server, self.mac_client
            state = self._server_state
            peer_state = self._client_state

        self._emit(
            self._build_packet(
                src,
                dst,
                src_mac,
                dst_mac,
                seq=state.next_seq,
                ack=peer_state.next_seq,
                flags="A",
            )
        )

    def teardown(self, rtt: float = 0.001) -> None:
        """执行 TCP 四次挥手。

        序号关系：
          * FIN (client): seq = client_next, ack = server_next, flags = FA
          * FIN-ACK (server): seq = server_next, ack = client_next + 1, flags = FA
          * ACK (client): seq = client_next + 1, ack = server_next + 1, flags = A
        """
        client_seq = self._client_state.next_seq
        server_seq = self._server_state.next_seq

        # 1. client FIN
        self._emit(
            self._build_packet(
                self.client,
                self.server,
                self.mac_client,
                self.mac_server,
                seq=client_seq,
                ack=server_seq,
                flags="FA",
            )
        )
        self._client_state.next_seq += 1
        self._advance_time(rtt)

        # 2. server FIN-ACK
        self._emit(
            self._build_packet(
                self.server,
                self.client,
                self.mac_server,
                self.mac_client,
                seq=server_seq,
                ack=client_seq + 1,
                flags="FA",
            )
        )
        self._server_state.next_seq += 1
        self._advance_time(rtt)

        # 3. client ACK
        self._emit(
            self._build_packet(
                self.client,
                self.server,
                self.mac_client,
                self.mac_server,
                seq=client_seq + 1,
                ack=server_seq + 1,
                flags="A",
            )
        )
        self._advance_time(rtt)

    # -- 输出 -----------------------------------------------------------

    @property
    def packets(self) -> List[object]:
        """已构造的包列表。"""
        return list(self._packets)

    def build_scenario_flow(
        self,
        scenario: AttackScenario,
        interleaved_ack: bool = True,
    ) -> List[object]:
        """按攻击场景构造完整的双向流。

        流程：
          1. TCP 三次握手
          2. 逐条发送场景事件（每个事件生成一个 APDU）
          3. 纯 ACK 确认（可选）
          4. TCP 四次挥手

        .. warning::
           **本方法使用累加延迟语义**（``delay=event.offset_seconds``），
           时间戳等于 ``offset_seconds`` 的前缀和。
           这是上一阶段的历史行为，**保持不变**以保证历史结果可复现。

           若需要「事件时间偏移 = 实际 PCAP 时间偏移」的正确时序，
           请使用 :meth:`build_scenario_flow_at`。
           本轮 V2 评测使用的是 :meth:`build_scenario_flow_at`。

        Args:
            scenario: 攻击场景。
            interleaved_ack: 是否在数据方向上插入纯 ACK 包。

        Returns:
            包列表。
        """
        from .event_generator import ScenarioEncoder

        encoder = ScenarioEncoder(scenario)
        self.handshake()

        for event, apdu_bytes, direction in encoder.iter_encoded_events():
            self.send_data(direction, apdu_bytes, delay=event.offset_seconds)
            if interleaved_ack:
                self.send_ack(direction)

        self.teardown()
        return self.packets

    def build_scenario_flow_at(
        self,
        scenario: AttackScenario,
        interleaved_ack: bool = True,
    ) -> List[object]:
        """按攻击场景构造完整的双向流，**严格对齐场景时间轴**。

        与 :meth:`build_scenario_flow` 的唯一区别是时间语义：
        本方法把 ``event.offset_seconds`` 当作**绝对时间偏移**处理，
        因此 PCAP 中每个数据帧的时间戳 = ``base_timestamp + offset_seconds``，
        **帧间隔等于场景声明的间隔**。

        Args:
            scenario: 攻击场景。
            interleaved_ack: 是否在数据方向上插入纯 ACK 包。

        Returns:
            包列表。
        """
        from .event_generator import ScenarioEncoder

        encoder = ScenarioEncoder(scenario)
        self.handshake()

        for event, apdu_bytes, direction in encoder.iter_encoded_events():
            self.send_data_at(direction, apdu_bytes, event.offset_seconds)
            if interleaved_ack:
                self.send_ack(direction)

        self.teardown()
        return self.packets
