"""真实 Socket 互操作测试：本模块 vs 第三方 IEC104 实现（go-iec104）。

与离线 PCAP 解析的**根本区别**
--------------------------------

本脚本建立**真实的 TCP 连接**，双方通过 ``localhost`` 上的真实 Socket
交换 IEC104 报文。它不是「把 PCAP 喂给解析器」。

两类测试
--------

**测试 A —— 第三方客户端解析本模块生成的数据**

1. 本模块作为**被控站（服务端）**在 ``127.0.0.1:<port>`` 上监听；
2. 第三方客户端（go-iec104）连入，完成 TCP 三次握手与 STARTDT act/con；
3. 本模块用**自己的编码器**发送当前已支持的 ASDU；
4. 第三方客户端解析这些 ASDU，把 TypeID / COT / CA / IOA / 业务值
   写回结果 JSON；
5. 本脚本逐字段比对第三方解析结果与内部期望值。

**测试 B —— 本模块解析第三方实现产生的数据**

1. 第三方实现作为**被控站（服务端）**监听；
2. 本模块作为**控制站（客户端）**连入，完成 STARTDT act/con；
3. 第三方服务端发送当前已支持的 ASDU；
4. 本模块用**自己的解析器**解析收到的 ASDU；
5. 逐字段比对双方解析结果。

.. important::
   **关于抓包**
   本环境**没有 root 权限**，无法使用 ``tcpdump`` / ``dumpcap`` 抓取
   真实网卡流量（``CAP_NET_RAW`` 不可用、``wireshark`` 用户组不可加入）。
   因此本脚本**不伪造**抓包文件，而是在每个 Socket 读写点**同步记录**
   报文字节，并据此重建 PCAP。这些 PCAP 是**由真实 Socket 会话的字节
   重建**的，而不是由第三方抓包工具抓取的——报告中会明确标注这一区别。

   重建的 PCAP 仍然会被 TShark 独立解析，因此「真实互操作」与
   「第三方离线解析」两条链路都得到验证，但二者**不混为一谈**。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# 允许直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from iec104_generation.apdu_encoder import (  # noqa: E402
    encode_i_frame,
    encode_s_frame,
    encode_u_frame,
    parse_apdu,
    u_function_name,
)
from iec104_generation.asdu_encoder import encode_asdu, parse_asdu  # noqa: E402
from iec104_generation.constants import (  # noqa: E402
    ApduType,
    CotCause,
    TypeID,
    UFrameFunction,
)
from iec104_generation.schema import AsduEvent  # noqa: E402

from tshark_backend import find_tshark, parse_pcap, probe  # noqa: E402

#: go-iec104 第三方实现的版本标识（用于报告溯源）。
THIRD_PARTY_NAME = "otfabric/go-iec104"
THIRD_PARTY_LICENSE = "MIT"

#: 互操作测试默认监听端口（使用高端口避免与真实 IEC104 服务冲突）。
DEFAULT_PORT = 24104

#: IEC 60870-5-104 标准端口。重建 PCAP 时服务端端口使用该值，
#: 使 Wireshark 默认的 TCP 2404 启发式能自动启用 IEC104 dissector。
IEC104_STANDARD_PORT = 2404

#: 双方在收到对端 I 帧后应发送 S 帧确认。N(R) 语义：
#: 发送方携带的 N(R) = 它已收到的对端 I 帧数（IEC 60870-5-104 §5）。
def _next_nr(current: int) -> int:
    """推进 N(R)。"""
    return current + 1


# ---------------------------------------------------------------------------
# 线路上记录的报文
# ---------------------------------------------------------------------------


@dataclass
class WireRecord:
    """一次真实 Socket 读写的记录。"""

    direction: str  # "tx" / "rx"
    payload: bytes
    timestamp: float

    def to_dict(self) -> Dict:
        """转为字典（payload 以 hex 表示）。"""
        return {
            "direction": self.direction,
            "payload_hex": self.payload.hex(),
            "timestamp": self.timestamp,
        }


class RecordingSocket:
    """包装一个真实 Socket，记录所有收发字节。

    .. note::
       这是**真实** Socket——只是额外记录了字节流，供后续重建 PCAP 与
       TShark 独立解析使用。
    """

    def __init__(self, sock: socket.socket, label: str) -> None:
        self._sock = sock
        self.label = label
        self.records: List[WireRecord] = []
        self._buffer = b""
        self._lock = threading.Lock()

    # -- 原始 Socket 能力 ------------------------------------------------

    def settimeout(self, timeout: Optional[float]) -> None:
        """设置超时。"""
        self._sock.settimeout(timeout)

    def gettimeout(self) -> Optional[float]:
        """获取超时。"""
        return self._sock.gettimeout()

    def fileno(self) -> int:
        """返回底层文件描述符。"""
        return self._sock.fileno()

    def close(self) -> None:
        """关闭底层 Socket。"""
        try:
            self._sock.close()
        except OSError:
            pass

    def shutdown(self, how: int) -> None:
        """关闭读写方向。"""
        try:
            self._sock.shutdown(how)
        except OSError:
            pass

    # -- 记录化的收发 ---------------------------------------------------

    def sendall(self, data: bytes) -> None:
        """发送数据并记录。"""
        self._sock.sendall(data)
        with self._lock:
            self.records.append(WireRecord("tx", data, time.time()))

    def send(self, data: bytes) -> int:
        """发送数据并记录，返回发送字节数。"""
        n = self._sock.send(data)
        with self._lock:
            self.records.append(WireRecord("tx", data[:n], time.time()))
        return n

    def recv(self, size: int) -> bytes:
        """接收数据并记录。"""
        data = self._sock.recv(size)
        if data:
            with self._lock:
                self.records.append(WireRecord("rx", data, time.time()))
        return data

    # -- 缓冲读取 -------------------------------------------------------

    def read_apdu(self, timeout: float) -> Optional[bytes]:
        """读取一个完整的 APDU（自动处理 TCP 分片）。

        Returns:
            APDU 字节；超时或对端关闭时返回 ``None``。
        """
        deadline = time.time() + timeout
        while True:
            if len(self._buffer) >= 2:
                declared = self._buffer[1]
                total = 6 + (declared - 4)
                if len(self._buffer) >= total:
                    apdu = self._buffer[:total]
                    self._buffer = self._buffer[total:]
                    return apdu
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            self.settimeout(min(remaining, 0.5))
            try:
                chunk = self.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            self._buffer += chunk


# ---------------------------------------------------------------------------
# 本模块的最小 IEC104 服务端（测试 A 用）
# ---------------------------------------------------------------------------


class ModuleIec104Server:
    """本模块实现的最小 IEC104 被控站（仅用于互操作测试）。

    .. important::
       本类**不属于**离线 PCAP 生成逻辑，**不修改**既有编码器。
       它只是把本模块的编码器 / 解析器接到一个真实 Socket 上。
    """

    def __init__(self, port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> None:
        self.host = host
        self.port = port
        self._listener: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        #: 收到的 ASDU（由本模块解析器解析的结果）。
        self.received_asdus: List[Dict] = []
        #: 接收到的原始 APDU 字节。
        self.received_apdus: List[bytes] = []
        self.error: Optional[str] = None
        self.peer_connected = False
        self.startdt_seen = False
        self.stopdt_seen = False
        self._conn: Optional[RecordingSocket] = None
        self._ready = threading.Event()
        self._client_done = threading.Event()
        #: 发出 STARTDT con 之后置位，表示可以注入 ASDU。
        self._data_started = threading.Event()
        #: 本端发出的 I 帧计数（用于 N(R) 与 N(S)）。
        self._sent_i_count = 0

    # -- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        """开始监听。"""
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((self.host, self.port))
        self._listener.listen(1)
        self._listener.settimeout(0.5)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        # 监听套接字已经就绪（bind/listen 成功），立即置位。
        self._ready.set()

    def stop(self) -> None:
        """停止服务。"""
        self._stop.set()
        if self._conn is not None:
            self._conn.close()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3)

    def wait_ready(self, timeout: float = 5.0) -> bool:
        """等待监听就绪。"""
        return self._ready.wait(timeout)

    def wait_data_started(self, timeout: float = 10.0) -> bool:
        """等待 STARTDT con 发出（数据��输已启用）。"""
        return self._data_started.wait(timeout)

    def wait_client_done(self, timeout: float = 10.0) -> bool:
        """等待客户端会话结束。"""
        return self._client_done.wait(timeout)

    @property
    def actual_port(self) -> int:
        """实际监听端口。"""
        assert self._listener is not None
        return self._listener.getsockname()[1]

    @property
    def wire_records(self) -> List[WireRecord]:
        """本端记录的全部字节。"""
        if self._conn is None:
            return []
        return list(self._conn.records)

    # -- 会话处理 -------------------------------------------------------

    def _accept_loop(self) -> None:
        """接受连接并处理会话。"""
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = self._listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                self._conn = RecordingSocket(conn, "module_server")
                self.peer_connected = True
                try:
                    self._serve()
                except Exception as exc:  # noqa: BLE001
                    self.error = f"{type(exc).__name__}: {exc}"
                finally:
                    self._conn.close()
                    self._client_done.set()
                    break
        finally:
            self._ready.set()

    def _serve(self) -> None:
        """处理一个客户端会话。"""
        conn = self._conn
        assert conn is not None
        conn.settimeout(0.5)
        deadline = time.time() + 30.0
        while not self._stop.is_set() and time.time() < deadline:
            try:
                apdu_bytes = conn.read_apdu(timeout=0.5)
            except Exception as exc:  # noqa: BLE001
                self.error = f"读取 APDU 失败: {exc}"
                break
            if apdu_bytes is None:
                if self._stop.is_set():
                    break
                # 超时不代表对端关闭，继续等待
                continue
            self._handle_apdu(conn, apdu_bytes)

    def _handle_apdu(self, conn: RecordingSocket, apdu_bytes: bytes) -> None:
        """处理一个收到的 APDU 并作出响应。"""
        self.received_apdus.append(apdu_bytes)
        try:
            parsed = parse_apdu(apdu_bytes)
        except Exception as exc:  # noqa: BLE001
            self.error = f"APDU 解析失败: {exc}"
            return

        if parsed.apdu_type == ApduType.U:
            fn = parsed.u_function
            if fn == UFrameFunction.STARTDT_ACT:
                self.startdt_seen = True
                conn.sendall(encode_u_frame(UFrameFunction.STARTDT_CON))
                self._data_started.set()
            elif fn == UFrameFunction.STOPDT_ACT:
                self.stopdt_seen = True
                conn.sendall(encode_u_frame(UFrameFunction.STOPDT_CON))
            elif fn == UFrameFunction.TESTFR_ACT:
                conn.sendall(encode_u_frame(UFrameFunction.TESTFR_CON))
        elif parsed.apdu_type == ApduType.I:
            try:
                asdu = parse_asdu(parsed.asdu_bytes)
                self.received_asdus.append(
                    {
                        "type_id": asdu.type_id,
                        "cot": asdu.cot,
                        "negated": asdu.negated,
                        "test": asdu.test,
                        "originator": asdu.originator,
                        "ca": asdu.ca,
                        "ioa": asdu.ioa,
                        "elements": asdu.elements,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self.error = f"ASDU 解析失败: {exc}"
            # 用 S 帧确认对端的 I 帧。
            conn.sendall(encode_s_frame(len(self.received_asdus)))

    # -- 测试注入 -------------------------------------------------------

    def send_asdu(self, event: AsduEvent, n_s: Optional[int] = None,
                  n_r: int = 0) -> bytes:
        """用本模块编码器发送一个 I 帧，并返回字节。"""
        conn = self._conn
        assert conn is not None, "客户端尚未连接"
        if n_s is None:
            n_s = self._sent_i_count
        asdu_bytes = encode_asdu(event)
        apdu = encode_i_frame(n_s, n_r, asdu_bytes)
        conn.sendall(apdu)
        self._sent_i_count += 1
        return apdu


# ---------------------------------------------------------------------------
# 本模块的最小 IEC104 客户端（测试 B 用）
# ---------------------------------------------------------------------------


class ModuleIec104Client:
    """本模块实现的最小 IEC104 控制站（仅用于互操作测试）。"""

    def __init__(self, host: str, port: int, timeout: float = 10.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: Optional[RecordingSocket] = None
        self.received_asdus: List[Dict] = []
        self.received_apdus: List[bytes] = []
        self.error: Optional[str] = None
        self.startdt_con_seen = False
        self.stopdt_con_seen = False
        self.s_frames: List[int] = []
        self.u_frames: List[str] = []

    @property
    def wire_records(self) -> List[WireRecord]:
        """记录的全部字节。"""
        return list(self.sock.records) if self.sock else []

    def connect(self) -> None:
        """建立 TCP 连接并完成 STARTDT act/con。"""
        raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock = RecordingSocket(raw, "module_client")
        self.sock.settimeout(self.timeout)

        # STARTDT act
        self.sock.sendall(encode_u_frame(UFrameFunction.STARTDT_ACT))
        apdu = self.sock.read_apdu(timeout=self.timeout)
        if apdu is None:
            raise RuntimeError("等待 STARTDT con 失败")
        parsed = parse_apdu(apdu)
        if (
            parsed.apdu_type != ApduType.U
            or parsed.u_function != UFrameFunction.STARTDT_CON
        ):
            raise RuntimeError(
                f"期望 STARTDT con，实际得到 {parsed.apdu_type} / {parsed.u_function}"
            )
        self.startdt_con_seen = True

    def read_asdus(self, expect: int, timeout: float = 8.0) -> List[Dict]:
        """读取并解析若干个 I 帧。"""
        assert self.sock is not None
        deadline = time.time() + timeout
        while len(self.received_asdus) < expect and time.time() < deadline:
            apdu = self.sock.read_apdu(timeout=min(1.0, max(0.1, deadline - time.time())))
            if apdu is None:
                if time.time() >= deadline:
                    break
                continue
            self._consume(apdu)
        return list(self.received_asdus)

    def _consume(self, apdu_bytes: bytes) -> None:
        """处理一个收到的 APDU。"""
        self.received_apdus.append(apdu_bytes)
        parsed = parse_apdu(apdu_bytes)
        if parsed.apdu_type == ApduType.I:
            asdu = parse_asdu(parsed.asdu_bytes)
            self.received_asdus.append(
                {
                    "type_id": asdu.type_id,
                    "cot": asdu.cot,
                    "negated": asdu.negated,
                    "test": asdu.test,
                    "originator": asdu.originator,
                    "ca": asdu.ca,
                    "ioa": asdu.ioa,
                    "elements": asdu.elements,
                }
            )
            # 回一个 S 帧确认
            assert self.sock is not None
            self.sock.sendall(encode_s_frame(len(self.received_asdus)))
        elif parsed.apdu_type == ApduType.S:
            self.s_frames.append(parsed.n_r or 0)
        elif parsed.apdu_type == ApduType.U:
            name = u_function_name(parsed.u_function)
            self.u_frames.append(name)
            if parsed.u_function == UFrameFunction.STARTDT_CON:
                self.startdt_con_seen = True
            elif parsed.u_function == UFrameFunction.STOPDT_CON:
                self.stopdt_con_seen = True

    def stop_dt(self) -> None:
        """发送 STOPDT act 并等待 con。"""
        assert self.sock is not None
        self.sock.sendall(encode_u_frame(UFrameFunction.STOPDT_ACT))
        deadline = time.time() + self.timeout
        while time.time() < deadline and not self.stopdt_con_seen:
            apdu = self.sock.read_apdu(timeout=1.0)
            if apdu is None:
                break
            self._consume(apdu)

    def close(self) -> None:
        """关闭连接。"""
        if self.sock is not None:
            self.sock.shutdown(socket.SHUT_RDWR)
            self.sock.close()


# ---------------------------------------------------------------------------
# PCAP 重建（由真实 Socket 字节流）
# ---------------------------------------------------------------------------


def rebuild_pcap(
    records: Sequence[WireRecord],
    path: Path,
    server_port: int = IEC104_STANDARD_PORT,
    client_port: int = 24040,
) -> Path:
    """把真实 Socket 的字节记录重建成 PCAP。

    .. note::
       这**不是**抓包文件。它由真实 Socket 会话的字节**重建**，
       目的是让 TShark 能对真实互操作会话做独立解析。

    .. important::
       重建时服务端端口使用 IEC 60870-5-104 标准端口 **2404**，
       这样 Wireshark 默认的 TCP 2404 启发式就能自动把流量交给
       IEC104 dissector，无需 ``decode-as``。客户端端口使用一个
       不会冲突的临时端口。
    """
    from scapy.all import Ether, IP, TCP, Raw, PcapWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    client_ip, server_ip = "127.0.0.1", "127.0.0.1"
    client_seq = 1000
    server_seq = 5000
    base = 1_700_000_000.0
    packets = []
    t = 0.0
    for rec in records:
        t += 0.0005
        if rec.direction == "tx":
            src, dst = client_ip, server_ip
            sport, dport = client_port, server_port
            seq = client_seq
            ack = server_seq
            client_seq += len(rec.payload)
        else:
            src, dst = server_ip, client_ip
            sport, dport = server_port, client_port
            seq = server_seq
            ack = client_seq
            server_seq += len(rec.payload)
        pkt = (
            Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02")
            / IP(src=src, dst=dst)
            / TCP(sport=sport, dport=dport, seq=seq, ack=ack, flags="PA")
            / Raw(load=rec.payload)
        )
        pkt.time = base + t
        packets.append(pkt)

    with PcapWriter(str(path), linktype=1, sync=True) as writer:
        for pkt in packets:
            writer.write(pkt)
    return path


# ---------------------------------------------------------------------------
# 测试用例定义
# ---------------------------------------------------------------------------


@dataclass
class InteropCase:
    """一个互操作测试用例。"""

    name: str
    event: AsduEvent
    #: go-iec104 侧的构造参数。
    harness_value: float = 0.0
    harness_quality: int = 0
    harness_qoi: int = 20
    harness_ql: int = 0
    harness_double_point: int = 0


def build_cases() -> List[InteropCase]:
    """构造覆盖当前已支持 TypeID 的互操作用例。"""
    return [
        InteropCase(
            name="M_SP_NA_1 单点信息",
            event=AsduEvent(
                type_id=int(TypeID.M_SP_NA_1),
                cot=int(CotCause.SPONT),
                ca=1,
                ioa=1001,
                value=1,
                quality=0x00,
            ),
            harness_value=1.0,
        ),
        InteropCase(
            name="M_DP_NA_1 双点信息",
            event=AsduEvent(
                type_id=int(TypeID.M_DP_NA_1),
                cot=int(CotCause.SPONT),
                ca=1,
                ioa=1002,
                value=2,
                quality=0x00,
            ),
            harness_double_point=2,
        ),
        InteropCase(
            name="M_ME_NA_1 归一化测量值",
            event=AsduEvent(
                type_id=int(TypeID.M_ME_NA_1),
                cot=int(CotCause.INROGEN),
                ca=1,
                ioa=1003,
                value=0.5,
                quality=0x00,
            ),
            harness_value=0.5,
        ),
        InteropCase(
            name="M_ME_NB_1 标度化测量值",
            event=AsduEvent(
                type_id=int(TypeID.M_ME_NB_1),
                cot=int(CotCause.INROGEN),
                ca=1,
                ioa=1004,
                value=1234,
                quality=0x00,
            ),
            harness_value=1234.0,
        ),
        InteropCase(
            name="M_ME_NC_1 短浮点测量值",
            event=AsduEvent(
                type_id=int(TypeID.M_ME_NC_1),
                cot=int(CotCause.INROGEN),
                ca=1,
                ioa=1005,
                value=3.5,
                quality=0x00,
            ),
            harness_value=3.5,
        ),
        InteropCase(
            name="M_IT_NA_1 累计量",
            event=AsduEvent(
                type_id=int(TypeID.M_IT_NA_1),
                cot=int(CotCause.INROGEN),
                ca=1,
                ioa=1006,
                value=8888,
                quality=0x00,
            ),
            harness_value=8888.0,
        ),
        InteropCase(
            name="C_SC_NA_1 单命令",
            event=AsduEvent(
                type_id=int(TypeID.C_SC_NA_1),
                cot=int(CotCause.ACT),
                ca=1,
                ioa=1007,
                value=1,
                quality=0x15,  # QL = 21
            ),
            harness_value=1.0,
            harness_ql=21,
        ),
        InteropCase(
            name="C_DC_NA_1 双命令",
            event=AsduEvent(
                type_id=int(TypeID.C_DC_NA_1),
                cot=int(CotCause.ACT),
                ca=1,
                ioa=1008,
                value=2,
                quality=0x0A,  # QL = 10
            ),
            harness_double_point=2,
            harness_ql=10,
        ),
        InteropCase(
            name="C_SE_NA_1 归一化设定值命令",
            event=AsduEvent(
                type_id=int(TypeID.C_SE_NA_1),
                cot=int(CotCause.ACT),
                ca=1,
                ioa=1009,
                value=0.25,
                quality=0x45,  # QL = 69
            ),
            harness_value=0.25,
            harness_ql=69,
        ),
        InteropCase(
            name="C_SE_NB_1 标度化设定值命令",
            event=AsduEvent(
                type_id=int(TypeID.C_SE_NB_1),
                cot=int(CotCause.ACT),
                ca=1,
                ioa=1010,
                value=500,
                quality=0x45,  # QL = 69
            ),
            harness_value=500.0,
            harness_ql=69,
        ),
        InteropCase(
            name="C_IC_NA_1 总召唤命令",
            event=AsduEvent(
                type_id=int(TypeID.C_IC_NA_1),
                cot=int(CotCause.INROGEN),
                ca=1,
                ioa=0,
                value=None,
                quality=20,  # QOI
            ),
            harness_qoi=20,
        ),
    ]


def case_to_job_spec(case: InteropCase) -> Dict:
    """把用例转成 harness 的作业描述。"""
    return {
        "type_id": case.event.type_id,
        "cause": case.event.cot,
        "negative": case.event.negated,
        "test": case.event.test,
        "originator": case.event.originator,
        "ca": case.event.ca,
        "ioa": case.event.ioa,
        "value": case.harness_value,
        "quality": case.harness_quality,
        "qoi": case.harness_qoi,
        "ql": case.harness_ql,
        "double_point": case.harness_double_point,
    }


# ---------------------------------------------------------------------------
# 第三方 harness 的调用
# ---------------------------------------------------------------------------


def harness_binary_path() -> Optional[Path]:
    """定位已编译的第三方 harness 可执行文件。"""
    candidates = [
        Path(__file__).resolve().parent / "go_harness" / "interop-harness",
        Path(__file__).resolve().parent / "go_harness" / "interop-harness.exe",
    ]
    env = os.environ.get("IEC104_INTEROP_HARNESS")
    if env:
        candidates.insert(0, Path(env))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def run_harness(job: Dict, workdir: Path, timeout: float = 90.0) -> Tuple[Dict, str]:
    """调用第三方 harness 并返回 (结果, stderr)。

    Raises:
        RuntimeError: harness 不可用或执行失败。
    """
    binary = harness_binary_path()
    if binary is None:
        raise RuntimeError(
            "未找到第三方 harness 可执行文件。请先构建 tests/interop/go_harness，"
            "或设置 IEC104_INTEROP_HARNESS 环境变量。"
        )
    workdir.mkdir(parents=True, exist_ok=True)
    job_path = workdir / "job.json"
    result_path = workdir / "harness_result.json"
    with job_path.open("w", encoding="utf-8") as fout:
        json.dump(job, fout, ensure_ascii=False, indent=2)

    proc = subprocess.run(
        [str(binary), str(job_path), str(result_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if not result_path.exists():
        raise RuntimeError(
            f"harness 未产出结果文件 (exit={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    with result_path.open("r", encoding="utf-8") as fin:
        result = json.load(fin)
    return result, proc.stderr


def _extract_value(got: Dict, case: InteropCase):
    """从本模块解析出的 ASDU 中取出业务值。"""
    elements = got.get("elements") or {}
    type_id = case.event.type_id
    if type_id in (
        int(TypeID.M_SP_NA_1),
        int(TypeID.M_DP_NA_1),
        int(TypeID.M_ME_NA_1),
        int(TypeID.M_ME_NB_1),
        int(TypeID.M_ME_NC_1),
        int(TypeID.M_IT_NA_1),
        int(TypeID.C_SC_NA_1),
        int(TypeID.C_DC_NA_1),
        int(TypeID.C_SE_NA_1),
        int(TypeID.C_SE_NB_1),
    ):
        return elements.get("value")
    if type_id == int(TypeID.C_IC_NA_1):
        return elements.get("qoi")
    return None


def _values_match(case: InteropCase, want, have) -> bool:
    """按 TypeID 的量化规则比较业务值。"""
    type_id = case.event.type_id
    if type_id in (int(TypeID.M_ME_NA_1), int(TypeID.C_SE_NA_1)):
        return abs(float(want) - float(have)) <= 1.0 / 65536.0
    if type_id == int(TypeID.M_ME_NC_1):
        return abs(float(want) - float(have)) <= 1e-6
    if type_id == int(TypeID.C_IC_NA_1):
        return int(want) == int(have)
    if type_id == int(TypeID.C_SC_NA_1):
        return bool(want) == bool(have)
    return want == have


def _third_party_value(case: InteropCase, observed: Dict):
    """从第三方解析结果中取出业务值。"""
    raw = observed.get("value")
    if raw is None:
        return None
    type_id = case.event.type_id
    if type_id == int(TypeID.M_SP_NA_1):
        return bool(raw)
    if type_id == int(TypeID.C_SC_NA_1):
        return bool(raw)
    if type_id in (int(TypeID.M_DP_NA_1), int(TypeID.C_DC_NA_1)):
        return int(raw)
    if type_id in (
        int(TypeID.M_ME_NA_1),
        int(TypeID.C_SE_NA_1),
        int(TypeID.M_ME_NB_1),
        int(TypeID.C_SE_NB_1),
        int(TypeID.M_ME_NC_1),
        int(TypeID.M_IT_NA_1),
    ):
        return float(raw) if not isinstance(raw, bool) else int(raw)
    if type_id == int(TypeID.C_IC_NA_1):
        return observed.get("qoi")
    return raw


# ---------------------------------------------------------------------------
# 测试 A：第三方客户端解析本模块生成的数据
# ---------------------------------------------------------------------------


def test_a_third_party_client(workdir: Path, port: int = DEFAULT_PORT) -> Dict:
    """测试 A：第三方客户端连接本模块服务端，解析本模块发送的 ASDU。

    流程：

    1. 本模块服务端开始监听；
    2. 第三方客户端在后台连入并完成 STARTDT act/con；
    3. 本模块用**自己的编码器**逐个发送全部用例的 ASDU；
    4. 第三方客户端解析并回报；
    5. 逐字段比对。
    """
    result: Dict = {
        "name": "测试 A：第三方客户端解析本模块生成的数据",
        "ok": False,
        "third_party": THIRD_PARTY_NAME,
        "license": THIRD_PARTY_LICENSE,
        "cases": [],
    }

    cases = build_cases()
    server = ModuleIec104Server(port=port)
    server.start()
    if not server.wait_ready(5.0):
        result["error"] = "本模块服务端未能启动监听"
        server.stop()
        return result

    actual_port = server.actual_port
    result["listen_port"] = actual_port

    job = {
        "role": "client",
        "addr": f"127.0.0.1:{actual_port}",
        "port": actual_port,
        "timeout_seconds": 30,
        "expect": len(cases),
        "asdus": [],
    }

    harness_out: Dict = {}
    harness_err = ""
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        job_path = workdir / "job_client.json"
        result_path = workdir / "harness_client_result.json"
        with job_path.open("w", encoding="utf-8") as fout:
            json.dump(job, fout, ensure_ascii=False, indent=2)

        binary = harness_binary_path()
        if binary is None:
            result["error"] = (
                "未找到第三方 harness 可执行文件。请先构建 tests/interop/go_harness，"
                "或设置 IEC104_INTEROP_HARNESS 环境变量。"
            )
            server.stop()
            return result

        proc = subprocess.Popen(
            [str(binary), str(job_path), str(result_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # 等待第三方客户端完成 STARTDT。
        if not server.wait_data_started(15.0):
            result["error"] = "第三方客户端未完成 STARTDT act/con"
            proc.kill()
            server.stop()
            return result

        result["tcp_handshake_ok"] = server.peer_connected
        result["startdt_con_ok"] = server.startdt_seen

        # 本模块逐个发送 ASDU。
        # 注意 N(R) 的语义：N(R) 是「本端已收到的对端 I 帧数」。
        # 第三方客户端在测试 A 中只接收、不发送 I 帧，因此本端发出的
        # I 帧 N(R) 必须恒为 0——go-iec104 会严格校验 N(R) 是否落在
        # 已确认窗口内，错误的 N(R) 会导致它立即断开连接。
        for case in cases:
            server.send_asdu(case.event, n_r=0)
            time.sleep(0.03)

        # 等待第三方客户端收齐并返回。
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            result["error"] = "第三方客户端未在超时前结束"

        stdout, stderr = proc.communicate()
        harness_err = (stderr or "").strip()
        if result_path.exists():
            with result_path.open("r", encoding="utf-8") as fin:
                harness_out = json.load(fin)
        result["third_party_result"] = harness_out
        result["third_party_stderr"] = harness_err
        result["third_party_stdout"] = (stdout or "").strip()

        # --- 逐字段比对 ---
        received = harness_out.get("received", [])
        result["third_party_received_count"] = len(received)
        comparisons: List[Dict] = []
        ok = True
        for idx, case in enumerate(cases):
            if idx >= len(received):
                comparisons.append(
                    {
                        "case": case.name,
                        "field": "*",
                        "internal": "期望被解析",
                        "third_party": "未收到",
                        "matched": False,
                    }
                )
                ok = False
                continue
            got = received[idx]
            for field_name, want, have in (
                ("TypeID", case.event.type_id, got.get("type_id")),
                ("COT", case.event.cot, got.get("cause")),
                ("CA", case.event.ca, got.get("ca")),
                ("IOA", case.event.ioa, got.get("ioa")),
                ("OA", case.event.originator, got.get("originator")),
            ):
                matched = want == have
                if not matched:
                    ok = False
                comparisons.append(
                    {
                        "case": case.name,
                        "field": field_name,
                        "internal": want,
                        "third_party": have,
                        "matched": matched,
                    }
                )
            want_value = case.event.value
            have_value = _third_party_value(case, got)
            if want_value is not None and have_value is not None:
                matched = _values_match(case, want_value, have_value)
                if not matched:
                    ok = False
                comparisons.append(
                    {
                        "case": case.name,
                        "field": "业务值",
                        "internal": want_value,
                        "third_party": have_value,
                        "matched": matched,
                    }
                )
        result["cases"] = comparisons
        result["ok"] = ok and harness_out.get("ok", False)
        if not result["ok"] and harness_out.get("error"):
            result["error"] = harness_out["error"]

        # --- 保存会话字节并重建 PCAP ---
        pcap_path = workdir / "test_a_session.pcap"
        rebuild_pcap(server.wire_records, pcap_path)
        result["pcap_path"] = str(pcap_path)
        result["pcap_source"] = "由真实 Socket 会话的收发字节重建（非抓包工具抓取）"

    finally:
        server.stop()

    return result


# ---------------------------------------------------------------------------
# 测试 B：本模块解析第三方实现产生的数据
# ---------------------------------------------------------------------------


def test_b_third_party_server(workdir: Path, port: int = DEFAULT_PORT) -> Dict:
    """测试 B：第三方服务端启动，本模块作为客户端连入并解析其数据。"""
    result: Dict = {
        "name": "测试 B：本模块解析第三方实现产生的数据",
        "ok": False,
        "third_party": THIRD_PARTY_NAME,
        "license": THIRD_PARTY_LICENSE,
        "cases": [],
    }

    cases = build_cases()
    binary = harness_binary_path()
    if binary is None:
        result["error"] = (
            "未找到第三方 harness 可执行文件。请先构建 tests/interop/go_harness，"
            "或设置 IEC104_INTEROP_HARNESS 环境变量。"
        )
        return result

    job = {
        "role": "server",
        "addr": f"127.0.0.1:{port}",
        "port": port,
        "timeout_seconds": 30,
        "asdus": [case_to_job_spec(c) for c in cases],
    }

    workdir.mkdir(parents=True, exist_ok=True)
    job_path = workdir / "job_server.json"
    result_path = workdir / "harness_server_result.json"
    with job_path.open("w", encoding="utf-8") as fout:
        json.dump(job, fout, ensure_ascii=False, indent=2)

    proc = subprocess.Popen(
        [str(binary), str(job_path), str(result_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    client = ModuleIec104Client("127.0.0.1", port)
    try:
        deadline = time.time() + 10.0
        connected = False
        while time.time() < deadline:
            try:
                client.connect()
                connected = True
                break
            except (ConnectionRefusedError, OSError):
                time.sleep(0.2)
        if not connected:
            result["error"] = "本模块客户端无法连接第三方服务端"
            return result

        result["tcp_handshake_ok"] = True
        result["startdt_con_ok"] = client.startdt_con_seen

        received = client.read_asdus(expect=len(cases), timeout=10.0)
        result["received_count"] = len(received)
        result["s_frames"] = client.s_frames
        result["u_frames"] = client.u_frames

        client.stop_dt()
        result["stopdt_con_ok"] = client.stopdt_con_seen
        client.close()

        comparisons: List[Dict] = []
        ok = True
        for idx, case in enumerate(cases):
            if idx >= len(received):
                comparisons.append(
                    {
                        "case": case.name,
                        "field": "*",
                        "internal": "期望被解析",
                        "third_party": "未收到",
                        "matched": False,
                    }
                )
                ok = False
                continue
            got = received[idx]
            for field_name, want, have in (
                ("TypeID", case.event.type_id, got.get("type_id")),
                ("COT", case.event.cot, got.get("cot")),
                ("CA", case.event.ca, got.get("ca")),
                ("IOA", case.event.ioa, got.get("ioa")),
                ("OA", case.event.originator, got.get("originator")),
            ):
                matched = want == have
                if not matched:
                    ok = False
                comparisons.append(
                    {
                        "case": case.name,
                        "field": field_name,
                        "internal": want,
                        "third_party": have,
                        "matched": matched,
                    }
                )
            want_value = case.event.value
            have_value = _extract_value(got, case)
            if want_value is not None and have_value is not None:
                matched = _values_match(case, want_value, have_value)
                if not matched:
                    ok = False
                comparisons.append(
                    {
                        "case": case.name,
                        "field": "业务值",
                        "internal": want_value,
                        "third_party": have_value,
                        "matched": matched,
                    }
                )
        result["cases"] = comparisons
        result["ok"] = ok and not client.error
        if client.error:
            result["error"] = client.error

        pcap_path = workdir / "test_b_session.pcap"
        rebuild_pcap(client.wire_records, pcap_path)
        result["pcap_path"] = str(pcap_path)
        result["pcap_source"] = "由真实 Socket 会话的收发字节重建（非抓包工具抓取）"

    finally:
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        stdout, stderr = proc.communicate()
        result["third_party_stderr"] = (stderr or "").strip()

    if result_path.exists():
        with result_path.open("r", encoding="utf-8") as fin:
            result["third_party_result"] = json.load(fin)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _verify_pcap_with_tshark(pcap_path: Path, decode_as_port: Optional[int] = None) -> Dict:
    """用 TShark 独立解析互操作会话重建出的 PCAP。

    Args:
        pcap_path: PCAP 路径。
        decode_as_port: 可选的强制解码端口。若默认解析未识别出任何
            IEC104 报文，则用该端口重试 ``decode-as``。
    """
    binary = find_tshark()
    if binary is None:
        return {"available": False, "reason": "未找到 tshark"}
    from tshark_backend import _library_path_for, detect_anomalies

    lib_path = _library_path_for(binary)
    info = probe(binary, lib_path)
    try:
        packets = parse_pcap(binary, pcap_path, lib_path)
    except RuntimeError as exc:
        return {"available": True, "error": str(exc)}

    used_decode_as = False
    iec = [p for p in packets if p.is_iec104]
    if not iec and decode_as_port is not None:
        # 默认启发式未识别（端口非 2404）——用 decode-as 重试一次。
        try:
            packets = parse_pcap(
                binary, pcap_path, lib_path, decode_as_port=decode_as_port
            )
        except RuntimeError:
            pass
        else:
            used_decode_as = True
            iec = [p for p in packets if p.is_iec104]

    anomalies = detect_anomalies(packets)
    summary = {
        "available": True,
        "tshark_version": info.version,
        "packet_count": len(packets),
        "iec104_packet_count": len(iec),
        "used_decode_as": used_decode_as,
        "anomalies": anomalies,
        "frames": [
            {
                "frame_number": p.frame_number,
                "info": p.info_column,
                "typeid": p.get("iec60870_asdu.typeid"),
                "causetx": p.get("iec60870_asdu.causetx"),
                "ca": p.get("iec60870_asdu.addr"),
                "ioa": p.get("iec60870_asdu.ioa"),
                "tx": p.get("iec60870_104.tx"),
                "rx": p.get("iec60870_104.rx"),
                "apdulen": p.get("iec60870_104.apdulen"),
                "utype": p.get("iec60870_104.utype"),
            }
            for p in iec
        ],
    }
    return summary


def _print_cases(title: str, comparisons: List[Dict]) -> None:
    """打印逐字段比对结果。"""
    print(f"  {title}")
    if not comparisons:
        print("    (无比对项)")
        return
    bad = [c for c in comparisons if not c.get("matched")]
    for c in comparisons:
        mark = "OK  " if c.get("matched") else "DIFF"
        print(
            f"    [{mark}] {c.get('case')} / {c.get('field')}: "
            f"内部={c.get('internal')} 第三方={c.get('third_party')}"
        )
    print(f"    -> 共 {len(comparisons)} 项，一致 {len(comparisons) - len(bad)} 项，"
          f"不一致 {len(bad)} 项")


def main(argv: Optional[List[str]] = None) -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        prog="live_interop",
        description="本模块与第三方 IEC104 实现（go-iec104）的真实 Socket 互操作测试",
    )
    parser.add_argument(
        "--workdir",
        default="output/interop",
        help="工作目录（保存作业、结果与重建的 PCAP）",
    )
    parser.add_argument("--port-a", type=int, default=DEFAULT_PORT, help="测试 A 端口")
    parser.add_argument("--port-b", type=int, default=DEFAULT_PORT + 1, help="测试 B 端口")
    parser.add_argument(
        "--only",
        choices=("a", "b", "both"),
        default="both",
        help="只运行某一个测试",
    )
    parser.add_argument("--out", default=None, help="总体结果 JSON 输出路径")
    args = parser.parse_args(argv)

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    overall: Dict = {
        "third_party": THIRD_PARTY_NAME,
        "license": THIRD_PARTY_LICENSE,
        "scope_note": (
            "本报告覆盖「真实第三方 IEC104 客户端/服务端互操作」。"
            "PCAP 由真实 Socket 会话的收发字节重建，"
            "不是抓包工具的抓包结果（本环境无 root 权限）。"
        ),
        "tests": {},
    }

    print("=" * 78)
    print("IEC104 真实 Socket 互操作测试（第三方实现: "
          f"{THIRD_PARTY_NAME}, {THIRD_PARTY_LICENSE}）")
    print("=" * 78)

    if args.only in ("a", "both"):
        print("\n[测试 A] 第三方客户端解析本模块生成的数据")
        res_a = test_a_third_party_client(workdir / "test_a", args.port_a)
        overall["tests"]["A"] = res_a
        print(f"  TCP 三次握手: {'成功' if res_a.get('tcp_handshake_ok') else '失败'}")
        print(f"  STARTDT act/con: {'成功' if res_a.get('startdt_con_ok') else '失败'}")
        _print_cases("逐字段比对:", res_a.get("cases", []))
        if res_a.get("pcap_path"):
            summary = _verify_pcap_with_tshark(
                Path(res_a["pcap_path"]), decode_as_port=IEC104_STANDARD_PORT
            )
            res_a["tshark_verification"] = summary
            print(
                f"  TShark 独立解析: IEC104 报文 {summary.get('iec104_packet_count', 0)} 条，"
                f"异常 {len(summary.get('anomalies', []))} 条"
            )
        if res_a.get("error"):
            print(f"  错误: {res_a['error']}")
        print(f"  结论: {'通过' if res_a.get('ok') else '未通过'}")

    if args.only in ("b", "both"):
        print("\n[测试 B] 本模块解析第三方实现产生的数据")
        res_b = test_b_third_party_server(workdir / "test_b", args.port_b)
        overall["tests"]["B"] = res_b
        print(f"  TCP 三次握手: {'成功' if res_b.get('tcp_handshake_ok') else '失败'}")
        print(f"  STARTDT act/con: {'成功' if res_b.get('startdt_con_ok') else '失败'}")
        print(f"  STOPDT act/con: {'成功' if res_b.get('stopdt_con_ok') else '失败'}")
        print(f"  收到的 S 帧 N(R): {res_b.get('s_frames')}")
        _print_cases("逐字段比对:", res_b.get("cases", []))
        if res_b.get("pcap_path"):
            summary = _verify_pcap_with_tshark(
                Path(res_b["pcap_path"]), decode_as_port=IEC104_STANDARD_PORT
            )
            res_b["tshark_verification"] = summary
            print(
                f"  TShark 独立解析: IEC104 报文 {summary.get('iec104_packet_count', 0)} 条，"
                f"异常 {len(summary.get('anomalies', []))} 条"
            )
        if res_b.get("error"):
            print(f"  错误: {res_b['error']}")
        print(f"  结论: {'通过' if res_b.get('ok') else '未通过'}")

    all_ok = all(t.get("ok", False) for t in overall["tests"].values())
    overall["ok"] = all_ok and len(overall["tests"]) > 0
    print("\n" + "=" * 78)
    print(f"互操作总��论: {'通过' if overall['ok'] else '未通过'}")
    print("=" * 78)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fout:
            json.dump(overall, fout, ensure_ascii=False, indent=2)
            fout.write("\n")
        print(f"详细结果已写入: {out}")

    return 0 if overall["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
