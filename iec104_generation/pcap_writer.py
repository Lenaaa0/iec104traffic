"""PCAP 写出与读取工具。

使用 scapy 直接写 PCAP 文件，**不依赖** ``text2pcap`` / ``mergecap``
这两个外部程序（TrafficLLM 原实现依赖它们，本机并未安装）。

.. note::
   写出的 PCAP 是**离线构造的合成通信记录**。它用于协议语义评估与
   检测器测试，不代表真实操作系统 TCP Socket 会话。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from scapy.all import PcapReader, PcapWriter

from .constants import IEC104_PORT


def write_pcap(packets: Sequence[object], path: Path, linktype: int = 1) -> Path:
    """把包列表写入 PCAP 文件。

    Args:
        packets: scapy 包对象序列。
        path: 输出路径（父目录自动创建）。
        linktype: 链路层类型，1 = Ethernet。

    Returns:
        写出的文件路径。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # PcapWriter 会按顺序写出，并保留每个包的时间戳。
    with PcapWriter(str(path), linktype=linktype, sync=True) as writer:
        for pkt in packets:
            writer.write(pkt)
    return path


def read_pcap(path: Path) -> List[object]:
    """读取 PCAP 文件，返回包列表。"""
    return list(PcapReader(str(path)))


def read_pcap_meta(path: Path) -> List[Dict]:
    """读取 PCAP 并提取每个包的关键元数据。

    用于「每个数据包的解析结果」输出。
    """
    meta: List[Dict] = []
    for idx, pkt in enumerate(read_pcap(path)):
        entry: Dict = {
            "index": idx,
            "time": float(pkt.time),
        }
        if pkt.haslayer("IP"):
            entry["src_ip"] = pkt["IP"].src
            entry["dst_ip"] = pkt["IP"].dst
            entry["ip_len"] = int(pkt["IP"].len) if pkt["IP"].len is not None else None
            entry["ip_checksum"] = (
                int(pkt["IP"].chksum) if pkt["IP"].chksum is not None else None
            )
        if pkt.haslayer("TCP"):
            entry["src_port"] = int(pkt["TCP"].sport)
            entry["dst_port"] = int(pkt["TCP"].dport)
            entry["seq"] = int(pkt["TCP"].seq)
            entry["ack"] = int(pkt["TCP"].ack)
            entry["flags"] = str(pkt["TCP"].flags)
            entry["tcp_len"] = len(bytes(pkt["TCP"].payload))
            entry["tcp_checksum"] = (
                int(pkt["TCP"].chksum) if pkt["TCP"].chksum is not None else None
            )
        meta.append(entry)
    return meta


def split_flows(packets: Sequence[object]) -> Dict[Tuple, List[object]]:
    """把包按**双向五元组**划分成流。

    与 TrafficLLM 原生 ``flow_data_preprocess.py`` 的区别：原生实现的
    ``flow bytes`` 分支**完全不做流划分**，把整个 pcap 拼成一条记录；
    ``payload bytes`` 分支则只取 ``extension.values()[0]``，
    **丢弃反向方向**。本函数保留双向并正确分桶。

    Returns:
        ``{五元组键: 包列表}``，键为
        ``(端点A, 端点B)``，其中端点为 ``(ip, port)``，已归一化排序。
    """
    flows: Dict[Tuple, List[object]] = {}
    for pkt in packets:
        if not pkt.haslayer("IP") or not pkt.haslayer("TCP"):
            continue
        ip = pkt["IP"]
        tcp = pkt["TCP"]
        a = (ip.src, int(tcp.sport))
        b = (ip.dst, int(tcp.dport))
        key = tuple(sorted([a, b]))
        flows.setdefault(key, []).append(pkt)
    return flows


def is_iec104_flow(packets: Sequence[object]) -> bool:
    """判断一个流是否承载 IEC104（TCP 端口 2404 或含 0x68 起始标识）。"""
    for pkt in packets:
        if pkt.haslayer("TCP"):
            if (
                int(pkt["TCP"].sport) == IEC104_PORT
                or int(pkt["TCP"].dport) == IEC104_PORT
            ):
                return True
            payload = bytes(pkt["TCP"].payload)
            if b"\x68" in payload:
                return True
    return False