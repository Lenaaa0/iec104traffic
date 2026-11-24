"""第三方独立解析器（TShark / Wireshark）的定位与调用封装。

本模块**不实现**任何 IEC104 协议逻辑。它只做三件事：

1. 在本机找到 TShark 可执行文件（支持 ``TSHARK_BIN`` 环境变量覆盖）；
2. 用 ``tshark -G fields`` **实测**本版本 dissector 提供的字段名，
   而不是硬编码猜测；
3. 调用 TShark 解析 PCAP，并把结果转成结构化字典。

.. important::
   **边界声明**

   * TShark 是**独立的第三方协议解析器**，不是 IEC104 通信客户端。
     它离线解析 PCAP，**不建立任何 TCP 连接**，因此本模块产出的结果
     只能被称为「第三方离线 PCAP 解析」，**不能**被称为「客户端互操作」。
   * 字段名通过 ``-G fields`` 动态发现。若某个字段在本版本中不存在，
     本模块会**如实报告缺失**，绝不用内部校验器的值冒充 TShark 的值。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: 默认在 PATH 与若干常见本地安装前缀中查找 tshark。
DEFAULT_TSHARK_SEARCH_PATHS: Sequence[str] = (
    "tshark",
    "/usr/bin/tshark",
    "/usr/local/bin/tshark",
    "/snap/bin/tshark",
)


@dataclass
class TsharkInfo:
    """TShark 可执行文件的定位信息与版本元数据。"""

    path: str
    version: str = ""
    #: 协议表里是否存在 IEC 60870-5-104 解析器。
    has_iec104_dissector: bool = False
    #: 协议名（来自 ``-G protocols``）。
    protocol_name: str = ""
    #: 库搜索路径（``LD_LIBRARY_PATH`` 片段）。
    lib_path: Optional[str] = None

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "path": self.path,
            "version": self.version,
            "has_iec104_dissector": self.has_iec104_dissector,
            "protocol_name": self.protocol_name,
            "lib_path": self.lib_path,
        }


def find_tshark(explicit: Optional[str] = None) -> Optional[str]:
    """定位 tshark 可执行文件。

    查找顺序：

    1. 显式参数；
    2. ``TSHARK_BIN`` 环境变量；
    3. :data:`DEFAULT_TSHARK_SEARCH_PATHS` 中的常见位置。

    Returns:
        tshark 的绝对路径；找不到时返回 ``None``。
    """
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    env_bin = os.environ.get("TSHARK_BIN")
    if env_bin:
        candidates.append(env_bin)
    candidates.extend(DEFAULT_TSHARK_SEARCH_PATHS)

    for cand in candidates:
        if not cand:
            continue
        resolved = shutil.which(cand)
        if resolved:
            return resolved
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return str(Path(cand).resolve())
    return None


def _library_path_for(binary: str) -> Optional[str]:
    """推断与某个 tshark 同目录安装的共享库路径。

    本项目在部分环境中把 Wireshark 拆包安装在**用户目录**（无 root 权限），
    此时需要把同前缀的 ``lib`` 目录加入 ``LD_LIBRARY_PATH`` 才能运行。
    """
    prefix = Path(binary).resolve().parent.parent
    for rel in ("lib/x86_64-linux-gnu", "lib64", "lib"):
        cand = prefix / rel
        if cand.is_dir():
            return str(cand)
    return None


def run_tshark(
    binary: str,
    args: Sequence[str],
    lib_path: Optional[str] = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    """调用 TShark 并返回完成对象。

    Args:
        binary: tshark 路径。
        args: 参数列表（不含程序名）。
        lib_path: 需要注入 ``LD_LIBRARY_PATH`` 的目录。
        timeout: 超时秒数。
    """
    env = dict(os.environ)
    if lib_path:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = (
            f"{lib_path}:{existing}" if existing else lib_path
        )
    return subprocess.run(
        [binary, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def probe(binary: str, lib_path: Optional[str] = None) -> TsharkInfo:
    """探测 tshark 的版本与 IEC104 解析器可用性。"""
    info = TsharkInfo(path=binary, lib_path=lib_path)

    ver = run_tshark(binary, ["--version"], lib_path)
    if ver.returncode == 0 and ver.stdout:
        first = ver.stdout.strip().splitlines()[0]
        info.version = first.strip()

    protos = run_tshark(binary, ["-G", "protocols"], lib_path)
    if protos.returncode == 0:
        for line in protos.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[2] == "iec60870_104":
                info.has_iec104_dissector = True
                info.protocol_name = parts[1]
                break
    return info


def available_fields(binary: str, lib_path: Optional[str] = None) -> Dict[str, Dict]:
    """用 ``tshark -G fields`` 枚举本版本 dissector 的**真实**字段名。

    Returns:
        ``{字段缩写: {"name": 显示名, "type": 类型, "protocol": 协议}}``。
    """
    result = run_tshark(binary, ["-G", "fields"], lib_path)
    fields: Dict[str, Dict] = {}
    if result.returncode != 0:
        return fields
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        # tshark -G fields 的列：F / 显示名 / 缩写 / 类型 / 父协议 / ...
        if len(parts) < 6 or parts[0] != "F":
            continue
        abbrev = parts[2]
        if not (abbrev.startswith("iec60870_104.") or abbrev.startswith("iec60870_asdu.")):
            continue
        fields[abbrev] = {
            "name": parts[1],
            "type": parts[3],
            "protocol": parts[4],
        }
    return fields


#: 本项目在交叉验证中**期望存在**的字段。缺失时脚本会明确报告，
#: 而不会用任何替代值填充。
REQUIRED_104_FIELDS = (
    "iec60870_104.apdulen",
    "iec60870_104.type",
    "iec60870_104.tx",
    "iec60870_104.rx",
    "iec60870_104.utype",
)

REQUIRED_ASDU_FIELDS = (
    "iec60870_asdu.typeid",
    "iec60870_asdu.sq",
    "iec60870_asdu.numix",
    "iec60870_asdu.causetx",
    "iec60870_asdu.oa",
    "iec60870_asdu.addr",
    "iec60870_asdu.ioa",
)


@dataclass
class TsharkPacket:
    """TShark 对单个报文的解析结果。"""

    frame_number: int
    protocol_column: str = ""
    info_column: str = ""
    #: 原始字段值字典（字段缩写 -> 值字符串）。
    values: Dict[str, str] = field(default_factory=dict)
    #: TShark 报告的 expert 信息（异常报文会出现在这里）。
    expert_messages: List[str] = field(default_factory=list)
    #: 该报文是否被 TShark 识别为 IEC104（APCI 或 ASDU 层）。
    is_iec104: bool = False

    def get(self, abbrev: str) -> Optional[str]:
        """按字段缩写取值；不存在或为空返回 ``None``。"""
        val = self.values.get(abbrev)
        if val is None:
            return None
        val = val.strip()
        return val or None

    def to_dict(self) -> Dict:
        """转为字典。"""
        return {
            "frame_number": self.frame_number,
            "protocol_column": self.protocol_column,
            "info_column": self.info_column,
            "is_iec104": self.is_iec104,
            "values": dict(self.values),
            "expert_messages": list(self.expert_messages),
        }


#: 交叉验证时一次性提取的字段集合。
CROSS_VALIDATION_FIELDS = (
    "frame.number",
    "frame.time_epoch",
    "tcp.stream",
    "ip.src",
    "tcp.srcport",
    "ip.dst",
    "tcp.dstport",
    "tcp.seq",
    "tcp.ack",
    "tcp.len",
    "tcp.flags.str",
    "_ws.col.Protocol",
    "_ws.col.Info",
    "_ws.expert.message",
    # APCI 层
    "iec60870_104.apdulen",
    "iec60870_104.type",
    "iec60870_104.tx",
    "iec60870_104.rx",
    "iec60870_104.utype",
    "iec60870_104.data",
    # ASDU 层
    "iec60870_asdu.typeid",
    "iec60870_asdu.sq",
    "iec60870_asdu.numix",
    "iec60870_asdu.causetx",
    "iec60870_asdu.nega",
    "iec60870_asdu.test",
    "iec60870_asdu.oa",
    "iec60870_asdu.addr",
    "iec60870_asdu.ioa",
    "iec60870_asdu.qds",
    "iec60870_asdu.siq",
    "iec60870_asdu.diq",
    "iec60870_asdu.scalval",
    "iec60870_asdu.normval",
    "iec60870_asdu.float",
    "iec60870_asdu.qoi",
    "iec60870_asdu.sco",
    "iec60870_asdu.dco",
    "iec60870_asdu.qos",
    "iec60870_asdu.bcr.count",
    "iec60870_asdu.bcr.sq",
    "iec60870_asdu.bcr.cy",
    "iec60870_asdu.bcr.ca",
    "iec60870_asdu.bcr.iv",
)


def parse_pcap(
    binary: str,
    pcap_path: Path,
    lib_path: Optional[str] = None,
    display_filter: Optional[str] = None,
    decode_as_port: Optional[int] = None,
) -> List[TsharkPacket]:
    """用 TShark 解析 PCAP，返回逐报文的结构化结果。

    Args:
        binary: tshark 路径。
        pcap_path: PCAP 文件路径。
        lib_path: ``LD_LIBRARY_PATH`` 片段。
        display_filter: 可选的显示过滤器。
        decode_as_port: 可选的 TCP 端口号。给定且 Wireshark 默认未把
            该端口识别为 IEC104 时，使用 ``-d tcp.port==<port>,iec60870_104``
            强制解码。

    Returns:
        :class:`TsharkPacket` 列表，按报文顺序排列。

    Raises:
        RuntimeError: TShark 执行失败。
    """
    args = [
        "-r",
        str(pcap_path),
        "-T",
        "fields",
        "-E",
        "separator=/t",
        "-E",
        "occurrence=f",
        "-E",
        "aggregator=;",
    ]
    if decode_as_port is not None:
        args.extend(["-d", f"tcp.port=={decode_as_port},iec60870_104"])
    for f in CROSS_VALIDATION_FIELDS:
        args.extend(["-e", f])
    if display_filter:
        args.extend(["-Y", display_filter])

    result = run_tshark(binary, args, lib_path)
    if result.returncode != 0:
        raise RuntimeError(
            f"tshark 解析 {pcap_path} 失败 (exit={result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )

    packets: List[TsharkPacket] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        # tshark 在字段缺失时输出空串，位置保持不变
        values: Dict[str, str] = {}
        for idx, fname in enumerate(CROSS_VALIDATION_FIELDS):
            values[fname] = parts[idx] if idx < len(parts) else ""

        frame_no_raw = values.get("frame.number", "")
        try:
            frame_number = int(frame_no_raw)
        except (TypeError, ValueError):
            frame_number = -1

        expert_raw = values.get("_ws.expert.message", "")
        expert = [m for m in expert_raw.split(";") if m.strip()]

        proto = values.get("_ws.col.Protocol", "")
        is_iec = proto.startswith("IEC 60870-5")

        packets.append(
            TsharkPacket(
                frame_number=frame_number,
                protocol_column=proto,
                info_column=values.get("_ws.col.Info", ""),
                values=values,
                expert_messages=expert,
                is_iec104=is_iec,
            )
        )
    return packets


def detect_anomalies(packets: Sequence[TsharkPacket]) -> List[Dict]:
    """从 TShark 结果中筛出异常报文。

    异常定义：

    * TShark 的 expert 信息里出现 ``Malformed`` / ``Truncated`` /
      ``Dissector bug`` / ``Invalid`` 等关键词；
    * 协议列里出现 ``Malformed``；
    * 信息列里出现 ``Malformed`` / ``Truncated``。
    """
    keywords = ("malformed", "truncated", "dissector bug", "invalid", "error")
    anomalies: List[Dict] = []
    for pkt in packets:
        hits: List[str] = []
        for msg in pkt.expert_messages:
            low = msg.lower()
            if any(k in low for k in keywords):
                hits.append(f"expert: {msg}")
        if "malformed" in pkt.protocol_column.lower():
            hits.append(f"protocol 列: {pkt.protocol_column}")
        if "malformed" in pkt.info_column.lower():
            hits.append(f"info 列: {pkt.info_column}")
        if hits:
            anomalies.append(
                {
                    "frame_number": pkt.frame_number,
                    "info_column": pkt.info_column,
                    "protocol_column": pkt.protocol_column,
                    "hits": hits,
                    "expert_messages": list(pkt.expert_messages),
                }
            )
    return anomalies


def protocol_summary(binary: str, lib_path: Optional[str] = None) -> Dict:
    """给出本版本 TShark 对 IEC104 的协议层概览（用于报告）。"""
    result = run_tshark(binary, ["-G", "values", "iec60870_104"], lib_path)
    values: Dict[str, List[str]] = {}
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                values.setdefault(parts[2], []).append(parts[1])
    return values


def main() -> int:
    """命令行入口：打印本机 TShark 的定位与字段信息。"""
    binary = find_tshark()
    if not binary:
        print("未找到 tshark。请安装 Wireshark/TShark，或设置 TSHARK_BIN 环境变量。")
        return 2

    lib_path = _library_path_for(binary)
    info = probe(binary, lib_path)
    print(json.dumps(info.to_dict(), ensure_ascii=False, indent=2))

    fields = available_fields(binary, lib_path)
    print(f"\n检测到的 IEC104 字段数: {len(fields)}")
    missing = [
        f
        for f in list(REQUIRED_104_FIELDS) + list(REQUIRED_ASDU_FIELDS)
        if f not in fields
    ]
    if missing:
        print("缺失的期望字段:")
        for f in missing:
            print(f"  - {f}")
    else:
        print("全部期望字段均存在。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
