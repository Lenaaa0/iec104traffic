#!/usr/bin/env python
# coding=utf-8
"""两项验证：

【V1】原项目生成物的**精确粒度** —— README 官方样例 payload 与
      ``tutorials/generation.py::build_header()`` 生成的 IP/TCP 头逐字节比对。

【V2】判定器**有效性对照** —— 把本项目确定性编码器产出的合法 IEC104 I 帧
      喂进同一个 ``classify_hex_payload``，确认它能判成 B（而非一律判 A）。
      否则「全判 A」无法区分「模型不行」与「判定器坏了」。

本模块**只做验证，不做任何修复**。
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import encode_asdu_i_frame  # noqa: E402
from iec104_generation.asdu_encoder import encode_asdu  # noqa: E402
from iec104_generation.constants import TypeID  # noqa: E402
from iec104_generation.schema import AsduEvent  # noqa: E402
from run_native_iec104_adaptation_diagnosis import classify_hex_payload  # noqa: E402

OUTDIR = ROOT / "output" / "trafficllm_native_gen"

# README 官方样例
OFFICIAL_HEADER = (
    "{'src': '147.32.84.165', 'dst': '212.117.171.138', 'proto': 6, "
    "'sport': 2167, 'dport': 65500}"
)
OFFICIAL_PAYLOAD = (
    "2080008070002000706001000607080077a00050701e640260357000806468018dd0201f157c17ce4"
    "002000060001057064c00000107100650c556ee225c1004004506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee280e5"
    "d50eed4dee0d772e0f61f1e0ae2e"
)

# README 中 build_header() 的输出（scapy 生成的 IP+TCP 头，Ethernet 已剥掉）
README_BUILD_HEADER_HEX = (
    "4506010035065c8600e3d6e45677f2fd"
    "65f044ccd5c41a507e0e00640e0ac4ff20141450000e017bd4decefe7ae4da6fe07a20dba7cee28"
    "0e5d50eed4dee0d772e0f61f1e0ae2e"
)


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def v1_granularity() -> Dict[str, Any]:
    """V1：官方样例 payload 的精确粒度。"""
    payload = extract_bytes(OFFICIAL_PAYLOAD)
    hdr = extract_bytes(README_BUILD_HEADER_HEX)

    print("=" * 84)
    print("【V1】原项目生成物的精确粒度")
    print("=" * 84)
    print(f"官方 header (dict 文本) : {OFFICIAL_HEADER}")
    print(f"官方 payload 字节数       : {len(payload)}")
    print(f"build_header() 产出字节数 : {len(hdr)}")
    print(f"payload 前 16 字节        : {payload[:16].hex()}")
    print(f"build_header() 前 16 字节 : {hdr[:16].hex()}")

    # payload 尾部是否等于 build_header 输出
    tail = payload[-len(hdr):]
    tail_match = tail == hdr
    print(f"\npayload 尾部 {len(hdr)} 字节 == build_header() 输出 ? {tail_match}")

    # payload 中是否包含 build_header 输出（任意位置）
    idx = payload.find(hdr)
    print(f"payload 中 build_header() 输出的首次出现位置 : {idx}")

    # 前缀（应用层数据）长度
    prefix_len = len(payload) - len(hdr) if tail_match else None

    print(f"\n⇒ 粒度结论：payload = {prefix_len} 字节「应用层数据」 + "
          f"{len(hdr)} 字节「完整 IP+TCP 头」" if tail_match else
          "\n⇒ payload 尾部与 build_header() 输出不一致，需进一步分析")

    if prefix_len:
        prefix = payload[:prefix_len]
        print(f"   前缀（应用层数据）前 64 字节: {prefix[:64].hex()}")
        # 前缀是否是 DNS 报文？
        if len(prefix) >= 12:
            tid = struct.unpack(">H", prefix[0:2])[0]
            flags = struct.unpack(">H", prefix[2:4])[0]
            qd = struct.unpack(">H", prefix[4:6])[0]
            an = struct.unpack(">H", prefix[6:8])[0]
            print(f"   按 DNS 头解读: id=0x{tid:04x} flags=0x{flags:04x} "
                  f"qdcount={qd} ancount={an}")
            print(f"   ⇒ qdcount={qd} {'是合理的 DNS 查询' if 0 < qd <= 10 else '不是合理 DNS 查询'}")

    return {
        "payload_bytes": len(payload),
        "build_header_bytes": len(hdr),
        "tail_equals_build_header": tail_match,
        "build_header_found_at": idx,
        "application_data_bytes": prefix_len,
        "application_data_head_hex": payload[:64].hex() if prefix_len else None,
    }


def v2_validator_control() -> Dict[str, Any]:
    """V2：判定器有效性对照。"""
    print()
    print("=" * 84)
    print("【V2】判定器有效性对照（本项目确定性编码器产出的合法 IEC104 帧）")
    print("=" * 84)

    rows = []
    cases = [
        ("M_ME_NC_1 短浮点遥测", TypeID.M_ME_NC_1, 23.5, 0, 1000),
        ("M_ME_NA_1 归一化遥测", TypeID.M_ME_NA_1, 0.5, 0, 2000),
        ("M_SP_NA_1 单点遥测", TypeID.M_SP_NA_1, 1, 0, 3000),
        ("C_SC_NA_1 单命令", TypeID.C_SC_NA_1, 1, 0, 4000),
        ("C_IC_NA_1 总召唤", TypeID.C_IC_NA_1, 20, 20, 5000),
    ]

    for name, tid, value, quality, ioa in cases:
        ev = AsduEvent(type_id=int(tid), cot=3, ca=1, ioa=ioa,
                       value=value, quality=quality)
        frame = encode_asdu_i_frame(0, 0, ev)
        v = classify_hex_payload(frame.hex())
        rows.append({"name": name, "hex": frame.hex(), "verdict": v.to_dict()})
        print(f"{name:24s} | {v.category} {v.layer} | {v.reason[:80]}")
        if v.asdu_details:
            print(f"    解析: {json.dumps(v.asdu_details[0], ensure_ascii=False)}")

    cats = [r["verdict"]["category"] for r in rows]
    print(f"\n判定器对照结果分布: {dict((c, cats.count(c)) for c in set(cats))}")
    print("⇒ 若上表全为 B，说明判定器能识别合法 IEC104 帧；")
    print("   前面的「模型产物全判 A」是模型产物的问题，不是判定器的问题。")

    return {"rows": rows, "distribution": dict((c, cats.count(c)) for c in set(cats))}


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    v1 = v1_granularity()
    v2 = v2_validator_control()

    (OUTDIR / "granularity_and_validator_control.json").write_text(
        json.dumps({"v1_granularity": v1, "v2_validator_control": v2},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {OUTDIR / 'granularity_and_validator_control.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
