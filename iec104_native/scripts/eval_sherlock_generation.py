#!/usr/bin/env python
# coding=utf-8
"""端到端评估：Sherlock 真实数据训练出的双 PEFT（header 学五元组+APCI，payload 学 ASDU）。

评估链路（与原版 TrafficLLM MTG 一致）
--------------------------------------
1. header PEFT : instruction -> ``{'src','dst','proto','sport','dport','apci'}``
2. payload PEFT: instruction -> ASDU hex
3. 拼接        : ``APCI(LL=0) + ASDU`` -> 规则重算 ``LL = 4 + len(ASDU)``
4. 组包        : 走原版 ``tutorials/generation.py::build_header()``（scapy 造 IP/TCP）

指标
----
* ``header_parse_rate``   : header 输出能被解析成完整五元组+APCI 的比例
* ``apci_valid_rate``     : APCI 帧类型/序号结构合法（可被 parse_apdu 接受）的比例
* ``apdu_valid_rate``     : 拼接后的完整 APDU 可被 parse_apdu 接受的比例
* ``pcap_parse_rate``     : 组出的 PCAP 里 TCP payload 能被识别为 IEC104 的比例

用法::

    python3 iec104_native/scripts/eval_sherlock_generation.py \
        --header_peft iec104_native/peft/sherlock_header \
        --payload_peft iec104_native/peft/sherlock_payload \
        --n 200 --out_dir iec104_native/output/sherlock_gen
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

INSTRUCTION = "Please generate a packet of IEC104 traffic."


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sherlock 双 PEFT 端到端评估")
    p.add_argument("--header_peft", default=str(ROOT / "iec104_native/peft/sherlock_header"))
    p.add_argument("--payload_peft", default=str(ROOT / "iec104_native/peft/sherlock_payload"))
    p.add_argument("--model_path", default=str(ROOT / "models/chatglm2/chatglm2-6b"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261114)
    p.add_argument("--out_dir", default=str(ROOT / "iec104_native/output/sherlock_gen"))
    p.add_argument("--max_new_tokens_header", type=int, default=128)
    p.add_argument("--max_new_tokens_payload", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument(
        "--do_sample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否采样生成；默认对齐 ChatGLM2 原版 chat()，关闭则使用贪心解码",
    )
    return p.parse_args()


# --------------------------------------------------------------------------
# 解析模型输出
# --------------------------------------------------------------------------
HEX_RE = re.compile(r"[0-9a-fA-F]{2,}")


def parse_header_dict(text: str) -> Optional[Dict[str, Any]]:
    """从模型输出里提取 header dict。"""
    t = text.strip().replace("'", '"')
    m = re.search(r"\{.*?\}", t, re.S)
    if not m:
        return None
    raw = m.group(0)
    for candidate in (raw, raw.replace('"', "'")):
        try:
            obj = ast.literal_eval(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def extract_hex(text: str) -> str:
    """提取最长的连续十六进制串（payload）。"""
    cands = HEX_RE.findall(text)
    if not cands:
        return ""
    return max(cands, key=len)


def normalize_apci(apci_hex: str) -> Optional[bytes]:
    """把模型吐出的 APCI 归一化成 6 字节。

    模型可能输出：
      * 完整 6 字节 ``68 LL C1C2C3C4``
      * 缺 LL 的 5 字节 ``68 C1C2C3C4``（LL 由规则回填）
      * 偶数长但不足 6 字节的碎片

    这里统一补成 6 字节，并把 LL 置 0（推理时按规则重算）。
    """
    if not apci_hex:
        return None
    try:
        b = bytes.fromhex(apci_hex)
    except ValueError:
        return None
    if not b or b[0] != 0x68:
        return None
    if len(b) >= 6:
        b = b[:6]
    elif len(b) == 5:
        b = bytes([b[0], 0]) + b[1:]
    else:
        return None
    return bytes([b[0], 0]) + b[2:6]


def main() -> int:
    args = get_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from iec104_generation.trafficllm_backend import (
        ChatGLM2Backend,
        patch_chatglm_generation,
        patch_chatglm_tokenizer,
    )
    from iec104_generation.apdu_encoder import parse_apdu

    backend = ChatGLM2Backend(
        model_path=args.model_path,
        peft_path=args.header_peft,
        device="cuda",
        dtype="float16",
        pre_seq_len=128,
        max_new_tokens=args.max_new_tokens_header,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    results: List[Dict[str, Any]] = []
    n = args.n
    stats = {
        "header_ok": 0,
        "apci_ok": 0,
        "strict_frame_type_ok": 0,
        "reserved_frame_type_count": 0,
        "strict_apdu_ok": 0,
        "apdu_ok": 0,
        "payload_ok": 0,
        "payload_queried": 0,
    }
    frame_type_counts: Counter = Counter()

    for i in range(n):
        rec = backend.generate_with_record(INSTRUCTION)
        raw_header = rec.raw_output
        hdr = parse_header_dict(raw_header)
        entry: Dict[str, Any] = {"raw_header": raw_header}

        if not hdr:
            entry["error"] = "header_parse_failed"
            results.append(entry)
            continue
        stats["header_ok"] += 1

        apci = normalize_apci(str(hdr.get("apci", "")))
        if apci is None:
            entry["error"] = "apci_invalid"
            results.append(entry)
            continue
        stats["apci_ok"] += 1

        # 需要 ASDU 的帧（I 帧）才去问 payload PEFT
        ctrl = int.from_bytes(apci[2:6], "little")
        frame_type = ctrl & 0x03
        frame_type_counts[frame_type] += 1
        if frame_type in (0, 1, 3):
            stats["strict_frame_type_ok"] += 1
        else:
            stats["reserved_frame_type_count"] += 1
            entry["error"] = "reserved_frame_type"
            results.append(entry)
            continue

        payload_hex = ""
        if frame_type == 0:  # I 帧
            stats["payload_queried"] += 1
            backend.unload()
            backend = ChatGLM2Backend(
                model_path=args.model_path,
                peft_path=args.payload_peft,
                device="cuda",
                dtype="float16",
                pre_seq_len=128,
                max_new_tokens=args.max_new_tokens_payload,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            prec = backend.generate_with_record(INSTRUCTION)
            raw_payload = prec.raw_output
            payload_hex = extract_hex(raw_payload)
            entry["raw_payload"] = raw_payload
            if payload_hex:
                stats["payload_ok"] += 1
            # 回到 header PEFT 继续下一轮
            backend.unload()
            backend = ChatGLM2Backend(
                model_path=args.model_path,
                peft_path=args.header_peft,
                device="cuda",
                dtype="float16",
                pre_seq_len=128,
                max_new_tokens=args.max_new_tokens_header,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )

        asdu = bytes.fromhex(payload_hex) if payload_hex else b""
        # 规则回填 LL
        apdu = bytes([0x68, 4 + len(asdu)]) + apci[2:6] + asdu
        entry["apdu_hex"] = apdu.hex()
        entry["header"] = {k: hdr.get(k) for k in ("src", "dst", "proto", "sport", "dport", "apci")}
        entry["frame_type"] = frame_type
        entry["asdu_len"] = len(asdu)

        try:
            r = parse_apdu(apdu)
            entry["apdu_parse_ok"] = not r.warnings
            stats["apdu_ok"] += 1
            strict_valid = (
                not r.warnings
                and r.apdu_type.name in ("I", "S", "U")
                and r.total_length == len(apdu)
                and apdu[1] == 4 + len(asdu)
                and ((r.apdu_type.name == "I" and bool(asdu)) or
                     (r.apdu_type.name in ("S", "U") and not asdu))
            )
            entry["strict_apdu_valid"] = strict_valid
            if strict_valid:
                stats["strict_apdu_ok"] += 1
        except Exception as e:
            entry["apdu_parse_ok"] = False
            entry["strict_apdu_valid"] = False
            entry["apdu_error"] = repr(e)
        results.append(entry)

    backend.unload()

    # ---- 组 PCAP（原版 build_header 口径） ----
    from scapy.all import Ether, IP, TCP, Raw, wrpcap
    pkts = []
    for e in results:
        h = e.get("header")
        if not h or not e.get("apdu_hex"):
            continue
        try:
            apdu = bytes.fromhex(e["apdu_hex"])
            pkt = Ether() / IP(src=h["src"], dst=h["dst"]) / TCP(
                sport=int(h["sport"]), dport=int(h["dport"])
            ) / Raw(load=apdu)
            pkts.append(pkt)
        except Exception:
            continue
    pcap_path = out_dir / "sherlock_generated.pcap"
    if pkts:
        wrpcap(str(pcap_path), pkts)

    # 回读 PCAP 统计可解析率
    pcap_ok = 0
    pcap_total = 0
    if pkts:
        from scapy.all import PcapReader
        with PcapReader(str(pcap_path)) as rd:
            for pkt in rd:
                raw = bytes(pkt["TCP"].payload)
                if not raw:
                    continue
                pcap_total += 1
                try:
                    rr = parse_apdu(raw)
                    if not rr.warnings:
                        pcap_ok += 1
                except Exception:
                    pass

    summary = {
        "n": n,
        "header_parse_rate": round(stats["header_ok"] / max(n, 1), 4),
        "apci_parseable_rate": round(stats["apci_ok"] / max(n, 1), 4),
        "strict_frame_type_rate": round(stats["strict_frame_type_ok"] / max(n, 1), 4),
        "payload_gen_rate": round(stats["payload_ok"] / max(stats["payload_queried"], 1), 4),
        "payload_gen_rate_over_all": round(stats["payload_ok"] / max(n, 1), 4),
        "iframe_ratio": round(stats["payload_queried"] / max(n, 1), 4),
        "frame_type_counts": {str(k): v for k, v in frame_type_counts.items()},
        "reserved_frame_type_count": stats["reserved_frame_type_count"],
        "apdu_parseable_rate": round(stats["apdu_ok"] / max(n, 1), 4),
        "strict_apdu_valid_rate": round(stats["strict_apdu_ok"] / max(n, 1), 4),
        "pcap_packets": len(pkts),
        "pcap_parseable_rate": round(pcap_ok / max(pcap_total, 1), 4) if pcap_total else None,
        "stats": stats,
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "eval_samples.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"PCAP: {pcap_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
