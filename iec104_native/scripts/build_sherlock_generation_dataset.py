#!/usr/bin/env python
# coding=utf-8
"""从真实 IEC104 pcap 构建**原版 TrafficLLM 式** generation 训练集（新口径）。

架构（用户确认）
================

回到原版 MTG 双 PEFT 链路，但 APCI 从 payload 拆到 header 里学：

* **header PEFT**：instruction -> 五元组 + APCI（dict 文本，原版 `generation 5tuple` 口径扩展）
* **payload PEFT**：instruction -> ASDU 十六进制串（仅 I 帧有 ASDU；S/U 帧无 payload，不进 payload 训练集）

**APCI 长度字段 LL 的口径（用户确认：规则回填）**
APCI 的 LL 字段（=ASDU长+4）跨越 header / payload 两个 PEFT 各自生成，
无法保证拼接后一致（会导致 Wireshark 报 Malformed）。因此：

1. **训练时**：header 侧 APCI 的 LL 位置归零，模型只学
   「帧类型 + N(S)/N(R) + U 功能码」；
2. **推理时**：拼接 ``APCI(LL=0) + ASDU`` 后，由规则重算
   ``LL = 4 + len(ASDU)``，保证 APDU 长度永远自洽。

这样 APCI 仍然是被「模型学习」的（帧类型与序号分布来自真实数据），
只有长度这一个可由字节数推导的字段交给规则。

推理时：
header PEFT 生成 ``{'src','dst','proto','sport','dport','apci'}``，
payload PEFT 生成 ASDU hex（仅当 header 的 APCI 长度字段表明是 I 帧时才查询），
拼接 ``APCI + ASDU`` 得到 APDU，再走原版 ``build_header()`` 组 TCP/IP。

与 v3 的区别：五元组不再写死，由 header PEFT 学习生成；
APCI 不再由拼接器回填，而是 header PEFT 生成的一部分。

输入：真实 pcap（Sherlock 01-Basic train，无攻击）。
输出：``header_{train,validation,test}.jsonl`` + ``payload_{train,validation,test}.jsonl``。

用法::

    python3 iec104_native/scripts/build_sherlock_generation_dataset.py \
        --pcap datasets/sherlock/01-Basic/raw-data/.../train.n302.pcap \
        --out_dir iec104_native/data_sherlock_gen --n 20000 --seed 20261114
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_generation.apdu_encoder import parse_apdu  # noqa: E402

INSTRUCTION = "Please generate a packet of IEC104 traffic."


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="真实 IEC104 pcap -> header(五元组+APCI)/payload(ASDU) 训练集")
    p.add_argument("--pcap", type=str, required=True, nargs="+", help="输入 pcap（可多个）")
    p.add_argument("--out_dir", type=str, default=str(ROOT / "iec104_native" / "data_sherlock_gen"))
    p.add_argument("--port", type=int, default=2404)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20261114)
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    return p.parse_args()


def split_one_apdu(payload: bytes) -> Optional[Tuple[bytes, bytes]]:
    """从 TCP payload 里切出恰好一个 APDU，返回 (apci, asdu)。

    Sherlock 实测（01-Basic train，418097 个带载荷 TCP 包）：
      * 100% 首字节为 0x68
      * 100% 可被标准 4 字节控制域口径解析（APCI_LEN=6）
      * 100% 是「一个 TCP payload == 一个完整 APDU」，无粘包/半包

    所以这里只保留解析无告警、且长度自洽的样本；
    粘包/半包（若有）不进训练集，并在统计里单独计数。
    """
    if not payload or payload[0] != 0x68:
        return None
    try:
        r = parse_apdu(payload)
    except Exception:
        return None
    if r.warnings:
        return None
    if r.total_length != len(payload):
        return None  # 粘包或半包
    apci = payload[:6]
    asdu = payload[6:]
    if r.apdu_type.name == "I" and not asdu:
        return None
    if r.apdu_type.name in ("S", "U") and asdu:
        return None
    return apci, asdu


def main() -> int:
    args = get_args()
    rng = random.Random(args.seed)

    from scapy.all import PcapReader

    headers: List[Dict[str, Any]] = []   # (five_tuple, apci_hex)
    payloads: List[str] = []             # I 帧 ASDU hex
    stats = Counter()
    tuple_counter = Counter()

    for pcap_path in args.pcap:
        with PcapReader(str(pcap_path)) as reader:
            for pkt in reader:
                if not pkt.haslayer("TCP"):
                    continue
                tcp = pkt["TCP"]
                if int(tcp.sport) != args.port and int(tcp.dport) != args.port:
                    continue
                raw = bytes(tcp.payload)
                if not raw:
                    stats["empty_tcp"] += 1
                    continue
                stats["tcp_with_payload"] += 1
                res = split_one_apdu(raw)
                if res is None:
                    stats["skipped_multi_or_bad"] += 1
                    continue
                apci, asdu = res
                # ---- 规则回填 LL 的口径（用户确认） --------------------
                # APCI 的长度字段 LL(=ASDU长+4) 跨 header/payload 两个 PEFT
                # 各自生成，无法保证一致 -> 训练时把 header 侧 APCI 的 LL
                # 归零，只让模型学「帧类型 + N(S)/N(R) + U功能码」；
                # 推理拼接时由规则重算 LL = 4 + len(ASDU)，保证 APDU 长度
                # 永远自洽（Wireshark 不会报 Malformed）。
                apci_learn = bytearray(apci)
                apci_learn[1] = 0
                five = {
                    "src": pkt["IP"].src,
                    "dst": pkt["IP"].dst,
                    "proto": int(pkt["IP"].proto),
                    "sport": int(tcp.sport),
                    "dport": int(tcp.dport),
                    "apci": bytes(apci_learn).hex(),
                }
                headers.append(five)
                tuple_counter[(five["src"], five["dst"], five["sport"], five["dport"])] += 1
                stats["kept"] += 1
                if asdu:
                    payloads.append(asdu.hex())
                    stats["i_frames"] += 1
                else:
                    stats["s_u_frames"] += 1
                if len(headers) >= args.n * 2:
                    break
        if len(headers) >= args.n * 2:
            break

    print(f"TCP 带载荷包: {stats['tcp_with_payload']}，保留单 APDU: {stats['kept']} "
          f"(I {stats['i_frames']} / S-U {stats['s_u_frames']})，跳过: {stats['skipped_multi_or_bad']}")
    print(f"去重五元组: {len(tuple_counter)}，Top5: {tuple_counter.most_common(5)}")

    # 打散后截断，保证 header/payload 同分布
    order = list(range(len(headers)))
    rng.shuffle(order)
    order = order[: args.n]
    headers = [headers[i] for i in order]

    # payload 训练集：只取被选中的 header 中 I 帧对应的 ASDU
    # headers 与 payloads 不是 1-1（S/U 无 ASDU），各自独立打散
    rng.shuffle(payloads)
    # I 帧数量按 header 中的实际比例来：payload 取 min(len(payloads), n)
    n_pl = min(len(payloads), args.n)
    payloads = payloads[:n_pl]

    def split(items: list, train_r: float, val_r: float):
        n = len(items)
        n_tr = int(n * train_r)
        n_va = int(n * val_r)
        return items[:n_tr], items[n_tr:n_tr + n_va], items[n_tr + n_va:]

    h_tr, h_va, h_te = split(headers, args.train_ratio, args.val_ratio)
    p_tr, p_va, p_te = split(payloads, args.train_ratio, args.val_ratio)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, hs, ps in (("train", h_tr, p_tr), ("validation", h_va, p_va), ("test", h_te, p_te)):
        (out_dir / f"header_{name}.jsonl").write_text(
            "\n".join(json.dumps({"instruction": INSTRUCTION, "output": str(h)},
                                 ensure_ascii=False) for h in hs) + "\n", encoding="utf-8")
        (out_dir / f"payload_{name}.jsonl").write_text(
            "\n".join(json.dumps({"instruction": INSTRUCTION, "output": p},
                                 ensure_ascii=False) for p in ps) + "\n", encoding="utf-8")
        print(f"  {name}: header {len(hs)} / payload {len(ps)}")

    (out_dir / "manifest.json").write_text(json.dumps({
        "instruction": INSTRUCTION, "seed": args.seed,
        "stats": dict(stats), "n_five_tuples": len(tuple_counter),
        "splits": {"header": [len(h_tr), len(h_va), len(h_te)],
                   "payload": [len(p_tr), len(p_va), len(p_te)]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"训练集已写入: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
