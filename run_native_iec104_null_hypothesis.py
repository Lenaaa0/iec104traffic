#!/usr/bin/env python
# coding=utf-8
"""零假设对照实验：验证「原项目生成字节被判为 A 类（结构层错）」不是巧合。

对照设计
--------
对同一批模型生成的 payload，做两次判定：

1. **真实判定**：直接判定模型输出的原始字节；
2. **零假设判定**：把字节流整体**随机打乱**（内容与长度完全不变），
   或者替换为**等长均匀随机字节**，用同一套判定器再判一次。

若两种判定的分类分布几乎一致 ⇒ 「结构层失败」是**任何随机字节都会
触发的必然结果**，而不是模型特有的缺陷。

本模块**只做判定与统计，不做任何修复**。
"""

from __future__ import annotations

import json
import random
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_native_iec104_adaptation_diagnosis import classify_hex_payload  # noqa: E402

OUTDIR = ROOT / "output" / "trafficllm_native_gen"
RNG = random.Random(20261104)


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def shuffle_bytes(data: bytes) -> bytes:
    b = bytearray(data)
    RNG.shuffle(b)
    return bytes(b)


def random_bytes_like(data: bytes) -> bytes:
    return bytes(RNG.randrange(256) for _ in range(len(data)))


def main() -> int:
    files = sorted(OUTDIR.glob("decode_ablation_*.json"))
    if not files:
        print("没有找到 decode_ablation_*.json")
        return 1

    report: Dict[str, Any] = {}
    grand: Dict[str, Dict[str, int]] = {}

    for f in files:
        name = f.stem.replace("decode_ablation_", "")
        entries = json.loads(f.read_text(encoding="utf-8"))
        rows: List[Dict[str, Any]] = []
        dist = {"model": {}, "shuffled": {}, "random": {}}

        for e in entries:
            raw = extract_bytes(e["stage2b_payload"])

            v_model = classify_hex_payload(e["stage2b_payload"])
            v_shuf = classify_hex_payload(shuffle_bytes(raw).hex())
            v_rand = classify_hex_payload(random_bytes_like(raw).hex())

            for key, v in (("model", v_model), ("shuffled", v_shuf), ("random", v_rand)):
                dist[key][v.category] = dist[key].get(v.category, 0) + 1

            rows.append({
                "prompt": e["prompt"],
                "model": v_model.to_dict(),
                "shuffled": v_shuf.to_dict(),
                "random": v_rand.to_dict(),
            })

            print(f"\n=== [{name}] {e['prompt']} ({len(raw)} 字节) ===")
            print(f"  模型原始  : [{v_model.category}] {v_model.layer} — {v_model.reason}")
            print(f"  打乱对照  : [{v_shuf.category}] {v_shuf.layer} — {v_shuf.reason}")
            print(f"  随机对照  : [{v_rand.category}] {v_rand.layer} — {v_rand.reason}")

        report[name] = {"rows": rows, "distribution": dist}
        grand[name] = dist
        print(f"\n[{name}] 分布: {json.dumps(dist, ensure_ascii=False)}")

    (OUTDIR / "iec104_adaptation_null_hypothesis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {OUTDIR / 'iec104_adaptation_null_hypothesis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
