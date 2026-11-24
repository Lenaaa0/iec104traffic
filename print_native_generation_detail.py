#!/usr/bin/env python
# coding=utf-8
"""打印原项目生成实测的逐条判定明细（只读，不做任何推理）。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "output" / "trafficllm_native_gen"


def main() -> int:
    data = json.loads((OUTDIR / "native_generation_scale.json").read_text(encoding="utf-8"))
    rows = data["rows"]

    print("=" * 100)
    print("【payload 逐条 IEC104 分层判定】")
    print("=" * 100)
    for r in rows:
        v = r["iec104_verdict"]
        label = r["prompt"].replace("Please generate a packet of ", "").replace(" traffic.", "")
        print(f"{label:16s} | {v['category']} {v['layer']} | bytes={r['payload_bytes']:4d} | {v['reason'][:88]}")

    print()
    print("=" * 100)
    print("【header 字段层判定明细】")
    print("=" * 100)
    for r in rows:
        label = r["prompt"].replace("Please generate a packet of ", "").replace(" traffic.", "")
        print(f"{label:16s} | {r['header_field_level_verdict']} | keys={r['header_keys']}")
        print(f"    raw: {r['header_raw'][:120]}")

    print()
    print("=" * 100)
    print("【汇总】")
    print("=" * 100)
    print(json.dumps(data["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
