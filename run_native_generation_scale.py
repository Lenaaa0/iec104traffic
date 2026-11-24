#!/usr/bin/env python
# coding=utf-8
"""扩大样本量的原项目生成实测（多标签、多轮），用于给出统计结论。

目的
----
前一轮只有 3 个 prompt，样本量不足以支撑「原项目生成物不适配 IEC104」的
统计结论。本脚本用**多个标签 × 多次采样**扩大样本量，并给出：

* 生成成功（能拿到 payload）率；
* 十六进制可提取率；
* IEC104 结构合法率（判定到 L5）；
* 分层归因（A 结构层 / B 值层 / C 无法判定）分布；
* 与等长随机字节对照组的对比。

解码策略用**原项目原生参数**（``do_sample=True, top_p=0.8, temperature=0.8``），
因为原项目 ``tutorials/generation.py`` 调用的 ``model.chat()`` 就是这个默认值。
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from iec104_generation.trafficllm_backend import ChatGLM2Backend  # noqa: E402
from run_native_iec104_adaptation_diagnosis import classify_hex_payload  # noqa: E402

MODEL_PATH = "models/chatglm2/chatglm2-6b"
PEFT_ROOT = "models/chatglm2/peft"
PEFT_PAYLOAD = f"{PEFT_ROOT}/ustc-tfc-2016-generation-packet-payload/checkpoint-10000"
PEFT_HEADER = f"{PEFT_ROOT}/ustc-tfc-2016-generation-packet-header/checkpoint-10000"

OUTDIR = ROOT / "output" / "trafficllm_native_gen"
RNG = random.Random(20261104)

# USTC-TFC2016 的标签集合（来自 datasets/ustc-tfc-2016/ustc-tfc-2016_label.json）
LABELS = [
    "Neris", "Zeus", "BitTorrent", "Facetime", "FTP", "Gmail", "MySQL",
    "Outlook", "SMB", "Skype", "Weibo", "WorldOfWarcraft", "Cridex", "Geodo",
    "Htbot", "Miuref", "Neris", "Nsis-ay", "Shifu", "Tinba", "Virut",
]


def extract_bytes(text: str) -> bytes:
    cleaned = "".join(ch for ch in text if ch in "0123456789abcdefABCDEF")
    if len(cleaned) % 2 != 0:
        cleaned = cleaned[:-1]
    return bytes.fromhex(cleaned)


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    prompts = [f"Please generate a packet of {lb} traffic." for lb in LABELS]

    cache_p = OUTDIR / "native_generation_payloads.json"
    cache_h = OUTDIR / "native_generation_headers.json"

    # ---- payload 采样（带缓存，避免重复 GPU 推理）----
    if cache_p.exists():
        payload_rows = json.loads(cache_p.read_text(encoding="utf-8"))
        print(f"复用缓存 payload: {cache_p} ({len(payload_rows)} 条)")
    else:
        print(f"加载 payload PEFT，采样 {len(prompts)} 条…")
        b = ChatGLM2Backend(
            model_path=MODEL_PATH, peft_path=PEFT_PAYLOAD, device="cuda",
            dtype="float16", pre_seq_len=128, max_new_tokens=512,
            do_sample=True, temperature=0.8, top_p=0.8,
        )
        payload_rows = []
        for p in prompts:
            rec = b.generate_with_record(p)
            payload_rows.append({
                "prompt": p,
                "raw_output": rec.raw_output,
                "generated_tokens": rec.generated_tokens,
                "latency_seconds": round(rec.latency_seconds, 3),
            })
            print(f"  {p} -> {len(rec.raw_output)} chars")
        b.unload()
        cache_p.write_text(
            json.dumps(payload_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---- header 采样（较小的 max_new_tokens，因为 header 本身很短）----
    if cache_h.exists():
        header_rows = json.loads(cache_h.read_text(encoding="utf-8"))
        print(f"复用缓存 header: {cache_h} ({len(header_rows)} 条)")
    else:
        print(f"\n加载 header PEFT，采样 {len(prompts)} 条…")
        b = ChatGLM2Backend(
            model_path=MODEL_PATH, peft_path=PEFT_HEADER, device="cuda",
            dtype="float16", pre_seq_len=128, max_new_tokens=200,
            do_sample=True, temperature=0.8, top_p=0.8,
        )
        header_rows = []
        for p in prompts:
            rec = b.generate_with_record(p)
            header_rows.append({
                "prompt": p,
                "raw_output": rec.raw_output,
                "generated_tokens": rec.generated_tokens,
            })
            print(f"  {p} -> {rec.raw_output[:80]!r}")
        b.unload()
        cache_h.write_text(
            json.dumps(header_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---- 判定 ----
    import ast
    import re

    rows: List[Dict[str, Any]] = []
    for i, (pr, hr) in enumerate(zip(payload_rows, header_rows)):
        v = classify_hex_payload(pr["raw_output"])
        raw_bytes = extract_bytes(pr["raw_output"])
        hex_ok = bool(pr["raw_output"].strip()) and len(raw_bytes) > 0

        # header 字段级判定
        htext = hr["raw_output"]
        try:
            hobj = ast.literal_eval(htext)
            header_parses = isinstance(hobj, dict)
        except Exception:  # noqa: BLE001
            hobj, header_parses = None, False

        required = {"src", "dst", "proto", "sport", "dport"}
        if header_parses:
            header_keys = sorted(hobj.keys())
            missing = sorted(required - set(hobj.keys()))
            # 字段值类型/范围判定
            value_problems = []
            if "src" in hobj:
                try:
                    parts = str(hobj["src"]).split(".")
                    if len(parts) != 4 or not all(0 <= int(p) <= 255 for p in parts):
                        value_problems.append(f"src 非法: {hobj['src']!r}")
                except Exception:  # noqa: BLE001
                    value_problems.append(f"src 非法: {hobj['src']!r}")
            if "dst" in hobj:
                try:
                    parts = str(hobj["dst"]).split(".")
                    if len(parts) != 4 or not all(0 <= int(p) <= 255 for p in parts):
                        value_problems.append(f"dst 非法: {hobj['dst']!r}")
                except Exception:  # noqa: BLE001
                    value_problems.append(f"dst 非法: {hobj['dst']!r}")
            for k in ("sport", "dport"):
                if k in hobj:
                    try:
                        pv = int(hobj[k])
                        if not 0 <= pv <= 65535:
                            value_problems.append(f"{k} 越界: {pv}")
                    except Exception:  # noqa: BLE001
                        value_problems.append(f"{k} 非整数: {hobj[k]!r}")
            if "proto" in hobj:
                try:
                    if int(hobj["proto"]) not in (6, 17):
                        value_problems.append(f"proto 非法: {hobj['proto']!r}")
                except Exception:  # noqa: BLE001
                    value_problems.append(f"proto 非整数: {hobj['proto']!r}")
        else:
            header_keys, missing, value_problems = [], sorted(required), []

        rows.append({
            "index": i,
            "prompt": pr["prompt"],
            "header_raw": htext,
            "header_parses_as_dict": header_parses,
            "header_keys": header_keys,
            "header_missing_required": missing,
            "header_value_problems": value_problems,
            "header_field_level_verdict": (
                "字段缺失" if (not header_parses or missing)
                else ("字段值非法" if value_problems else "字段齐全且合法")
            ),
            "payload_hex_extractable": hex_ok,
            "payload_bytes": len(raw_bytes),
            "payload_raw_head": pr["raw_output"][:100],
            "iec104_verdict": v.to_dict(),
        })

    # ---- 汇总 ----
    n = len(rows)
    dist = Counter(r["iec104_verdict"]["category"] for r in rows)
    layers = Counter(r["iec104_verdict"]["layer"] for r in rows)
    hdist = Counter(r["header_field_level_verdict"] for r in rows)
    hex_ok_n = sum(1 for r in rows if r["payload_hex_extractable"])

    # 随机对照组
    rnd = Counter()
    for r in rows:
        rb = bytes(RNG.randrange(256) for _ in range(r["payload_bytes"]))
        rnd[classify_hex_payload(rb.hex()).category] += 1

    summary = {
        "n": n,
        "decode": "do_sample=True, top_p=0.8, temperature=0.8 (原项目 model.chat() 默认)",
        "payload_hex_extractable": f"{hex_ok_n}/{n}",
        "iec104_category_distribution": dict(dist),
        "iec104_layer_distribution": dict(layers),
        "random_control_category_distribution": dict(rnd),
        "header_field_level_verdict": dict(hdist),
        "iec104_structurally_valid_rate": f"{dist.get('B', 0)}/{n}",
    }

    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    (OUTDIR / "native_generation_scale.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {OUTDIR / 'native_generation_scale.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
