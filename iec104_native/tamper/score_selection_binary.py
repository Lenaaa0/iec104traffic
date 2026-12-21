"""Evaluate pure ChatGLM2 0/1 per-sample time selection."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/selection_binary_12/test.jsonl"
ADAPTER = ROOT / "iec104_native/output/tamper_v1/selection_binary_v1"
REPORT = ROOT / "reports/tamper_v1_2026-12-17"


def parse_label(raw: str):
    text = raw.strip()
    if text in ("0", "1"):
        return int(text)
    # tolerate a pure label wrapped by model response markers only
    digits = [c for c in text if c in "01"]
    return int(digits[0]) if len(digits) == 1 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--limit-chunks", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    rows = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
    groups = defaultdict(list)
    for row in rows:
        chunk = row["id"].rsplit("__q", 1)[0]
        groups[chunk].append(row)
    chunk_ids = list(groups)[:args.limit_chunks]
    from iec104_generation.trafficllm_backend import ChatGLM2Backend
    backend = ChatGLM2Backend(str(ROOT / "models/chatglm2/chatglm2-6b"), str(args.adapter),
                              pre_seq_len=128, device="cuda", dtype="float16", max_new_tokens=args.max_new_tokens)
    chunks, examples = [], []
    for ci, chunk_id in enumerate(chunk_ids, 1):
        items = sorted(groups[chunk_id], key=lambda r: r["query"])
        preds = []
        for item in items:
            raw = backend.generate(item["instruction"])
            pred = parse_label(raw)
            preds.append({"id": item["id"], "query": item["query"], "label": item["label"],
                          "pred": pred, "raw": raw})
        exact = len(preds) == len(items) and all(p["pred"] == p["label"] for p in preds)
        chunks.append({"chunk": chunk_id, "n": len(items), "exact": exact, "preds": preds})
        examples.extend(preds)
        if ci % 10 == 0:
            print(f"chunks {ci}/{len(chunk_ids)} exact={sum(c['exact'] for c in chunks)/len(chunks):.4f}",
                  flush=True)
    tp = sum(1 for e in examples if e["pred"] == 1 and e["label"] == 1)
    fp = sum(1 for e in examples if e["pred"] == 1 and e["label"] == 0)
    fn = sum(1 for e in examples if e["pred"] == 0 and e["label"] == 1)
    chunk_exact = sum(c["exact"] for c in chunks) / len(chunks)
    result = {"n_chunks": len(chunks), "n_examples": len(examples), "chunk_exact": chunk_exact,
              "sample_accuracy": sum(1 for e in examples if e["pred"] == e["label"]) / len(examples),
              "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
              "adapter": str(args.adapter)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("w", encoding="utf-8") as stream:
            for chunk in chunks:
                stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
