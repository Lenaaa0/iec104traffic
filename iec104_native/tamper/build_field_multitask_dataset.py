"""One ChatGLM2 field adapter for three tasks: select / set / add."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/tamper_iec104_v1/field_multitask_v1"
SRC = ROOT / "datasets/tamper_iec104_v1"


def load(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build(out: Path = OUT) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    selection = load(SRC / "selection_raw_12/train.jsonl")
    set_rows = [r for r in load(SRC / "value_minimal_12/train.jsonl") if r.get("op") == "set"]
    add_rows = load(SRC / "value_add_scale/train.jsonl")
    rows = []
    for r in selection:
        rows.append({"id": r["id"], "task": "select", "instruction": r["instruction"], "output": r["output"]})
    for r in set_rows:
        rows.append({"id": r["id"], "task": "set", "instruction": r["instruction"], "output": r["output"]})
    for r in add_rows:
        rows.append({"id": r["id"], "task": "add", "instruction": r["instruction"], "output": r["output"]})
    with (out / "train.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    # evaluation files retain the same prompts
    with (out / "select_test.jsonl").open("w", encoding="utf-8") as stream:
        for r in load(SRC / "selection_raw_12/test.jsonl"):
            stream.write(json.dumps({"id": r["id"], "task": "select", "instruction": r["instruction"],
                                     "output": r["output"], "label": r["label"], "query": r["query"]},
                                    ensure_ascii=False, separators=(",", ":")) + "\n")
    with (out / "set_test.jsonl").open("w", encoding="utf-8") as stream:
        for r in load(SRC / "value_minimal_12/test.jsonl"):
            if r.get("op") == "set":
                stream.write(json.dumps({"id": r["id"], "task": "set", "instruction": r["instruction"],
                                         "output": r["output"], "target": r["target"], "op": r["op"]},
                                        ensure_ascii=False, separators=(",", ":")) + "\n")
    with (out / "add_test.jsonl").open("w", encoding="utf-8") as stream:
        for r in load(SRC / "value_add_12/test.jsonl"):
            stream.write(json.dumps({"id": r["id"], "task": "add", "instruction": r["instruction"],
                                     "output": r["output"], "target": r["target"], "op": "add"},
                                    ensure_ascii=False, separators=(",", ":")) + "\n")
    result = {"train": len(rows), "select": len(selection), "set": len(set_rows), "add": len(add_rows),
              "select_test": sum(1 for _ in (out / "select_test.jsonl").open()),
              "set_test": sum(1 for _ in (out / "set_test.jsonl").open()),
              "add_test": sum(1 for _ in (out / "add_test.jsonl").open())}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(build(parser.parse_args().out), ensure_ascii=False, indent=2))
