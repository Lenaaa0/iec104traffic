"""Parameter field value task conditioned on selected sample indices.

The timing selection is supplied as an explicit parameter list; the ChatGLM2
field generates only the new values for those selected samples.  At deployment
the learned timing head supplies that list.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "datasets/tamper_iec104_v1/parameter_field_12"
OUT = ROOT / "datasets/tamper_iec104_v1/parameter_field_selected_12"


def prompt_text(condition, selected, samples):
    lines = ["CONDITION " + json.dumps(condition, ensure_ascii=False, separators=(",", ":")),
             "SELECTED " + json.dumps(selected, separators=(",", ":")),
             "TRAJECTORY"]
    for s in samples:
        lines.append(f"{s['idx']},{s['t_ms']},{json.dumps(s['value'], ensure_ascii=False)}")
    lines.append("RESPONSE")
    return "\n".join(lines)


def build(out: Path = OUT) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "tamper_parameter_field_selected_12_v1", "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (SRC / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                edit_map = {int(e["idx"]): e["new_value"] for e in row["edits"]}
                selected = sorted(edit_map)
                values = [edit_map[i] for i in selected]
                item = {"id": row["id"], "instruction": prompt_text(row["condition"], selected, row["baseline"]),
                        "output": json.dumps(values, ensure_ascii=False, separators=(",", ":")),
                        "condition": row["condition"], "baseline": row["baseline"],
                        "edits": row["edits"], "selected_indices": selected,
                        "expected_values": values}
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {"examples": len(rows)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(build(parser.parse_args().out), ensure_ascii=False, indent=2))
