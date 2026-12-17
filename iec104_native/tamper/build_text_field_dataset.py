"""Build a text-level conditional trajectory corpus.

Input: condition JSON plus the target channel's normal samples.
Output: JSON list of [sample_index, new_value] edits.  This is an alternative
model form that uses ChatGLM2's pretrained text/number representations instead
of custom numeric token embeddings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/trajectory"
OUT = ROOT / "datasets/tamper_iec104_v1/text_field"

PROMPT = (
    "根据篡改条件和正常测点轨迹，输出被修改采样的 JSON 列表，每项为[样本序号,新值]。"
    "set 表示改为 value，add 表示增加 value，只有时间窗[start_ms,end_ms)内的采样才修改；"
    "没有修改输出[]。不要解释，只输出 JSON。\n"
)


def context_text(row: dict) -> str:
    condition = {k: row["condition"][k] for k in
                 ("type", "op", "ca", "type_id", "ioa", "start_ms", "end_ms", "value")}
    lines = [f"篡改条件：{json.dumps(condition, ensure_ascii=False, separators=(',', ':'))}",
             "正常测点轨迹（每行：序号,相对毫秒,值）："]
    for sample in row["baseline"]:
        lines.append(f"{sample['idx']},{sample['t_ms']},{json.dumps(sample['value'])}")
    lines.append("输出：")
    return PROMPT + "\n".join(lines)


def build(out: Path = OUT) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "tamper_text_field_v1", "source": str(DATA), "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        out_rows = []
        for row in rows:
            output = json.dumps([[int(item["idx"]), item["new_value"]] for item in row["edits"]],
                                ensure_ascii=False, separators=(",", ":"))
            out_rows.append({"instruction": context_text(row), "output": output,
                             "id": row["id"], "condition": row["condition"],
                             "baseline": row["baseline"], "edits": row["edits"]})
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for item in out_rows:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][split] = {"examples": len(out_rows)}
    # A small metadata-only copy for inspection/evaluation scripts.
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(build(args.out), ensure_ascii=False, indent=2))
