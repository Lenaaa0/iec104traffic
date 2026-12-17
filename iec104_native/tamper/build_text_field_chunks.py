"""Build a text conditional-editing corpus with fixed 12-sample trajectory chunks.

Each existing 24-sample example is split into two independent 12-sample chunks.
The tamper condition stays global; labels are recomputed for whichever local
chunk contains the affected samples.  This shortens the text prompt and output
and adds many condition-outside-chunk negatives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/tamper_iec104_v1/trajectory"
OUT = ROOT / "datasets/tamper_iec104_v1/text_field_12"

PROMPT = (
    "根据篡改条件和正常测点轨迹，输出被修改采样的 JSON 列表，每项为[样本序号,新值]。"
    "set 表示改为 value，add 表示增加 value，只有时间窗[start_ms,end_ms)内的采样才修改；"
    "没有修改输出[]。不要解释，只输出 JSON。\n"
)


def context_text(condition: dict, samples: list[dict]) -> str:
    cond = {k: condition[k] for k in
            ("type", "op", "ca", "type_id", "ioa", "start_ms", "end_ms", "value")}
    lines = [f"篡改条件：{json.dumps(cond, ensure_ascii=False, separators=(',', ':'))}",
             "正常测点轨迹（每行：序号,相对毫秒,值）："]
    for sample in samples:
        lines.append(f"{sample['idx']},{sample['t_ms']},{json.dumps(sample['value'])}")
    lines.append("输出：")
    return PROMPT + "\n".join(lines)


def build(out: Path = OUT, chunk_size: int = 12) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": "tamper_text_field_12_v1", "chunk_size": chunk_size, "splits": {}}
    for split in ("train", "validation", "test"):
        rows = [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text().splitlines()
                if line.strip()]
        count = 0
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                for offset in range(0, len(row["baseline"]), chunk_size):
                    part = row["baseline"][offset:offset + chunk_size]
                    local = [{"idx": i, "t_ms": x["t_ms"], "value": x["value"]}
                             for i, x in enumerate(part)]
                    edits = []
                    for edit in row["edits"]:
                        new_index = int(edit["idx"]) - offset
                        if 0 <= new_index < len(part):
                            edits.append({"idx": new_index, "new_value": edit["new_value"]})
                    output_edits = [[int(item["idx"]), item["new_value"]] for item in edits]
                    item = {
                        "instruction": context_text(row["condition"], local),
                        "output": json.dumps(output_edits, ensure_ascii=False, separators=(",", ":")),
                        "id": f"{row['id']}__part{offset // chunk_size}",
                        "condition": row["condition"], "baseline": local, "edits": edits,
                    }
                    stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                    count += 1
        manifest["splits"][split] = {"examples": count}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(build(args.out), ensure_ascii=False, indent=2))
