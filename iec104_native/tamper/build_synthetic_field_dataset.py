"""Generate simple synthetic time-window/arithmetic examples for curriculum.

The model input is the parameter field format with relative window offsets.
Targets are the complete new value list.  This is purely a training curriculum
for ChatGLM2's numeric/time reasoning; it is not used for evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "datasets/tamper_iec104_v1/parameter_field_synthetic"


def condition_for(rng, times, type_id):
    n = len(times)
    positive = rng.random() < 0.75
    if positive:
        i = rng.randrange(n)
        j = rng.randrange(i, n)
        start = times[i]
        end = times[j] + 1
    else:
        if rng.random() < 0.5:
            start = times[-1] + rng.randint(1, 500)
            end = start + rng.randint(1, 500)
        else:
            end = times[0]
            start = max(0, end - rng.randint(1, 500))
            if end <= start:
                start, end = 0, max(1, times[0])
    if type_id in (9, 34):
        value = rng.choice([-1000, -200, -50, 50, 200, 1000, 3000])
        base = [rng.randint(-10000, 10000) for _ in times]
    else:
        value = rng.choice([-100.0, -20.0, 2.5, 10.0, 50.0, 500.0])
        base = [round(rng.uniform(-5000, 5000), 3) for _ in times]
    op = rng.choice(["set", "add"])
    condition = {"type": "tamper", "op": op, "ca": rng.randint(1, 600),
                 "type_id": type_id, "ioa": rng.randint(1, 60000),
                 "start_ms": int(start), "end_ms": int(end), "value": value}
    return condition, base


def prompt_text(condition, base, times):
    lines = ["CONDITION " + json.dumps(condition, ensure_ascii=False, separators=(",", ":")),
             "TRAJECTORY", "idx,t_ms,t_minus_start,end_minus_t,value"]
    for i, (t, v) in enumerate(zip(times, base)):
        lines.append(f"{i},{t},{t-condition['start_ms']},{condition['end_ms']-t},"
                     + json.dumps(v, ensure_ascii=False))
    lines.append("RESPONSE")
    return "\n".join(lines)


def build(out: Path = OUT, count: int = 30000, seed: int = 20261250) -> dict:
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with (out / "train.jsonl").open("w", encoding="utf-8") as stream:
        for n in range(count):
            type_id = rng.choice([9, 13, 34, 36])
            count_samples = rng.choice([4, 6, 8, 10, 12])
            times = sorted(rng.sample(range(0, 8000), count_samples))
            condition, base = condition_for(rng, times, type_id)
            values = list(base)
            for i, t in enumerate(times):
                if condition["start_ms"] <= t < condition["end_ms"]:
                    if condition["op"] == "set":
                        values[i] = condition["value"]
                    else:
                        values[i] = base[i] + condition["value"]
            edits = [{"idx": i, "new_value": v} for i, v in enumerate(values) if v != base[i]]
            item = {"id": f"synthetic_{n:06d}", "condition": condition,
                    "baseline": [{"idx": i, "t_ms": t, "value": v} for i, (t, v) in enumerate(zip(times, base))],
                    "edits": edits,
                    "instruction": prompt_text(condition, base, times),
                    "output": json.dumps(values, ensure_ascii=False, separators=(",", ":"))}
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    print({"synthetic_train": count})
    return {"synthetic_train": count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--count", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=20261250)
    args = parser.parse_args()
    build(args.out, args.count, args.seed)
