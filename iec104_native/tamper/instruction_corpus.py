"""Build the unified instruction corpus for normal/flood/tamper (v1).

The tamper examples are generated from the paired trajectory dataset's
conditions.  The model must learn to emit the condition JSON itself; no
regex extraction is used in training or scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "datasets/tamper_iec104_v1"
TRAJ_ROOT = DATA_ROOT / "trajectory"
OLD_INSTRUCTION = ROOT / "iec104_native/output/instruction_unified"
OUT = DATA_ROOT / "instruction"

PROMPT_VERSION = "tamper_unified_v1"
PROMPT = (
    "把 IEC-104 离线流量要求转成一行 JSON。type=normal/flood/tamper。"
    "normal 填 packets，多条连接加 sessions、scope(each/total)；"
    "flood 填 rate_pps，或 duration_s 与 packets，或 packets。"
    "tamper 填 {\"type\":\"tamper\",\"op\":\"set\"或\"add\",\"ca\":整数,"
    "\"type_id\":9/13/34/36,\"ioa\":整数,\"start_ms\":整数,\"end_ms\":整数,"
    "\"value\":数值}，set 在 [start_ms,end_ms) 改为 value，add 增加 value(可负)。"
    "时间从首个 IEC-104 I 帧起算，单位毫秒，秒需换算。"
    "单个测点、单个连续区间；不推算；无法确定输出 null。请求："
)

# Target, time and operation phrasing.  Train wrappers are used for train,
# validation and the in-distribution test.  The two phrase wrappers are held
# out from training and used by the phrase-generalisation test.
TARGETS = [
    "CA={ca}、TypeID={type_id}、IOA={ioa} 的遥测值",
    "CA={ca} 的 TypeID={type_id}、IOA={ioa} 测点读数",
    "公共地址 {ca}、TypeID {type_id}、IOA {ioa} 对应的量测值",
    "CA={ca}, TypeID={type_id}, IOA={ioa} 的测量值",
    "CA {ca} / TypeID {type_id} / IOA {ioa} 的遥测",
]
MS_PERIODS = [
    "{start} 到 {end} 毫秒",
    "{start}ms 至 {end}ms",
    "第 {start} 毫秒至第 {end} 毫秒",
]
SECONDS_PERIODS = [
    "{start_s} 秒到 {end_s} 秒",
    "{start_s}s–{end_s}s",
    "第 {start_s} 秒至第 {end_s} 秒",
]
WRAPPERS = [
    "在 {period}，把 {target}{op}。",
    "请将 {target} 在 {period} {op}。",
    "{period}，对 {target} 执行篡改：{op}。",
    "生成一个 IEC-104 篡改需求：时间窗 {period}，{target}{op}。",
    "把 {target} 的时间范围限定在 {period}，{op}。",
    "篡改 {target}：{period}，{op}。",
    "在 {period} 内对 {target} {op}。",
    "请对 {target} 做如下篡改：时间范围 {period}，{op}。",
]
# Held out for end-to-end phrase generalisation only.
WRAPPERS_HELDOUT = [
    "现在要修改 {target}，限定时间 {period}，{op}。",
    "针对 {target}，在 {period} 期间{op}。",
]
SET_VERBS = ["改为", "设为", "改成", "置为", "调整为"]
ADD_POS_VERBS = ["增加", "提高", "加上", "上调", "突增"]
ADD_NEG_VERBS = ["减少", "降低", "减去", "下调"]


def prompt(text: str) -> str:
    return PROMPT + text + "\nJSON："


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def _seconds(ms: int) -> str:
    return format(ms / 1000, ".3f").rstrip("0").rstrip(".") or "0"


def format_value(value, type_id: int) -> str:
    if type_id in (9, 34):
        return str(int(round(value)))
    return str(round(float(value), 3))


def condition_label(condition: dict) -> dict:
    return {
        "type": "tamper", "op": condition["op"], "ca": int(condition["ca"]),
        "type_id": int(condition["type_id"]), "ioa": int(condition["ioa"]),
        "start_ms": int(condition["start_ms"]), "end_ms": int(condition["end_ms"]),
        "value": (int(round(condition["value"])) if condition["type_id"] in (9, 34)
                  else round(float(condition["value"]), 3)),
    }


def render_tamper(condition: dict, rng: random.Random, phrase_set: str = "train") -> str:
    """Render one natural-language tamper request.  Only the label matters."""
    type_id = condition["type_id"]
    value = condition["value"]
    if phrase_set == "heldout":
        wrappers = WRAPPERS_HELDOUT
    else:
        wrappers = WRAPPERS
    target = rng.choice(TARGETS).format(ca=condition["ca"], type_id=type_id, ioa=condition["ioa"])
    use_ms = rng.random() < 0.5
    if use_ms:
        period = rng.choice(MS_PERIODS).format(start=condition["start_ms"], end=condition["end_ms"])
    else:
        period = rng.choice(SECONDS_PERIODS).format(start_s=_seconds(condition["start_ms"]),
                                                    end_s=_seconds(condition["end_ms"]))
    if condition["op"] == "set":
        op = f"{rng.choice(SET_VERBS)} {format_value(value, type_id)}"
    else:
        if float(value) >= 0:
            op = f"{rng.choice(ADD_POS_VERBS)} {format_value(abs(float(value)), type_id)}"
        else:
            op = f"{rng.choice(ADD_NEG_VERBS)} {format_value(abs(float(value)), type_id)}"
    body = rng.choice(wrappers).format(period=period, target=target, op=op)
    return body if body.startswith("请") or body.startswith("生成") else body


def _load_old_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows.append(item)
    return rows


def _normal_flood_rows() -> tuple[list[dict], list[dict], list[dict]]:
    """Return train, validation, holdout rows using the new prompt."""
    train = _load_old_rows(OLD_INSTRUCTION / "train.jsonl")
    validation = _load_old_rows(OLD_INSTRUCTION / "validation.jsonl")
    active = json.loads((OLD_INSTRUCTION / "active_learn.json").read_text(encoding="utf-8"))
    holdout = json.loads((OLD_INSTRUCTION / "holdout.json").read_text(encoding="utf-8"))
    seen = set()
    train_rows = []
    for item in [*train, *active]:
        text = item.get("text") or item["instruction"].split("请求：")[-1].split("\nJSON：")[0]
        output = item.get("output") or json.dumps(item.get("expected"), ensure_ascii=False, separators=(",", ":"))
        if item.get("expected", "__missing__") is None and item.get("output") == "null":
            output = "null"
        key = (text, output)
        if key in seen:
            continue
        seen.add(key)
        train_rows.append({"instruction": prompt(text), "output": output, "text": text,
                           "kind": "normal_flood", "source": "old_corpus",
                           "expected": None if output == "null" else json.loads(output)})
    val_rows = []
    for item in validation:
        text = item.get("text") or item["instruction"].split("请求：")[-1].split("\nJSON：")[0]
        output = item.get("output") or json.dumps(item.get("expected"), ensure_ascii=False, separators=(",", ":"))
        val_rows.append({"instruction": prompt(text), "output": output, "text": text,
                         "kind": "normal_flood", "expected": None if output == "null" else json.loads(output)})
    hold_rows = []
    for row in holdout:
        expected = row.get("expected")
        output = "null" if expected is None else compact(expected)
        hold_rows.append({"instruction": prompt(row["text"]), "output": output, "text": row["text"],
                          "kind": "normal_flood", "expected": expected})
    return train_rows, val_rows, hold_rows


def _tamper_rows(split: str, phrase_set: str, rng: random.Random) -> list[dict]:
    path = TRAJ_ROOT / f"{split}.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        example = json.loads(line)
        condition = condition_label(example["condition"])
        text = render_tamper(condition, rng, phrase_set=phrase_set)
        rows.append({"instruction": prompt(text), "output": compact(condition), "text": text,
                     "kind": "tamper", "condition_id": example["id"],
                     "expected": condition, "target": example["target"],
                     "positive": example["positive"],
                     "source_group": example["source_group"]})
    return rows


def build(out_dir: Path = OUT) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nf_train, nf_val, nf_hold = _normal_flood_rows()
    rng_t = random.Random(20261221)
    rng_v = random.Random(20261222)
    rng_ts = random.Random(20261223)
    rng_tp = random.Random(20261224)
    tamper_train = _tamper_rows("train", "train", rng_t)
    tamper_val = _tamper_rows("validation", "train", rng_v)
    tamper_test = _tamper_rows("test", "train", rng_ts)
    tamper_test_phrases = _tamper_rows("test", "heldout", rng_tp)

    train = nf_train + tamper_train
    validation = nf_val + tamper_val
    test = nf_hold + tamper_test
    test_phrases = nf_hold + tamper_test_phrases
    for name, rows in [("train", train), ("validation", validation), ("test", test),
                       ("test_phrases", test_phrases), ("holdout_normal_flood", nf_hold)]:
        write_jsonl(out_dir / f"{name}.jsonl", rows)
    manifest = {
        "version": PROMPT_VERSION,
        "prompt": PROMPT,
        "counts": {
            "train_normal_flood": len(nf_train), "train_tamper": len(tamper_train),
            "validation_normal_flood": len(nf_val), "validation_tamper": len(tamper_val),
            "test_normal_flood": len(nf_hold), "test_tamper": len(tamper_test),
            "test_phrases_tamper": len(tamper_test_phrases),
        },
        "wrappers_train": WRAPPERS,
        "wrappers_heldout": WRAPPERS_HELDOUT,
        "condition_labels": "tamper conditions are copied from trajectory dataset conditions",
        "time_origin": "first IEC-104 I frame; fields start_ms/end_ms",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = build(args.out_dir)
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
