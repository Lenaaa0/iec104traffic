#!/usr/bin/env python
# coding=utf-8
"""构建 IEC-104 原生生成语料（TrafficLLM 原生迁移路径）。

用法::

    python iec104_native/scripts/build_dataset.py --n 20000 --out iec104_native/data

产物：

* ``train.jsonl`` / ``validation.jsonl`` / ``test.jsonl`` —— 论文 §III-C
  Task-Specific Traffic Tuning 所需的「指令 → 协议字节」监督对。
* ``manifest.json`` —— 语料统计与复现参数。

本脚本**不触碰**既有 ``datasets/``、``output/`` 与 ``iec104_generation/`` 的产物，
全部写入 ``iec104_native/data/``。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_native.corpus_builder import (  # noqa: E402
    CATEGORIES,
    build_corpus,
    samples_to_records,
    split_corpus,
    write_jsonl,
    write_manifest,
)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 IEC-104 原生生成语料")
    parser.add_argument(
        "--n", type=int, default=20000, help="样本总数（默认 20000）"
    )
    parser.add_argument(
        "--seed", type=int, default=20261109, help="随机种子（默认 20261109）"
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "iec104_native" / "data"),
        help="输出目录",
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.8, help="训练集比例（论文 8:1:1）"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.1, help="验证集比例（论文 8:1:1）"
    )
    parser.add_argument(
        "--conditioned",
        action="store_true",
        help=(
            "启用 v2 条件化：把 ctrl / n_s / n_r / typeid / cot / ca / ioa "
            "等随机字段的取值写进指令，使「指令 → 字节」成为适定映射。"
            "不加此开关则复现原论文的「仅标签」指令形式（v1）。"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = get_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] 构建 {args.n} 条语料（seed={args.seed}, conditioned={args.conditioned}）...")
    samples = build_corpus(args.n, seed=args.seed, conditioned=args.conditioned)

    train, val, test = split_corpus(
        samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print("[2/4] 写出 train/validation/test...")
    write_jsonl(out_dir / "train.jsonl", samples_to_records(train))
    write_jsonl(out_dir / "validation.jsonl", samples_to_records(val))
    write_jsonl(out_dir / "test.jsonl", samples_to_records(test))

    print("[3/4] 写出 manifest...")
    write_manifest(
        out_dir / "manifest.json",
        train,
        val,
        test,
        meta={
            "purpose": "TrafficLLM 原生 IEC-104 流量生成（论文 §III-C Task-Specific Traffic Tuning）",
            "seed": args.seed,
            "n_total": len(samples),
            "categories": list(CATEGORIES.keys()),
            "split_ratio": [args.train_ratio, args.val_ratio,
                            round(1 - args.train_ratio - args.val_ratio, 4)],
            "target_format": "<label>.pcap (iec104.apci: .., raw: <hex>)",
            "source_encoder": "iec104_generation.apdu_encoder / asdu_encoder",
            "conditioned": args.conditioned,
            "instruction_form": (
                "v2-conditioned（指令含随机字段取值）"
                if args.conditioned
                else "v1-label-only（仅类别标签，与原论文 TrafficLLM 生成任务一致）"
            ),
        },
    )

    print("[4/4] 自检：确认语料字节可被既有解析器还原...")
    from iec104_generation.apdu_encoder import parse_apdu

    ok = 0
    failures = []
    for s in samples:
        try:
            parse_apdu(s.raw_bytes)
            ok += 1
        except Exception as exc:  # pragma: no cover - 自检路径
            failures.append({"category": s.category, "error": str(exc)})

    report = {
        "checked": len(samples),
        "parsed_ok": ok,
        "parse_failures": failures[:20],
        "parse_failure_count": len(failures),
    }
    (out_dir / "corpus_selfcheck.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  自检: {ok}/{len(samples)} 条可解析")
    if failures:
        print(f"  警告: {len(failures)} 条解析失败，详见 corpus_selfcheck.json")

    print(f"\n完成。数据集目录: {out_dir}")
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"):
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
