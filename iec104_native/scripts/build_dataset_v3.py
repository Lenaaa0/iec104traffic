#!/usr/bin/env python
# coding=utf-8
"""构建 IEC-104 **APCI 头生成**语料（v3 架构）。

与 :mod:`iec104_native.scripts.build_dataset`（v1/v2）的区别：
目标串里的 ``raw:`` 只含 **6 字节 APCI 头**，不含 ASDU。

用法::

    python3 iec104_native/scripts/build_dataset_v3.py --n 20000

产物（全部写入 ``iec104_native/data_v3/``）：

* ``train.jsonl`` / ``validation.jsonl`` / ``test.jsonl`` —— 8:1:1 切分
* ``manifest.json`` —— 分布统计（TypeID / 帧类型 / 长度字段 / U 功能码）
* ``corpus_selfcheck.json`` —— APCI 头 + ASDU 拼接后的可解析性自检

本脚本**不触碰** ``datasets/``、``output/``、``iec104_generation/`` 的产物。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from iec104_native.corpus_builder_v3 import (  # noqa: E402
    CATEGORIES,
    build_corpus,
    samples_to_records,
    split_corpus,
    write_jsonl,
    write_manifest,
)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="构建 IEC-104 APCI 头生成语料（v3）"
    )
    parser.add_argument(
        "--n", type=int, default=20000, help="样本总数（默认 20000）"
    )
    parser.add_argument(
        "--seed", type=int, default=20261111, help="随机种子（默认 20261111）"
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "iec104_native" / "data_v3"),
        help="输出目录",
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.8, help="训练集比例（论文 8:1:1）"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.1, help="验证集比例（论文 8:1:1）"
    )
    return parser.parse_args()


def main() -> int:
    args = get_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] 构建 {args.n} 条 v3 语料（seed={args.seed}）...")
    samples = build_corpus(args.n, seed=args.seed)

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
            "purpose": (
                "TrafficLLM IEC-104 **APCI 头**生成（v3 架构）；"
                "模型只学 APCI 头，ASDU 规则随机，长度字段由拼接器回填"
            ),
            "version": "v3-apci-header",
            "seed": args.seed,
            "n_total": len(samples),
            "categories": list(CATEGORIES.keys()),
            "split_ratio": [
                args.train_ratio,
                args.val_ratio,
                round(1 - args.train_ratio - args.val_ratio, 4),
            ],
            "target_format": (
                "<label>.pcap (iec104.apci: 0x68 0xLL, iec104.frame_type: X, "
                "[iec104.u_function: N, iec104.test: B,] raw: <6字节APCI>)"
            ),
            "raw_contains": "APCI 头 6 字节（**不含 ASDU**）",
            "model_scope": "0x68 起始标识 + 帧类型 + U 功能码 + TEST 位",
            "rule_scope": "APCI 长度字段（=4+len(ASDU)）、N(S)/N(R) 占位、ASDU 全部",
            "source_encoder": "iec104_generation.asdu_encoder / apdu_encoder",
            "frame_type_distribution": "I 60% / S 15% / U 25%",
        },
    )

    print("[4/4] 自检：APCI 头 + ASDU 拼接后是否可被既有解析器还原...")
    from iec104_generation.apdu_encoder import parse_apdu

    ok = 0
    failures = []
    for s in samples:
        # 复现拼接器逻辑（规则层）：长度回填 + ASDU 拼接
        declared = 4 + len(s.asdu_bytes) if s.asdu_bytes else 4
        apci = bytes([s.apci_bytes[0], declared]) + s.apci_bytes[2:6]
        apdu = apci + s.asdu_bytes
        try:
            parse_apdu(apdu)
            ok += 1
        except Exception as exc:  # pragma: no cover - 自检路径
            failures.append(
                {
                    "category": s.category,
                    "frame_type": s.frame_type.name,
                    "error": str(exc),
                }
            )

    report = {
        "checked": len(samples),
        "parsed_ok": ok,
        "parse_failures": failures[:20],
        "parse_failure_count": len(failures),
        "note": (
            "自检对象是「规则拼接后的完整 APDU」——"
            "验证长度字段回填与 ASDU 拼接的正确性"
        ),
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
