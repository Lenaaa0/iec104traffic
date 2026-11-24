#!/usr/bin/env python3
"""从测试集中抽取样本，用于双阶段推理演示。"""
import json
import os
import sys


def load_samples(test_file, n=1):
    out = []
    with open(test_file, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
            if len(out) >= n:
                break
    return out


if __name__ == "__main__":
    test_file = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    samples = load_samples(test_file, n)
    for s in samples:
        print("INSTRUCTION:", s["instruction"][:300])
        print("OUTPUT:", s["output"])
        print("-" * 60)
    with open("/tmp/tl_prompt.txt", "w", encoding="utf-8") as f:
        f.write(samples[0]["instruction"])
    print(f"prompt written to /tmp/tl_prompt.txt ({len(samples[0]['instruction'])} chars)")
