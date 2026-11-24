#!/usr/bin/env python3
"""从 results/full/summary.json 生成全量评估的 Markdown 表格。

用法: python render_full_table.py [summary.json 路径]
输出直接打印到 stdout, 可粘贴进 REPRODUCTION.md。
"""
import json
import os
import sys

DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results", "full", "summary.json")

DS_MAP = {
    "MTD": "USTC TFC 2016", "BND": "ISCX Botnet 2014",
    "WAD": "CSIC 2010", "AAD": "DAPT 2020",
    "EVD": "ISCX VPN 2016", "TBD": "ISCX Tor 2016",
}
ORDER = ["MTD", "BND", "WAD", "AAD", "EVD", "TBD"]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    if not os.path.exists(path):
        print(f"(尚未生成: {path})")
        return 1
    with open(path, encoding="utf-8") as f:
        s = json.load(f)

    print("| 任务 | 数据集 | 测试集总量 | Accuracy | Precision | Recall | F1 |")
    print("|------|--------|-----------|----------|-----------|--------|-----|")
    accs = []
    for ab in ORDER:
        if ab not in s:
            continue
        d = s[ab]
        accs.append(d["accuracy"])
        print(f"| {ab} | {DS_MAP.get(ab, '-')} | {d['num_samples']:,} | "
              f"**{d['accuracy']:.4f}** | {d['precision']:.4f} | "
              f"{d['recall']:.4f} | {d['f1']:.4f} |")
    if accs:
        print(f"| **平均** | — | {sum(x['num_samples'] for x in s.values()):,} | "
              f"**{sum(accs) / len(accs):.4f}** | | | |")

    print()
    print("逐任务耗时与未知标签：")
    print()
    print("| 任务 | 样本数 | 未知标签预测 | 耗时 |")
    print("|------|-------|-------------|------|")
    for ab in ORDER:
        if ab not in s:
            continue
        d = s[ab]
        print(f"| {ab} | {d['num_samples']:,} | {d['num_unknown_predictions']} | "
              f"{d.get('elapsed_sec', 0):.0f}s |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
