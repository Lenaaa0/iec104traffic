#!/usr/bin/env python3
"""校验官方两条 prompt 构造路径的一致性。

官方仓库有两条不同的 prompt 构造路径，混用会导致 prompt 重复、输出退化：

  evaluation.py  -> 直接使用测试集原始 instruction（已含训练期 preprompt）
  inference.py   -> preprompt() 再拼一次任务 preprompt

本脚本打印每个任务上两条路径的实际差异，并断言 evaluation 路径下
数据集 instruction 已包含官方 preprompt（除 AAD 官方自身不一致外）。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference_dual_stage import PREPROMPTS, prompt_processing  # noqa: E402

TASKS = [
    ("MTD", "datasets/ustc-tfc-2016/ustc-tfc-2016_detection_packet_test.json"),
    ("BND", "datasets/iscx-botnet-2014/iscx-botnet_detection_packet_test.json"),
    ("WAD", "datasets/csic-2010/csic-2010_detection_packet_test.json"),
    ("AAD", "datasets/dapt-2020/dapt-2020_detection_packet_test.json"),
    ("EVD", "datasets/iscx-vpn-2016/iscx-vpn-2016_detection_packet_test.json"),
    ("TBD", "datasets/iscx-tor-2016/iscx-tor-2016_detection_packet_test.json"),
]


def check(abbr, test_file):
    with open(test_file, encoding="utf-8") as f:
        obj = json.loads(f.readline())
    instr = obj["instruction"]
    pre = PREPROMPTS[abbr]

    has_pre = instr.startswith(pre)
    # 复现官方 inference.py 的拼装结果
    traffic_data = prompt_processing(instr)[1]
    if abbr == "AAD":
        rebuilt = pre + traffic_data.split("<packet>:")[1]
    else:
        rebuilt = pre + traffic_data
    same = rebuilt == instr

    status = "OK" if has_pre else "MISMATCH"
    print(f"[{status:8}] {abbr}: dataset_instruction 含官方 preprompt = {has_pre}; "
          f"inference.py 路径重拼后 == 原始 = {same}")
    if not has_pre:
        print(f"           原始 instruction 前 130 字符: {instr[:130]!r}")
    return has_pre, same


def main():
    print("=" * 78)
    print("官方 prompt 构造路径一致性校验")
    print("=" *78)
    results = {}
    for abbr, path in TASKS:
        results[abbr] = check(abbr, path)

    print("\n结论:")
    for abbr, (has_pre, same) in results.items():
        if abbr == "AAD":
            print(f"  - {abbr}: 官方 preprompt 与数据集模板不一致（官方自身问题），"
                  f"评估路径直接用原始 instruction 不受影响")
        else:
            assert has_pre, f"{abbr}: 数据集 instruction 未包含 preprompt，评估路径会失配"
    print("  - evaluation.py 路径（直接用原始 instruction）适用于全部 6 个任务")
    print("  - inference.py 路径（再拼 preprompt）只适用于未含 preprompt 的原始流量数据")


if __name__ == "__main__":
    main()
