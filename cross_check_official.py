#!/usr/bin/env python3
"""交叉验证: 本复现的 evaluate_batch.py 与官方 evaluation.py 的指标一致性。

官方 evaluation.py 在 TBD 等任务上会因 else 分支截断真值而 KeyError 崩溃
(见 REPRODUCTION.md 4.9), 且不支持样本数限制 (硬编码取前 1000 条),
因此无法直接跑全量对比。

本脚本的做法:
  1. 用 evaluate_batch.py 在指定任务上跑 N 条 (N <= 1000);
  2. 复刻官方 evaluation.py 的 td_evaluation() 归一化逻辑, 对**同一批预测**
     重新计算指标;
  3. 比较两者在"官方逻辑能存活"的前提下是否给出相同结论。

用法:
    python cross_check_official.py --task MTD --num_samples 200
    python cross_check_official.py --all --num_samples 200
    python cross_check_official.py --all --from_results results/full
"""
import argparse
import json
import os
import subprocess
import sys

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

BASE_MODEL = "models/chatglm2/chatglm2-6b"
PEFT_ROOT = "models/chatglm2/peft"

TASKS = {
    "MTD": ("datasets/ustc-tfc-2016/ustc-tfc-2016_detection_packet_test.json",
            "datasets/ustc-tfc-2016/ustc-tfc-2016_label.json",
            "ustc-tfc-2016-detection-packet/checkpoint-10000"),
    "BND": ("datasets/iscx-botnet-2014/iscx-botnet_detection_packet_test.json",
            "datasets/iscx-botnet-2014/iscx-botnet_label.json",
            "iscx-botnet-2014-detection-packet/checkpoint-5000"),
    "WAD": ("datasets/csic-2010/csic-2010_detection_packet_test.json",
            "datasets/csic-2010/csic-2010_label.json",
            "csic-2010-detection-packet/checkpoint-6000"),
    "AAD": ("datasets/dapt-2020/dapt-2020_detection_packet_test.json",
            "datasets/dapt-2020/dapt-2020_label.json",
            "dapt-2020-detection-packet/checkpoint-20000"),
    "EVD": ("datasets/iscx-vpn-2016/iscx-vpn-2016_detection_packet_test.json",
            "datasets/iscx-vpn-2016/iscx-vpn-2016_label.json",
            "iscx-vpn-2016-detection-packet/checkpoint-4000"),
    "TBD": ("datasets/iscx-tor-2016/iscx-tor-2016_detection_packet_test.json",
            "datasets/iscx-tor-2016/iscx-tor-2016_label.json",
            "iscx-tor-2016-detection-packet/checkpoint-10000"),
}


def official_normalize_pair(predict_response, target_response, label_dict):
    """复刻官方 evaluation.py 的 td_evaluation() 归一化逻辑。

    返回 (pred_label_id, true_label_id); 若官方逻辑会崩溃则抛 KeyError。
    """
    if "。" in predict_response and "。" in target_response:
        predict_response = predict_response[:-1]
        target_response = target_response[:-1]

    if " " not in predict_response:
        if predict_response not in label_dict.keys():
            pred = len(label_dict.keys())
        else:
            pred = label_dict[predict_response]
        true = label_dict[target_response]
    else:
        if predict_response.split(" ")[-1][:-1] not in label_dict.keys():
            pred = len(label_dict.keys())
        else:
            pred = label_dict[predict_response.split(" ")[-1][:-1]]
        # 官方 bug: 真值也被截掉最后一个字符
        true = label_dict[target_response.split(" ")[-1][:-1]]
    return pred, true


def check_one(task, num_samples, from_results=None):
    """对单个任务做交叉验证。

    from_results: 若给定目录，直接复用其中已有的 <TASK>.json（不重新推理）。
    """
    test_file, label_file, peft = TASKS[task]

    print("=" * 78)
    print(f"交叉验证 {task}  ({num_samples} 条)")
    print("=" * 78)

    if from_results:
        out_path = os.path.join(from_results, f"{task}.json")
        if not os.path.exists(out_path):
            print(f"  跳过: {out_path} 不存在")
            return None
        print(f"  复用已有结果: {out_path}")
    else:
        out_path = f"/tmp/crosscheck_{task}.json"
        # 1. 用本复现的 evaluate_batch.py 生成预测
        cmd = [
            sys.executable, "-u", "evaluate_batch.py",
            "--model_name", BASE_MODEL,
            "--test_file", test_file,
            "--label_file", label_file,
            "--ptuning_path", os.path.join(PEFT_ROOT, peft),
            "--num_samples", str(num_samples),
            "--output", out_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr[-1500:])
            return None

    with open(out_path, encoding="utf-8") as f:
        data = json.load(f)
    ours = data["metrics"]
    preds, targets = data["predictions"], data["targets"]
    actual_n = len(preds)

    with open(label_file, encoding="utf-8") as f:
        label_dict = json.load(f)

    # 2. 用官方逻辑重新归一化同一批预测
    y_pred, y_true = [], []
    crashed = None
    for p, t in zip(preds, targets):
        try:
            pi, ti = official_normalize_pair(p, t, label_dict)
        except KeyError as e:
            crashed = str(e)
            break
        y_pred.append(pi)
        y_true.append(ti)

    print(f"\n本复现 (evaluate_batch.py):  (实际样本 {actual_n})")
    print(f"  accuracy={ours['accuracy']:.4f}  precision={ours['precision']:.4f}  "
          f"recall={ours['recall']:.4f}  f1={ours['f1']:.4f}")

    if crashed:
        print(f"\n官方逻辑在本批数据上崩溃: KeyError({crashed})")
        print("  → 与 REPRODUCTION.md 4.9 描述一致 (官方 bug, 无法直接对比)")
        return {"task": task, "status": "official_crash", "detail": crashed,
                "ours": ours, "n": actual_n}

    o_acc = accuracy_score(y_true, y_pred)
    o_prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    o_rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    o_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"\n官方逻辑 (td_evaluation 复刻):")
    print(f"  accuracy={o_acc:.4f}  precision={o_prec:.4f}  "
          f"recall={o_rec:.4f}  f1={o_f1:.4f}")

    diffs = []
    for k, a, b in (("accuracy", ours["accuracy"], o_acc),
                    ("precision", ours["precision"], o_prec),
                    ("recall", ours["recall"], o_rec),
                    ("f1", ours["f1"], o_f1)):
        d = abs(a - b)
        if d > 1e-9:
            diffs.append(f"{k}: {a:.4f} vs {b:.4f} (Δ={d:.4f})")

    print()
    if diffs:
        print("⚠ 存在差异:")
        for d in diffs:
            print("   ", d)
        return {"task": task, "status": "differ", "diffs": diffs,
                "ours": ours, "official": {"accuracy": o_acc, "precision": o_prec,
                                           "recall": o_rec, "f1": o_f1},
                "n": actual_n}
    print("✓ 两套归一化逻辑在指标上完全一致")
    return {"task": task, "status": "match", "ours": ours, "n": actual_n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="MTD", choices=list(TASKS))
    ap.add_argument("--all", action="store_true", help="验证全部 6 个任务")
    ap.add_argument("--num_samples", type=int, default=200)
    ap.add_argument("--from_results", default=None,
                    help="复用已有结果目录（如 results/full），不重新推理")
    args = ap.parse_args()

    tasks = list(TASKS) if args.all else [args.task]
    outcomes = []
    for t in tasks:
        r = check_one(t, args.num_samples, args.from_results)
        if r is not None:
            outcomes.append(r)
        print()

    # 汇总
    print("=" * 78)
    print("交叉验证汇总")
    print("=" * 78)
    print(f"{'任务':<6} {'样本':>7} {'本复现 acc':>12} {'官方逻辑 acc':>14}  结论")
    print("-" * 78)
    n_match = n_crash = n_diff = 0
    for r in outcomes:
        acc = r["ours"]["accuracy"]
        if r["status"] == "match":
            print(f"{r['task']:<6} {r['n']:>7} {acc:>12.4f} {r['ours']['accuracy']:>14.4f}  ✓ 完全一致")
            n_match += 1
        elif r["status"] == "official_crash":
            print(f"{r['task']:<6} {r['n']:>7} {acc:>12.4f} {'崩溃':>14}  ⚠ 官方 bug")
            n_crash += 1
        else:
            print(f"{r['task']:<6} {r['n']:>7} {acc:>12.4f} {'有差异':>14}  ✗")
            n_diff += 1
    print("-" * 78)
    print(f"完全一致 {n_match} 个 / 官方逻辑崩溃 {n_crash} 个 / 存在差异 {n_diff} 个")
    return 1 if n_diff else 0


if __name__ == "__main__":
    sys.exit(main())
