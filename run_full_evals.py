#!/usr/bin/env python3
"""TrafficLLM 全量评估：在完整测试集上计算各下游任务的指标。

与 run_all_evals.py 的区别: 本脚本默认跑**整个测试集** (而非前 N 条),
用于得到可与论文对比的最终指标。

用法:
    python run_full_evals.py                     # 全部 6 个任务, 全量
    python run_full_evals.py --tasks MTD,WAD     # 指定任务
    python run_full_evals.py --max-samples 1000  # 限制每任务上限 (冒烟测试)
"""
import argparse
import json
import os
import subprocess
import sys
import time

BASE_MODEL = "models/chatglm2/chatglm2-6b"
PEFT_ROOT = "models/chatglm2/peft"
RESULTS_DIR = "results"

# (任务缩写, 任务名, 测试集, 标签文件, PEFT checkpoint 目录)
TASKS = [
    ("MTD", "Malware Traffic Detection",
     "datasets/ustc-tfc-2016/ustc-tfc-2016_detection_packet_test.json",
     "datasets/ustc-tfc-2016/ustc-tfc-2016_label.json",
     "ustc-tfc-2016-detection-packet/checkpoint-10000"),
    ("BND", "Botnet Detection",
     "datasets/iscx-botnet-2014/iscx-botnet_detection_packet_test.json",
     "datasets/iscx-botnet-2014/iscx-botnet_label.json",
     "iscx-botnet-2014-detection-packet/checkpoint-5000"),
    ("WAD", "Web Attack Detection",
     "datasets/csic-2010/csic-2010_detection_packet_test.json",
     "datasets/csic-2010/csic-2010_label.json",
     "csic-2010-detection-packet/checkpoint-6000"),
    ("AAD", "APT Attack Detection",
     "datasets/dapt-2020/dapt-2020_detection_packet_test.json",
     "datasets/dapt-2020/dapt-2020_label.json",
     "dapt-2020-detection-packet/checkpoint-20000"),
    ("EVD", "Encrypted VPN Detection",
     "datasets/iscx-vpn-2016/iscx-vpn-2016_detection_packet_test.json",
     "datasets/iscx-vpn-2016/iscx-vpn-2016_label.json",
     "iscx-vpn-2016-detection-packet/checkpoint-4000"),
    ("TBD", "Tor Behavior Detection",
     "datasets/iscx-tor-2016/iscx-tor-2016_detection_packet_test.json",
     "datasets/iscx-tor-2016/iscx-tor-2016_label.json",
     "iscx-tor-2016-detection-packet/checkpoint-10000"),
]


def count_lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default=None,
                    help="逗号分隔的任务缩写，如 MTD,BND")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="每任务样本上限, 0 = 不限 (跑全量)")
    ap.add_argument("--out-dir", default=os.path.join(RESULTS_DIR, "full"),
                    help="结果输出目录")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    selected = TASKS
    if args.tasks:
        wanted = {t.strip().upper() for t in args.tasks.split(",")}
        selected = [t for t in TASKS if t[0] in wanted]

    summary = {}
    print("=" * 84)
    print("TrafficLLM 全量评估")
    print("=" * 84)

    for abbr, name, test_file, label_file, peft in selected:
        total = count_lines(test_file)
        n = args.max_samples if args.max_samples > 0 else total
        out_path = os.path.join(args.out_dir, f"{abbr}.json")
        cmd = [
            sys.executable, "-u", "evaluate_batch.py",
            "--model_name", BASE_MODEL,
            "--test_file", test_file,
            "--label_file", label_file,
            "--ptuning_path", os.path.join(PEFT_ROOT, peft),
            "--num_samples", str(n),
            "--output", out_path,
        ]
        print(f"\n>>> {abbr}  {name}  ({n}/{total} 条)")
        t0 = time.time()
        # 实时输出子进程日志, 让长任务可观测
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"    失败: {proc.stderr[-600:]}")
            continue
        # 透传子进程的推理进度行 (tqdm 输出在 stderr)
        tail = [ln for ln in proc.stderr.splitlines()
                if "生成" in ln or "推理完成" in ln or "accuracy" in ln]
        for ln in tail[-4:]:
            print(f"    {ln.strip()}")
        with open(out_path, encoding="utf-8") as f:
            data = json.load(f)
        m = data["metrics"]
        summary[abbr] = {
            "task": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "num_samples": m["num_samples"],
            "num_testset_total": total,
            "num_unknown_predictions": m["num_unknown_predictions"],
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"    accuracy={m['accuracy']:.4f}  precision={m['precision']:.4f}  "
              f"recall={m['recall']:.4f}  f1={m['f1']:.4f}  "
              f"({summary[abbr]['elapsed_sec']}s)")

    print("\n" + "=" * 84)
    print("全量评估汇总")
    print("=" * 84)
    ds_map = {
        "MTD": "USTC TFC 2016", "BND": "ISCX Botnet 2014",
        "WAD": "CSIC 2010", "AAD": "DAPT 2020",
        "EVD": "ISCX VPN 2016", "TBD": "ISCX Tor 2016",
    }
    print(f"{'任务':<6} {'数据集':<16} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'样本':>7}")
    print("-" * 84)
    for abbr, *_ in selected:
        if abbr not in summary:
            continue
        s = summary[abbr]
        print(f"{abbr:<6} {ds_map.get(abbr, '-'):<16} {s['accuracy']:>8.4f} "
              f"{s['precision']:>8.4f} {s['recall']:>8.4f} {s['f1']:>8.4f} "
              f"{s['num_samples']:>7}")
    if summary:
        avg = sum(s["accuracy"] for s in summary.values()) / len(summary)
        print("-" * 84)
        print(f"{'平均':<6} {'':<16} {avg:>8.4f}")

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n汇总已保存到 {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
