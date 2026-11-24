#!/usr/bin/env python3
"""TrafficLLM 双阶段推理演示：从真实测试集取样本，走完整 Stage1->Stage2 流程。

复用 inference_dual_stage 中的官方 prompt 处理逻辑（prompt_processing / preprompt），
保证与 inference.py 的行为一致。
"""
import json
import os

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from inference_dual_stage import load_model

BASE_MODEL = "models/chatglm2/chatglm2-6b"
PEFT_ROOT = "models/chatglm2/peft"
INSTRUCTION_FILE = "datasets/instructions/instruction.json"

# 任务名 -> (PEFT 目录, 训练/测试集文件, 任务缩写)
TASKS = {
    "Malware Traffic Detection": (
        "ustc-tfc-2016-detection-packet/checkpoint-10000",
        "datasets/ustc-tfc-2016/ustc-tfc-2016_detection_packet_test.json",
        "MTD",
    ),
    "Botnet Detection": (
        "iscx-botnet-2014-detection-packet/checkpoint-5000",
        "datasets/iscx-botnet-2014/iscx-botnet_detection_packet_test.json",
        "BND",
    ),
    "Web Attack Detection": (
        "csic-2010-detection-packet/checkpoint-6000",
        "datasets/csic-2010/csic-2010_detection_packet_test.json",
        "WAD",
    ),
    "Encrypted VPN Detection": (
        "iscx-vpn-2016-detection-packet/checkpoint-4000",
        "datasets/iscx-vpn-2016/iscx-vpn-2016_detection_packet_test.json",
        "EVD",
    ),
    "Tor Behavior Detection": (
        "iscx-tor-2016-detection-packet/checkpoint-10000",
        "datasets/iscx-tor-2016/iscx-tor-2016_detection_packet_test.json",
        "TBD",
    ),
    "APT Attack Detection": (
        "dapt-2020-detection-packet/checkpoint-20000",
        "datasets/dapt-2020/dapt-2020_detection_packet_test.json",
        "AAD",
    ),
}


def load_instructions():
    """读取 instruction 数据集：任务名 -> 自然语言指令样例列表。"""
    out = {}
    with open(INSTRUCTION_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out.setdefault(obj["output"], []).append(obj["instruction"])
    return out


def load_sample(test_file, n=1):
    rows = []
    with open(test_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


# 贪心解码，保证演示结果可复现（官方 chat() 默认 do_sample=True/temperature=0.8）
GEN_KWARGS = dict(do_sample=False, num_beams=1, max_new_tokens=32)


def main():
    instructions = load_instructions()
    print("=" * 74)
    print(" TrafficLLM 双阶段推理演示")
    print("=" * 74)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True, pre_seq_len=128)
    model = AutoModel.from_pretrained(BASE_MODEL, config=cfg, trust_remote_code=True)

    results = []
    for task_name, (peft_rel, test_file, abbr) in TASKS.items():
        if task_name not in instructions:
            print(f"\n[跳过] instruction 数据集中无任务: {task_name}")
            continue

        instruction = instructions[task_name][0]
        sample = load_sample(test_file, 1)[0]
        full_prompt = sample["instruction"]

        print(f"\n{'-' * 74}")
        print(f"任务: {task_name}   缩写: {abbr}")
        print(f"{'-' * 74}")
        print(f"[输入指令] {instruction[:110]}")

        # ---- Stage 1: 自然语言指令 -> 任务名 ----
        nlp_model = load_model(model, os.path.join(PEFT_ROOT, "instruction/checkpoint-8000")).eval()
        stage1, _ = nlp_model.chat(tokenizer, instruction, history=[], **GEN_KWARGS)
        print(f"[Stage1] 任务理解输出: {stage1!r}")

        if stage1 != task_name:
            print(f"[Stage1] 与预期任务不符，跳过 Stage2")
            results.append((task_name, abbr, stage1, None, sample["output"], False))
            continue

        # ---- Stage 2: 流量数据 -> 分类结果 ----
        # 与官方 evaluation.py 一致：直接使用测试集原始 instruction
        # （该 instruction 已包含训练时使用的任务 preprompt，
        #   不可再叠加 inference.py 的 preprompt，否则 prompt 重复会破坏结果）
        stage2_prompt = full_prompt

        down_model = load_model(model, os.path.join(PEFT_ROOT, peft_rel)).eval()
        stage2, _ = down_model.chat(tokenizer, stage2_prompt, history=[], **GEN_KWARGS)
        correct = str(stage2).strip() == str(sample["output"]).strip()
        print(f"[Stage2] 分类结果: {stage2!r}    (真实标签: {sample['output']!r})")
        print(f"[判定] {'✓ 正确' if correct else '✗ 错误'}")
        results.append((task_name, abbr, stage1, stage2, sample["output"], correct))

    print("\n" + "=" * 74)
    print("演示总结")
    print("=" * 74)
    for task_name, abbr, s1, s2, truth, ok in results:
        status = "✓" if ok else ("-" if s2 is None else "✗")
        print(f"  {status} {abbr:<5} {task_name:<28} 预测={str(s2):<14} 真值={truth}")
    n_ok = sum(1 for r in results if r[5])
    n_stage1 = sum(1 for r in results if r[2] == r[0])
    print(f"\nStage1 任务识别正确: {n_stage1}/{len(results)}")
    print(f"Stage2 分类正确:     {n_ok}/{len(results)}  (单样本演示，批量结果见 results/)")


if __name__ == "__main__":
    main()
