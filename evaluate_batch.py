#!/usr/bin/env python3
"""TrafficLLM 批量评估：在测试集上计算准确率/精确率/召回率/F1。

用法:
    python evaluate_batch.py \
        --model_name models/chatglm2/chatglm2-6b \
        --test_file datasets/ustc-tfc-2016/ustc-tfc-2016_detection_packet_test.json \
        --label_file datasets/ustc-tfc-2016/ustc-tfc-2016_label.json \
        --ptuning_path models/chatglm2/peft/ustc-tfc-2016-detection-packet/checkpoint-10000/ \
        --num_samples 100
"""
import argparse
import json
import os
import sys
import time

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, required=True, help="基础模型路径")
    p.add_argument("--test_file", type=str, required=True, help="测试集 (JSONL)")
    p.add_argument("--label_file", type=str, required=True, help="标签映射 (JSON)")
    p.add_argument("--ptuning_path", type=str, default=None, help="PEFT checkpoint 路径")
    p.add_argument("--traffic_task", type=str, default="detection",
                   choices=["detection", "generation"])
    p.add_argument("--num_samples", type=int, default=100, help="评估样本数")
    p.add_argument("--max_new_tokens", type=int, default=32, help="生成 token 上限")
    p.add_argument("--top_p", type=float, default=0.85)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--output", type=str, default=None, help="结果保存路径 (JSON)")
    return p.parse_args()


def load_model(model_name, ptuning_path):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    config = AutoConfig.from_pretrained(
        model_name, trust_remote_code=True, pre_seq_len=128
    )
    model = AutoModel.from_pretrained(
        model_name, config=config, trust_remote_code=True
    )

    if ptuning_path is not None:
        prefix_state_dict = torch.load(
            os.path.join(ptuning_path, "pytorch_model.bin"), map_location="cpu"
        )
        new_prefix_state_dict = {}
        for k, v in prefix_state_dict.items():
            if k.startswith("transformer.prefix_encoder."):
                new_prefix_state_dict[k[len("transformer.prefix_encoder."):]] = v
        model.transformer.prefix_encoder.load_state_dict(new_prefix_state_dict)
        model = model.half().cuda()
        model.transformer.prefix_encoder.float()
    else:
        model = model.half().cuda()

    return tokenizer, model.eval()


def read_test_set(test_file, num_samples):
    prompts, targets = [], []
    with open(test_file, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(obj["instruction"])
            targets.append(obj["output"])
            if len(prompts) >= num_samples:
                break
    return prompts, targets


def normalize(response):
    """从生成文本中提取标签（与原版 evaluation.py 逻辑一致）。"""
    response = response.strip()
    if response.endswith("。"):
        response = response[:-1]
    if " " in response:
        response = response.split(" ")[-1][:-1]
    return response


def evaluate_detection(preds, targets, label_dict):
    y_true, y_pred = [], []
    unknown = 0
    for p, t in zip(preds, targets):
        pn = normalize(p)
        tn = normalize(t)
        if pn not in label_dict:
            y_pred.append(len(label_dict))
            unknown += 1
        else:
            y_pred.append(label_dict[pn])
        y_true.append(label_dict.get(tn, -1))

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    rep = classification_report(y_true, y_pred, zero_division=0)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "num_samples": len(y_true),
        "num_unknown_predictions": unknown,
        "confusion_matrix": cm.tolist(),
        "classification_report": rep,
    }


def main():
    args = get_args()

    with open(args.test_file, "r", encoding="utf-8") as fin:
        test_set = fin.readlines()
    test_set = test_set[: args.num_samples]

    prompts, targets = read_test_set(args.test_file, args.num_samples)
    print(f"加载模型: {args.model_name}", flush=True)
    tokenizer, model = load_model(args.model_name, args.ptuning_path)

    preds = []
    t0 = time.time()
    for prompt in tqdm(prompts, desc="生成"):
        if args.traffic_task == "detection":
            response, _ = model.chat(
                tokenizer, prompt, history=[],
                top_p=args.top_p, temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            response, _ = model.chat(
                tokenizer, prompt, history=[], max_new_tokens=args.max_new_tokens
            )
        preds.append(response)

    elapsed = time.time() - t0
    print(f"\n推理完成: {len(preds)} 条, 耗时 {elapsed:.1f}s "
          f"({elapsed/max(len(preds),1):.2f}s/条)")

    if args.traffic_task == "detection":
        with open(args.label_file, "r", encoding="utf-8") as fin:
            label_dict = json.load(fin)
        res = evaluate_detection(preds, targets, label_dict)
        print(f"\n{'='*60}")
        print(f"accuracy:  {res['accuracy']:.4f}")
        print(f"precision: {res['precision']:.4f}")
        print(f"recall:    {res['recall']:.4f}")
        print(f"f1:        {res['f1']:.4f}")
        print(f"未知标签预测: {res['num_unknown_predictions']}/{res['num_samples']}")
        print(f"\n分类报告:\n{res['classification_report']}")
        print("混淆矩阵:")
        for row in res["confusion_matrix"]:
            print("  ", row)
    else:
        res = {"predictions": preds, "num_samples": len(preds)}

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fout:
            json.dump({"metrics": res, "predictions": preds, "targets": targets},
                      fout, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到 {args.output}")


if __name__ == "__main__":
    main()
