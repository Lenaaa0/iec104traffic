#!/usr/bin/env python3
"""MTG (Malware Traffic Generation) 双阶段推理验证。

生成任务与检测任务的差异:
  * Stage1 输出的任务名 -> "Malware Traffic Generation" -> MTG
  * Stage2 需要**两个** PEFT: 先用 header checkpoint 生成包头, 再用 payload
    checkpoint 生成载荷, 两者拼接成完整的合成数据包。

本脚本验证:
  1. Stage1 能否从自然语言指令识别出生成任务
  2. 两个 PEFT 是否可正常加载并生成合法的 header / payload

用法:
    python eval_generation_mtg.py
    python eval_generation_mtg.py --config tutorials/config.json
"""
import argparse
import json
import os
import re
import sys

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))

# 官方 tutorials/config.json 里 MTG 映射为 [header_ckpt, payload_ckpt]
MTG_PEPTS = [
    "ustc-tfc-2016-generation-packet-header/checkpoint-10000/",
    "ustc-tfc-2016-generation-packet-payload/checkpoint-10000/",
]

# 生成任务的自然语言指令 (对应官方 instruction 数据集中 MTG 类指令的语义)
MTG_INSTRUCTIONS = [
    "Generate a malicious traffic packet for malware traffic analysis",
    "I need to synthesize a malware traffic packet to study its behavior",
    "Please create a synthetic malicious traffic packet with header and payload",
]


def load_model(model, ptuning_path):
    """加载 prefix-tuning (PEFT) 权重 (与官方 inference.py 一致)。"""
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
    return model


def parse_header(header_text):
    """把模型生成的 header 文本解析成 dict。"""
    text = header_text.strip()
    # 官方 generation() 会把单引号换成双引号后 json.loads
    text = text.replace("'", '"')
    # 去掉可能的 markdown 代码块
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None, text
    try:
        return json.loads(text[start:end + 1]), text
    except json.JSONDecodeError:
        return None, text


def is_hex(payload):
    """校验 payload 是否是合法十六进制串。

    官方 generation() 用 `xxd -r -p` 把 hex 反解为二进制, 因此要求纯十六进制字符。
    长度奇数时 xxd 会丢弃末尾半字节 (官方用 os.system 调用, 不会中断流程),
    故这里只校验字符合法性, 奇偶性单独报告。
    """
    p = payload.strip()
    if not p:
        return False
    # 允许模型在十六进制前后附加说明文字, 取最长的连续十六进制段
    cands = [p] + re.findall(r"[0-9a-fA-F]{16,}", p)
    return any(all(c in "0123456789abcdefABCDEF" for c in c) for c in cands)


def hex_even_length(payload):
    """payload 是否为偶数长度 (xxd -r -p 可无损还原)。"""
    p = payload.strip()
    m = re.findall(r"[0-9a-fA-F]{16,}", p)
    cand = max(m, key=len) if m else p
    return len(cand) % 2 == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "tutorials", "config.json"))
    ap.add_argument("--instruction", default=None, help="自定义自然语言指令")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)

    base = config["model_path"]
    if not os.path.isabs(base):
        base = os.path.normpath(os.path.join(os.path.dirname(
            os.path.abspath(args.config)), base))
    peft_root = config["peft_path"]
    if not os.path.isabs(peft_root):
        peft_root = os.path.normpath(os.path.join(os.path.dirname(
            os.path.abspath(args.config)), peft_root))

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(base, trust_remote_code=True, pre_seq_len=128)
    model = AutoModel.from_pretrained(base, config=model_config, trust_remote_code=True)

    instructions = [args.instruction] if args.instruction else MTG_INSTRUCTIONS

    print("=" * 78)
    print("MTG (Malware Traffic Generation) 生成任务验证")
    print("=" * 78)

    # 官方 tutorials/config.json 里 NLP 指向 "instruction-new/", 而本仓库发布的是
    # "instruction/"。两者是同一份 Stage1 指令 PEFT, 这里做回退映射。
    nlp_rel = config["peft_set"]["NLP"]
    nlp_ckpt = os.path.join(peft_root, nlp_rel)
    if not os.path.exists(os.path.join(nlp_ckpt, "pytorch_model.bin")):
        fallback = os.path.join(peft_root, "instruction", "checkpoint-8000")
        if os.path.exists(os.path.join(fallback, "pytorch_model.bin")):
            print(f"[提示] {nlp_rel} 不存在, 回退到 instruction/checkpoint-8000/")
            nlp_ckpt = fallback

    stage1_hits = 0
    header_ok = 0
    payload_ok = 0
    total = 0

    for instruction in instructions:
        total += 1
        print(f"\n{'=' * 78}")
        print(f"[输入指令] {instruction}")

        # ---- Stage 1: 指令理解 ----
        model_nlp = load_model(model, nlp_ckpt).eval()
        response, _ = model_nlp.chat(tokenizer, instruction, history=[])
        print(f"[Stage1] 任务理解输出: {response!r}")

        task = config["tasks"].get(response)
        if task != "MTG":
            print(f"[跳过] Stage1 未识别为 MTG (得到 {response!r})")
            continue
        stage1_hits += 1

        # ---- Stage 2: 双 PEFT 生成 header + payload ----
        header_ckpt = os.path.join(peft_root, MTG_PEPTS[0])
        payload_ckpt = os.path.join(peft_root, MTG_PEPTS[1])

        model_hdr = load_model(model, header_ckpt).eval()
        header_text, _ = model_hdr.chat(tokenizer, instruction, history=[])
        print(f"[Stage2-header] 原始输出: {header_text[:200]!r}")
        hdr, _ = parse_header(header_text)
        if hdr:
            header_ok += 1
            print(f"[Stage2-header] 解析成功, 字段: {sorted(hdr.keys())}")
        else:
            print("[Stage2-header] 解析失败 (非合法 JSON)")

        model_pl = load_model(model, payload_ckpt).eval()
        payload_text, _ = model_pl.chat(tokenizer, instruction, history=[])
        print(f"[Stage2-payload] 原始输出: {payload_text[:200]!r}")
        if is_hex(payload_text):
            payload_ok += 1
            even = hex_even_length(payload_text)
            print(f"[Stage2-payload] 合法十六进制, 长度 {len(payload_text.strip())}"
                  f"{'' if even else ' (奇数长度, xxd 会丢弃末位半字节)'}")
        else:
            print("[Stage2-payload] 非合法十六进制载荷")

    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(f"  Stage1 识别为 MTG: {stage1_hits}/{total}")
    print(f"  header 解析成功:   {header_ok}/{total}")
    print(f"  payload 合法十六进制: {payload_ok}/{total}")
    if stage1_hits == total and header_ok == total and payload_ok == total:
        print("\nMTG 生成任务双 PEFT 链路验证通过 ✓")
        return 0
    print("\nMTG 生成任务存在未通过项 (见上)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
