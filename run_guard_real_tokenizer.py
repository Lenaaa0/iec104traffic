"""DSL V2 —— **真实分词器下的停止守卫验证**。

问题：M2 基准里 Replay 案例出现尾部噪声 ``\\n\\n请注意``，
说明 ``_LineGuard`` 没有在生成期截断。

本脚本用**真实 ChatGLM2 分词器**构造 token 序列，验证守卫判定。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer

from iec104_generation.event_plan_v2 import build_v2_stopping_criteria
from iec104_generation.trafficllm_backend import patch_chatglm_tokenizer

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"


def main() -> int:
    """验证守卫。"""
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH), trust_remote_code=True
    )
    patch_chatglm_tokenizer(type(tokenizer))

    prompt_len = 10
    criteria = build_v2_stopping_criteria(tokenizer, prompt_len=prompt_len)
    terminator, line_guard, segment_guard = criteria

    samples = [
        "EVENT|MEASURE|IN|IOA=10041|REC_ID=HIST-10041-01|ROUNDS=3",
        "EVENT|MEASURE|IN|IOA=10041|REC_ID=HIST-10041-01|ROUNDS=3\n",
        "EVENT|MEASURE|IN|IOA=10041|REC_ID=HIST-10041-01|ROUNDS=3\n\n",
        "EVENT|MEASURE|IN|IOA=10041|REC_ID=HIST-10041-01|ROUNDS=3\n请",
    ]
    for sample in samples:
        ids = tokenizer.encode(sample, add_special_tokens=False)
        input_ids = torch.tensor(
            [[0] * prompt_len + ids], dtype=torch.long
        )
        t = bool(terminator(input_ids, None)[0])
        lg = bool(line_guard(input_ids, None)[0])
        sg = bool(segment_guard(input_ids, None)[0])
        print(
            f"sample={sample!r}\n"
            f"    ids_tail={ids[-4:]}\n"
            f"    decoded_tail={tokenizer.decode(ids[-4:])!r}\n"
            f"    terminator={t} line_guard={lg} segment_guard={sg}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
