"""DSL V2 —— **停止守卫调试**（不加载模型）。

验证 ``_LineGuard`` 是否会在生成尾部出现非 EVENT 文本时触发。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch

from iec104_generation.event_plan_v2 import build_v2_stopping_criteria


class _Tok:
    """最小分词器替身。"""

    def decode(self, ids, skip_special_tokens=True, errors="ignore"):
        """把 token id 解码成文本（0 = 空）。"""
        return "".join(chr(i) if i > 0 else "" for i in ids)


def _ids(text: str) -> list:
    """文本 → token id 列表（每字符一个 id）。"""
    return [ord(c) for c in text]


def main() -> int:
    """跑守卫调试。"""
    tok = _Tok()
    prompt_len = 10
    criteria = build_v2_stopping_criteria(tok, prompt_len=prompt_len)
    terminator, line_guard, segment_guard = criteria

    samples = [
        "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3",
        "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3\n",
        "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3\n\n",
        "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3\n请",
        "EVENT|MEASURE|IN|IOA=30021|REC_ID=HIST-30021-01|ROUNDS=3\n请注",
    ]
    for sample in samples:
        input_ids = torch.tensor(
            [[0] * prompt_len + _ids(sample)], dtype=torch.long
        )
        t = bool(terminator(input_ids, None)[0])
        l = bool(line_guard(input_ids, None)[0])
        s = bool(segment_guard(input_ids, None)[0])
        print(
            f"sample={sample!r}\n"
            f"    terminator={t} line_guard={l} segment_guard={s}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
