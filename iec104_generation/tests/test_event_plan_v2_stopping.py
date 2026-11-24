"""DSL V2 停止条件的行为测试（用**构造的 token 序列**，不加载模型）。

验证三个停止条件：

1. **终止标记停止** —— 生成文本出现 ``END`` 即停止；
2. **行首守卫** —— 模型开始写非 EVENT 行时停止；
3. **段级合法性守卫** —— 退化行（仍以 ``EVENT`` 开头）被截断。

.. important::
   这些测试**不加载模型** —— 它们直接构造 ``input_ids`` 并调用
   ``StoppingCriteria``，因此可以在无 GPU 的环境中执行。
"""

from __future__ import annotations

import pytest
import torch

from iec104_generation.event_plan_v2 import build_v2_stopping_criteria


class _FakeTokenizer:
    """把 token id 直接映射成字符的假分词器。"""

    def decode(self, ids, skip_special_tokens=True, errors="ignore"):
        """把 token id 列表解码成文本。

        每个 id 映射到一个固定字符串；id >= 1000 视为「多字符 token」。
        """
        chunks = []
        for token_id in ids:
            if token_id >= 1000:
                chunks.append(_MULTI_TOKEN_MAP.get(token_id, ""))
            else:
                chunks.append(chr(token_id))
        return "".join(chunks)


#: id → 文本 的映射（模拟多字符 token）。
_MULTI_TOKEN_MAP = {
    1000: "\n",
    1001: "END",
    1002: "MEASURE",
    1003: "COMMAND",
    1004: "INTERROGATE",
    1005: "IN",
    1006: "OUT",
    1007: "EVENT",
    1008: "IOA",
    1009: "VALUE",
    1010: "TARGET_VALUE",
    1011: "REC_ID",
    1012: "ROUNDS",
    1013: "|",
    1014: "=",
    1015: "10001",
    1016: "230.5",
    1017: "ME",
    1018: "I",
    1019: "O",
    1020: "MEAS",
    1021: "ACTION",
    1022: "REC",
    1023: "30021",
    1024: "3",
}


def _ids(text_chunks):
    """把文本块序列转成 token id 列表。

    列表元素可以是字符串（自动查表或按字符编码），也可以是整数（直接作为
    token id 使用，用于精确构造换行 / END 等 token）。
    """
    reverse = {v: k for k, v in _MULTI_TOKEN_MAP.items()}
    result = []
    for chunk in text_chunks:
        if isinstance(chunk, int):
            result.append(chunk)
        elif chunk in reverse:
            result.append(reverse[chunk])
        else:
            result.extend(ord(ch) for ch in chunk)
    return result


def _make_input(prompt_len: int, generated_ids):
    """构造 ``input_ids``（prompt 部分用 0 填充）。"""
    return torch.tensor([[0] * prompt_len + list(generated_ids)], dtype=torch.long)


@pytest.fixture()
def criteria():
    """三个停止条件（顺序：终止标记、行首守卫、段级守卫）。"""
    return build_v2_stopping_criteria(
        tokenizer=_FakeTokenizer(), prompt_len=4
    )


class TestTerminatorGuard:
    """终止标记停止。"""

    def test_stops_on_end_token(self, criteria) -> None:
        input_ids = _make_input(4, _ids(["EVENT", "|", "MEASURE", 1000, "END"]))
        assert bool(criteria[0](input_ids, None)[0]) is True

    def test_does_not_stop_without_end(self, criteria) -> None:
        input_ids = _make_input(4, _ids(["EVENT", "|", "MEASURE"]))
        assert bool(criteria[0](input_ids, None)[0]) is False

    def test_ignores_prompt_content(self, criteria) -> None:
        """Prompt 的 few-shot 里本来就有 END —— 不能因此误停。"""
        # prompt 部分是 4 个 0（不是 END），生成部分没有 END
        input_ids = _make_input(4, _ids(["EVENT", "|", "MEASURE"]))
        assert bool(criteria[0](input_ids, None)[0]) is False


class TestLineGuard:
    """行首守卫。"""

    def test_stops_on_non_event_line(self, criteria) -> None:
        input_ids = _make_input(
            4, _ids(["EVENT", "|", "MEASURE", 1000, "**数据事件**"])
        )
        assert bool(criteria[1](input_ids, None)[0]) is True

    def test_does_not_stop_on_event_line(self, criteria) -> None:
        input_ids = _make_input(
            4, _ids(["EVENT", "|", "MEASURE", 1000, "EVENT", "|", "COMMAND"])
        )
        assert bool(criteria[1](input_ids, None)[0]) is False

    def test_tolerates_partial_event_prefix(self, criteria) -> None:
        """模型正在逐 token 写出 EVENT 时不能误停。"""
        input_ids = _make_input(4, _ids(["E", "V", "E", "N"]))
        assert bool(criteria[1](input_ids, None)[0]) is False

    def test_does_not_stop_before_first_event(self, criteria) -> None:
        input_ids = _make_input(4, _ids(["根据您提供"]))
        assert bool(criteria[1](input_ids, None)[0]) is False


class TestSegmentGuard:
    """段级合法性守卫。"""

    def test_stops_on_invalid_action(self, criteria) -> None:
        """``EVENT|ACTION|IN|...`` 是退化行。"""
        input_ids = _make_input(
            4, _ids(["EVENT", "|", "ACTION", "|", "IN"])
        )
        assert bool(criteria[2](input_ids, None)[0]) is True

    def test_stops_on_invalid_direction(self, criteria) -> None:
        input_ids = _make_input(
            4, _ids(["EVENT", "|", "MEASURE", "|", "SIDEWAYS"])
        )
        assert bool(criteria[2](input_ids, None)[0]) is True

    def test_stops_on_unknown_key(self, criteria) -> None:
        input_ids = _make_input(
            4, _ids(["EVENT", "|", "MEASURE", "|", "IN", "|", "FOO=1"])
        )
        assert bool(criteria[2](input_ids, None)[0]) is True

    def test_stops_on_segment_without_equals(self, criteria) -> None:
        """``EVENT|MEASURE|IN|IOA=10043|REC|IOA=100043`` 是退化行。"""
        input_ids = _make_input(
            4,
            _ids(
                [
                    "EVENT", "|", "MEASURE", "|", "IN", "|", "IOA", "=", "10043",
                    "|", "REC", "|", "IOA", "=", "100043",
                ]
            ),
        )
        assert bool(criteria[2](input_ids, None)[0]) is True

    def test_tolerates_partial_action(self, criteria) -> None:
        """``EVENT|ME`` 还在写动作 —— 不能误停。"""
        input_ids = _make_input(4, _ids(["EVENT", "|", "ME"]))
        assert bool(criteria[2](input_ids, None)[0]) is False

    def test_tolerates_partial_direction(self, criteria) -> None:
        input_ids = _make_input(4, _ids(["EVENT", "|", "MEASURE", "|", "I"]))
        assert bool(criteria[2](input_ids, None)[0]) is False

    def test_tolerates_partial_key(self, criteria) -> None:
        """``...|IO`` 还在写键名 —— 不能误停。"""
        input_ids = _make_input(
            4, _ids(["EVENT", "|", "MEASURE", "|", "IN", "|", "IO"])
        )
        assert bool(criteria[2](input_ids, None)[0]) is False

    def test_accepts_valid_line(self, criteria) -> None:
        input_ids = _make_input(
            4,
            _ids(
                [
                    "EVENT", "|", "MEASURE", "|", "IN", "|", "IOA", "=", "10001",
                    "|", "VALUE", "=", "230.5",
                ]
            ),
        )
        assert bool(criteria[2](input_ids, None)[0]) is False

    def test_accepts_valid_replay_line(self, criteria) -> None:
        input_ids = _make_input(
            4,
            _ids(
                [
                    "EVENT", "|", "MEASURE", "|", "IN", "|", "IOA", "=", "30021",
                    "|", "REC_ID", "=", "HIST-30021-01", "|", "ROUNDS", "=", "3",
                ]
            ),
        )
        assert bool(criteria[2](input_ids, None)[0]) is False

    def test_ignores_non_event_lines(self, criteria) -> None:
        """非 EVENT 行由行首守卫负责。"""
        input_ids = _make_input(4, _ids(["根据您提供"]))
        assert bool(criteria[2](input_ids, None)[0]) is False
