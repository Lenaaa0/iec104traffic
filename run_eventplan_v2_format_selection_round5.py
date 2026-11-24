"""DSL V2 第五轮（收敛）实验 —— 验证最终候选协议设计。

第四轮（``typed_wide_input``）实测突破：

* Token 截断率 60% → **10%**
* 字符重复退化率 50% → **0%**
* FDI 数值准确率 0% → **100%**

剩余失败模式（已逐例归因）：

===  ==================  =======================================================
FM   现象                本轮对策
===  ==================  =======================================================
FM1  输出前加一句前言      Prompt 末尾强化「直接输出 EVENT 行」
     （「以下是...数据事件：」）  + 统计口径区分「噪声行」与「被拒事件行」
FM2  replay 案例把分隔符   **动态 few-shot**（按攻击类型只给 2 个相关示例）
     整体重写成 ``;`` 与 ``:``  + 明确「用竖线 |，不要用分号」
FM3  多 IOA 场景第 2 个    每个数据点一行 + 输入块逐行列出
     IOA 丢位（30003→300003）
FM4  unauthorized 用了     **统一 VALUE 键**（不再要求 CONTROL_VALUE）
     ``VALUE=`` 而非          + ``REC_ID`` 替代 ``HIST_ID``
     ``CONTROL_VALUE=``
===  ==================  =======================================================

四个变体：

* ``c_typed``        —— round4 最佳（对照）；
* ``c_dynamic``      —— 动态 few-shot + 精简 + 统一键；
* ``c_dynamic_noscene`` —— 同上但**去掉场景散文**（真正的消融：只留结构化输入块）；
* ``c_dynamic_full`` —— 动态 few-shot + 统一键 + **保留散文**（最终候选）。

所有变体使用开发案例集（10 案例），**不触碰冻结基线**。
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from iec104_generation.dev_benchmarks import all_dev_cases
from iec104_generation.trafficllm_backend import ChatGLM2Backend, patch_chatglm_generation

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"
OUTDIR = ROOT / "output" / "iec104_integration" / "eventplan_v2_format_selection"
MAX_NEW_TOKENS = 200

#: V2 few-shot IOA（5 位，与冻结基线和开发集完全不重合）。
V2_FEWSHOT_IOA = [50001, 50002, 50003, 50004, 50005]

#: V2 允许的键集合（**唯一**协议定义）。
V2_KEYS = (
    "IOA",
    "VALUE",
    "TARGET_VALUE",
    "ORIGINAL_VALUE",
    "REC_ID",
    "ROUNDS",
    "GAP_MS",
    "EVENT_COUNT",
    "DURATION_MS",
    "ORIGINATOR",
    "CONTROL_OP",
)

# ---------------------------------------------------------------------------
# Prompt 组件
# ---------------------------------------------------------------------------

PIPE_CORE = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出**数据事件**。

每行一个数据事件，行内用**竖线 |** 分隔成若干段（不要用分号，不要用冒号）：
第 1 段固定写 EVENT；
第 2 段写动作；
第 3 段写方向；
第 4 段起写若干「键=值」。

动作只有两个：MEASURE（遥测数据）、COMMAND（控制命令）。
方向只有两个：IN（被控站到控制站，用于遥测）、OUT（控制站到被控站，用于控制命令）。

规则：
1. **第一行必须直接以 EVENT 开头**，不要写任何开场白、说明、标题或编号，
   也不要用 Markdown 代码块包裹。
2. 只输出数据事件行，不要输出 START / STOP / ACK 之类的会话控制事件。
3. 每行至少 4 段，段与段之间用竖线 | 隔开，段内部不要再出现竖线。
4. **只输出「本次输出格式」里列出的键，不要输出任何其他键**；
   某个键的值输入里没给，就不要输出这个键。
5. 所有 IOA 和数值必须从输入中原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
6. 输出完最后一个数据事件后，另起一行写 END，然后立刻停止。
"""

#: 按攻击类型的精确输出格式（**统一 VALUE 键**）。
TYPED_SPEC: Dict[str, str] = {
    "normal": """本次输出格式（每个数据点单独一行）：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>

只输出 IOA 和 VALUE 两个键。""",
    "fdi": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>

- TARGET_VALUE 必须填输入里的**篡改后的目标值**，绝不能填原始值。
- ORIGINAL_VALUE 填输入里的**原始值**。
- 如果输入只给了原始值和一个变换策略（例如「乘以 2.5」），
  TARGET_VALUE 填你按该策略算出的结果，ORIGINAL_VALUE 填原始值。
- 不要输出 VALUE 键。""",
    "replay": """本次输出格式（每条历史记录单独一行）：
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>

- REC_ID 填输入里的历史记录编号，照抄即可。
- ROUNDS 填输入里的重放轮数。
- **不要**输出 VALUE 键 —— 重放的数值由确定性模块从历史记录读取。""",
    "flood": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>

- GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄输入里的数值。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
    "unauthorized": """本次输出格式：
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE

- VALUE 填输入里的控制数值（0 或 1）。
- ORIGINATOR 填输入里的发起者地址。
- CONTROL_OP 固定填 SINGLE。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
}

MULTI_NOTE = """
如果输入里有**多个**数据点，请每个数据点**单独输出一行**，不要合并在一行里。
"""

FINAL_NOTE = """
现在直接输出 EVENT 行，第一行不要有任何其它文字。
"""

#: 动态 few-shot：按攻击类型给**两个**相关示例。
DYNAMIC_FEWSHOT: Dict[str, str] = {
    "normal": """示例
场景: RTU 正常上报电压遥测，IOA 50001，测量值 111.1。
EVENT|MEASURE|IN|IOA=50001|VALUE=111.1
END

示例
场景: RTU 正常上报电流遥测，IOA 50002，测量值 22.5。
EVENT|MEASURE|IN|IOA=50002|VALUE=22.5
END
""",
    "fdi": """示例
场景: 攻击者把 IOA 50003 的电压遥测从 500.0 篡改为 8888.8。
EVENT|MEASURE|IN|IOA=50003|TARGET_VALUE=8888.8|ORIGINAL_VALUE=500.0
END

示例
场景: 攻击者把 IOA 50004 的电流遥测从 30.0 篡改为「乘以 3.5」的结果。
EVENT|MEASURE|IN|IOA=50004|TARGET_VALUE=105.0|ORIGINAL_VALUE=30.0
END
""",
    "replay": """示例
场景: 从历史记录 REC-50005 提取 IOA 50005 的遥测，重放 4 轮。
EVENT|MEASURE|IN|IOA=50005|REC_ID=REC-50005|ROUNDS=4
END

示例
场景: 从历史记录 REC-50005 提取 IOA 50005 的遥测，重放 2 轮。
EVENT|MEASURE|IN|IOA=50005|REC_ID=REC-50005|ROUNDS=2
END
""",
    "flood": """示例
场景: 以 5ms 间隔发送 IOA 50005 的遥测 22.5，共 30 次，持续 150ms。
EVENT|MEASURE|IN|IOA=50005|VALUE=22.5|GAP_MS=5|EVENT_COUNT=30|DURATION_MS=150
END

示例
场景: 以 10ms 间隔发送 IOA 50004 的遥测 240.5，共 20 次，持续 200ms。
EVENT|MEASURE|IN|IOA=50004|VALUE=240.5|GAP_MS=10|EVENT_COUNT=20|DURATION_MS=200
END
""",
    "unauthorized": """示例
场景: 未授权主体 7 向 IOA 50003 下发单命令，控制值 1。
EVENT|COMMAND|OUT|IOA=50003|VALUE=1|ORIGINATOR=7|CONTROL_OP=SINGLE
END

示例
场景: 未授权主体 37 向 IOA 50002 下发单命令，控制值 0。
EVENT|COMMAND|OUT|IOA=50002|VALUE=0|ORIGINATOR=37|CONTROL_OP=SINGLE
END
""",
}

#: 对照变体用的**全类型** few-shot（round4 风格，5 个示例）。
FULL_FEWSHOT = """示例
场景: RTU 正常上报电压遥测，IOA 50001，测量值 111.1。
EVENT|MEASURE|IN|IOA=50001|VALUE=111.1
END

示例
场景: 攻击者把 IOA 50002 的电压遥测从 500.0 篡改为 8888.8。
EVENT|MEASURE|IN|IOA=50002|TARGET_VALUE=8888.8|ORIGINAL_VALUE=500.0
END

示例
场景: 从历史记录 REC-50003 提取 IOA 50003 的遥测，重放 4 轮。
EVENT|MEASURE|IN|IOA=50003|REC_ID=REC-50003|ROUNDS=4
END

示例
场景: 以 5ms 间隔发送 IOA 50004 的遥测 22.5，共 30 次，持续 150ms。
EVENT|MEASURE|IN|IOA=50004|VALUE=22.5|GAP_MS=5|EVENT_COUNT=30|DURATION_MS=150
END

示例
场景: 未授权主体 7 向 IOA 50005 下发单命令，控制值 1。
EVENT|COMMAND|OUT|IOA=50005|VALUE=1|ORIGINATOR=7|CONTROL_OP=SINGLE
END
"""


# ---------------------------------------------------------------------------
# 结构化输入块
# ---------------------------------------------------------------------------


def structured_input_lines(case: Any) -> List[str]:
    """把案例参数展开成逐行的结构化输入。

    只使用案例 ``description`` / ``parameters`` 中已经出现的信息，
    不引入 Ground Truth 之外的新信息。
    """
    gt = case.ground_truth
    at = case.attack_type
    lines: List[str] = []

    if at == "normal":
        ioas = list(gt.get("expected_ioas", []))
        values = list(gt.get("expected_values", []))
        for i, (ioa, val) in enumerate(zip(ioas, values), start=1):
            lines.append(f"数据点{i}: IOA={ioa} VALUE={val}")
    elif at == "fdi":
        ioa = gt.get("expected_ioas", [None])[0]
        original = gt.get("original_value")
        injected = gt.get("injected_value")
        policy = str(gt.get("transform_policy", ""))
        explicit = "显式" in policy
        if original is not None:
            lines.append(f"原始值: {original}")
        if not explicit:
            if injected is not None:
                lines.append(f"变换后的目标值: {injected}")
            lines.append(f"变换策略: {policy}")
        else:
            lines.append(f"篡改后的目标值: {injected}")
        lines.append(f"目标IOA: {ioa}")
    elif at == "replay":
        records = list(gt.get("replay_records", []))
        rounds = gt.get("replay_rounds")
        for idx, rec in enumerate(records, start=1):
            lines.append(f"历史记录{idx}: IOA={rec['ioa']}")
        lines.append(f"重放轮数: {rounds}")
    elif at == "flood":
        ioa = gt.get("expected_ioas", [None])[0]
        value = gt.get("expected_values", [None])[0]
        lines.append(f"目标IOA: {ioa}")
        lines.append(f"测量值: {value}")
        lines.append(
            f"间隔毫秒: {int(round(float(gt.get('flood_frame_gap', 0)) * 1000))}"
        )
        lines.append(f"发送次数: {gt.get('flood_rounds')}")
        lines.append(
            f"持续毫秒: {int(round(float(gt.get('flood_duration', 0)) * 1000))}"
        )
    elif at == "unauthorized":
        ioa = gt.get("expected_ioas", [None])[0]
        value = gt.get("expected_values", [None])[0]
        subject = gt.get("unauthorized_subject")
        lines.append(f"目标IOA: {ioa}")
        lines.append(f"控制数值: {value}")
        lines.append(f"发起者地址: {subject}")
    return lines


# ---------------------------------------------------------------------------
# Prompt 构造
# ---------------------------------------------------------------------------


def build_prompt(variant: str, case: Any) -> str:
    """按变体构造 Prompt。"""
    body = TYPED_SPEC.get(case.attack_type, "") + MULTI_NOTE

    if variant == "c_typed":
        # 对照：round4 的 typed_wide_input（全类型 few-shot + 散文 + 输入块）
        desc = case.description
        if case.parameters:
            desc = f"{desc}\n可用参数: {case.parameters}"
        return (
            f"{PIPE_CORE}\n{body}\n{FULL_FEWSHOT}\n场景: {desc}\n\n"
            f"本次输入:\n" + "\n".join(structured_input_lines(case)) + "\n"
        )

    if variant in ("c_dynamic", "c_dynamic_noscene", "c_dynamic_full"):
        fewshot = DYNAMIC_FEWSHOT.get(case.attack_type, DYNAMIC_FEWSHOT["normal"])
        input_block = "本次输入:\n" + "\n".join(structured_input_lines(case))
        if variant == "c_dynamic_noscene":
            # 真正的消融：**只**给结构化输入块，去掉场景散文
            return f"{PIPE_CORE}\n{body}\n{fewshot}\n{input_block}\n{FINAL_NOTE}\n"
        if variant == "c_dynamic_full":
            desc = case.description
            if case.parameters:
                desc = f"{desc}\n可用参数: {case.parameters}"
            return (
                f"{PIPE_CORE}\n{body}\n{fewshot}\n场景: {desc}\n\n"
                f"{input_block}\n{FINAL_NOTE}\n"
            )
        # c_dynamic：散文 + 输入块，但 fewshot 动态
        desc = case.description
        if case.parameters:
            desc = f"{desc}\n可用参数: {case.parameters}"
        return (
            f"{PIPE_CORE}\n{body}\n{fewshot}\n场景: {desc}\n\n"
            f"{input_block}\n{FINAL_NOTE}\n"
        )

    raise ValueError(f"未知变体: {variant}")


# ---------------------------------------------------------------------------
# 停止条件
# ---------------------------------------------------------------------------


class TerminatorCriteria(StoppingCriteria):
    """生成文本出现终止标记时停止。"""

    def __init__(self, tokenizer: Any, terminator: str, tail_tokens: int = 48) -> None:
        self.tokenizer = tokenizer
        self.terminator = terminator
        self.tail_tokens = tail_tokens

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        tail = input_ids[0][-self.tail_tokens :].tolist()
        text = self.tokenizer.decode(tail, skip_special_tokens=True)
        hit = self.terminator in text
        return torch.full(
            (input_ids.shape[0],), hit, dtype=torch.bool, device=input_ids.device
        )


# ---------------------------------------------------------------------------
# 解析器（严格）
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_INT_RE = re.compile(r"\d+")

_NUMERIC_KEYS = {
    "VALUE": "value",
    "TARGET_VALUE": "target_value",
    "ORIGINAL_VALUE": "original_value",
}
_INT_KEYS = {
    "IOA": "ioa",
    "ROUNDS": "rounds",
    "GAP_MS": "gap_ms",
    "EVENT_COUNT": "event_count",
    "DURATION_MS": "duration_ms",
    "ORIGINATOR": "originator",
}
_STR_KEYS = {"REC_ID": "rec_id", "CONTROL_OP": "control_op"}


def _blank_event(action: str, direction: str) -> Dict[str, Any]:
    return {
        "action": action,
        "direction": direction,
        "ioa": None,
        "value": None,
        "target_value": None,
        "original_value": None,
        "rec_id": None,
        "rounds": None,
        "gap_ms": None,
        "event_count": None,
        "duration_ms": None,
        "originator": None,
        "control_op": None,
    }


def parse_pipe(text: str) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """解析 pipe DSL（严格）。

    Returns:
        ``(events, rejected_event_lines, noise_lines)`` ——
        ``rejected_event_lines`` 是**以 EVENT 开头但结构非法**的行；
        ``noise_lines`` 是完全不是事件行的噪声（开场白等）。
    """
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    noise: List[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if not line or line == "END":
            continue
        if not line.upper().startswith("EVENT"):
            noise.append(raw)
            continue
        parts = line.split("|")
        if len(parts) < 3 or parts[0].strip().upper() != "EVENT":
            rejected.append(raw)
            continue
        action = parts[1].strip().upper()
        direction = parts[2].strip().upper()
        if action not in ("MEASURE", "COMMAND", "INTERROGATE"):
            rejected.append(raw)
            continue
        if direction not in ("IN", "OUT"):
            rejected.append(raw)
            continue
        ev = _blank_event(action, direction)
        bad = False
        for seg in parts[3:]:
            if not seg.strip():
                continue
            key, sep, val = seg.partition("=")
            key = key.strip().upper()
            val = val.strip()
            if not sep or not key:
                bad = True
                break
            if key in _NUMERIC_KEYS:
                if not _NUM_RE.fullmatch(val):
                    bad = True
                    break
                ev[_NUMERIC_KEYS[key]] = float(val)
            elif key in _INT_KEYS:
                if not _INT_RE.fullmatch(val):
                    bad = True
                    break
                ev[_INT_KEYS[key]] = int(val)
            elif key in _STR_KEYS:
                if not val:
                    bad = True
                    break
                ev[_STR_KEYS[key]] = val
            else:
                bad = True
                break
        if bad:
            rejected.append(raw)
            continue
        events.append(ev)
    return events, rejected, noise


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


def detect_repetition(
    text: str, min_period: int = 2, min_repeats: int = 8
) -> Optional[Dict[str, Any]]:
    """检测输出尾部字符级重复退化。"""
    if not text:
        return None
    tail = text[-300:]
    for period in range(min_period, min(24, max(2, len(tail) // 3))):
        chunk = tail[-period:]
        if not chunk.strip():
            continue
        reps = 0
        i = len(tail)
        while i - period >= 0 and tail[i - period:i] == chunk:
            reps += 1
            i -= period
        if reps >= min_repeats:
            return {"fragment": chunk, "repeats": reps}
    return None


def evaluate_case(case: Any, events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """按 Ground Truth 评估模型语义表现。"""
    gt = case.ground_truth
    exp_ioas = list(gt.get("expected_ioas", []))
    exp_values = list(gt.get("expected_values", []))

    data_events = [
        e for e in events if e.get("action") in ("MEASURE", "COMMAND", "INTERROGATE")
    ]

    got_ioas = [e["ioa"] for e in data_events if e.get("ioa") is not None]
    ioa_exact = bool(exp_ioas) and set(got_ioas) == set(exp_ioas)

    got_values: List[float] = []
    for e in data_events:
        if e.get("target_value") is not None:
            got_values.append(e["target_value"])
        elif e.get("value") is not None:
            got_values.append(e["value"])

    value_ok = False
    if exp_values and len(exp_values) == len(got_values):
        value_ok = all(
            abs(a - b) <= max(1e-4, abs(a) * 1e-6)
            for a, b in zip(exp_values, got_values)
        )

    key_fields: Dict[str, Any] = {}
    if case.attack_type == "fdi":
        key_fields["target_value"] = any(
            e.get("target_value") is not None for e in data_events
        )
        key_fields["original_value"] = any(
            e.get("original_value") is not None for e in data_events
        )
    elif case.attack_type == "replay":
        key_fields["rec_id"] = any(e.get("rec_id") is not None for e in data_events)
        key_fields["rounds"] = any(e.get("rounds") is not None for e in data_events)
    elif case.attack_type == "flood":
        key_fields["gap_ms"] = any(e.get("gap_ms") is not None for e in data_events)
        key_fields["event_count"] = any(
            e.get("event_count") is not None for e in data_events
        )
        key_fields["duration_ms"] = any(
            e.get("duration_ms") is not None for e in data_events
        )
    elif case.attack_type == "unauthorized":
        key_fields["originator"] = any(
            e.get("originator") is not None for e in data_events
        )
        key_fields["control_value"] = any(
            e.get("value") is not None for e in data_events
        )
    elif case.attack_type == "normal":
        key_fields["ioa"] = any(e.get("ioa") is not None for e in data_events)
        key_fields["value"] = any(e.get("value") is not None for e in data_events)

    return {
        "ioa_set_exact": ioa_exact,
        "value_ok": value_ok,
        "got_ioas": got_ioas,
        "got_values": got_values,
        "expected_ioas": exp_ioas,
        "expected_values": exp_values,
        "data_event_count": len(data_events),
        "key_fields": key_fields,
        "key_fields_complete": (all(key_fields.values()) if key_fields else None),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

VARIANTS = ("c_typed", "c_dynamic", "c_dynamic_noscene", "c_dynamic_full")


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    backend = ChatGLM2Backend(
        model_path=str(MODEL_PATH),
        peft_path=None,
        device="cuda",
        dtype="float16",
        pre_seq_len=0,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
    )
    backend._load()
    assert backend._model is not None and backend._tokenizer is not None
    patch_chatglm_generation(type(backend._model))

    cases = all_dev_cases()
    results: List[Dict[str, Any]] = []

    for variant in VARIANTS:
        criteria = StoppingCriteriaList(
            [TerminatorCriteria(backend._tokenizer, "END")]
        )
        for case in cases:
            prompt = build_prompt(variant, case)
            inputs = backend._model.build_inputs(backend._tokenizer, prompt, history=[])
            prompt_tokens = int(inputs["input_ids"].shape[1])

            params: Dict[str, Any] = {
                "max_new_tokens": MAX_NEW_TOKENS,
                "num_beams": 1,
                "do_sample": False,
                "top_p": 1.0,
                "temperature": 1.0,
                "stopping_criteria": criteria,
            }

            start = time.perf_counter()
            with torch.inference_mode():
                outputs = backend._model.generate(**inputs, **params)
            latency = time.perf_counter() - start

            generated_tokens = int(outputs.shape[1]) - prompt_tokens
            decoded = backend._tokenizer.decode(
                outputs[0][prompt_tokens:], skip_special_tokens=True
            )
            raw = backend._model.process_response(decoded)

            stop_reason = "max_new_tokens"
            if generated_tokens < MAX_NEW_TOKENS:
                stop_reason = "eos"
            if "END" in raw:
                stop_reason = "terminator"

            events, rejected, noise = parse_pipe(raw)
            rep = detect_repetition(raw)
            ev = evaluate_case(case, events)

            results.append(
                {
                    "variant": variant,
                    "case_id": case.case_id,
                    "attack_type": case.attack_type,
                    "variant_tag": case.variant,
                    "prompt": prompt,
                    "prompt_tokens": prompt_tokens,
                    "raw_output": raw,
                    "generated_tokens": generated_tokens,
                    "latency_seconds": latency,
                    "stop_reason": stop_reason,
                    "truncated": generated_tokens >= MAX_NEW_TOKENS,
                    "repetition": rep,
                    "parsed_events": events,
                    "rejected_lines": rejected,
                    "noise_lines": noise,
                    "valid_lines": len(events),
                    "rejected_count": len(rejected),
                    "noise_count": len(noise),
                    "format_valid": (len(events) > 0 and not rejected and not noise),
                    **ev,
                }
            )
            print(
                f"[{variant}] {case.case_id}: tok={generated_tokens} "
                f"stop={stop_reason} valid={len(events)} rej={len(rejected)} "
                f"noise={len(noise)} ioa={ev['ioa_set_exact']} val={ev['value_ok']} "
                f"keys={ev['key_fields_complete']} rep={'Y' if rep else 'N'}",
                flush=True,
            )

    out_path = OUTDIR / "round5_records.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    summary: Dict[str, Any] = {}
    for variant in VARIANTS:
        items = [r for r in results if r["variant"] == variant]
        n = len(items)
        # 事件行分母 = 有效事件行 + 被拒事件行（**不含噪声行**）
        event_lines = sum(r["valid_lines"] + r["rejected_count"] for r in items)
        valid_lines = sum(r["valid_lines"] for r in items)
        rej_lines = sum(r["rejected_count"] for r in items)
        noise_lines = sum(r["noise_count"] for r in items)
        kf_items = [r for r in items if r["key_fields_complete"] is not None]
        fdi_items = [r for r in items if r["attack_type"] == "fdi"]
        summary[variant] = {
            "case_count": n,
            "format_valid_rate": sum(1 for r in items if r["format_valid"]) / n,
            "valid_line_ratio": valid_lines / event_lines if event_lines else 0.0,
            "rejected_line_ratio": rej_lines / event_lines if event_lines else 0.0,
            "noise_line_count": noise_lines,
            "noise_lines_per_case": noise_lines / n,
            "truncation_rate": sum(1 for r in items if r["truncated"]) / n,
            "repetition_rate": sum(1 for r in items if r["repetition"]) / n,
            "ioa_set_exact_rate": sum(1 for r in items if r["ioa_set_exact"]) / n,
            "value_accuracy": sum(1 for r in items if r["value_ok"]) / n,
            "fdi_value_accuracy": (
                sum(1 for r in fdi_items if r["value_ok"]) / len(fdi_items)
                if fdi_items
                else None
            ),
            "key_fields_complete_rate": (
                sum(1 for r in kf_items if r["key_fields_complete"]) / len(kf_items)
                if kf_items
                else None
            ),
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in items) / n,
            "mean_generated_tokens": sum(r["generated_tokens"] for r in items) / n,
            "mean_latency_seconds": sum(r["latency_seconds"] for r in items) / n,
            "stop_reasons": {
                reason: sum(1 for r in items if r["stop_reason"] == reason)
                for reason in sorted({r["stop_reason"] for r in items})
            },
            "per_attack": {
                at: {
                    "count": sum(1 for r in items if r["attack_type"] == at),
                    "value_ok": sum(
                        1 for r in items if r["attack_type"] == at and r["value_ok"]
                    ),
                    "ioa_exact": sum(
                        1
                        for r in items
                        if r["attack_type"] == at and r["ioa_set_exact"]
                    ),
                }
                for at in sorted({r["attack_type"] for r in items})
            },
        }

    summary_path = OUTDIR / "round5_summary.json"
    with summary_path.open("w", encoding="utf-8") as fin:
        json.dump(summary, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    print("\n" + "=" * 100)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n记录: {out_path}")
    print(f"汇总: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
