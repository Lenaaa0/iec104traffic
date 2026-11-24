"""DSL V2 第九轮实验 —— 恢复尖括号占位符 + 保留第八轮全部改进。

第八轮（``v2_base``）定位到一个**关键反例**：

    把 few-shot / 格式模板里的尖括号占位符 ``<目标IOA>`` 改成裸中文
    ``目标IOA`` 之后，基座模型**原样输出占位符**：

        EVENT|MEASURE|IN|IOA=目标IOA|VALUE=测量值

    ⇒ **尖括号是「这是占位符、需要替换」的语义信号。**
      去掉它，模型就认为那是字面值。

同时第八轮引入的改进是有效的，第九轮全部保留：

* A. **移除 Prompt 中全部 Markdown 粗体** —— 消除 ``**数据事件**`` 回声；
* B. **REC_ID 由确定性命名空间给出** —— 模型只做「选哪条 + 几轮」；
* C. **END 独占一行** 的显式约束；
* D. **终止标记之后的内容**单独归类为 ``post_terminator``，
  不计入「被拒绝事件行」。

第九轮新增的受控变量：

* **输入块是否与输出 DSL 同构**（``数据点1: IOA=30001|VALUE=512.75``
  vs ``数据点1: IOA=30001，VALUE=512.75``）——
  检验「模型只需搬运键值」是否成立；
* **行数提示**（``本次共需输出 N 行事件。``）—— 检验多点匹配率；
* **变换策略改写为数学式**（``ORIGINAL_VALUE * 3.5``）——
  检验中文散文是否导致 FDI 变换策略算错。

变体：

* ``v3_bracket``         —— 尖括号 + 散文输入块（无行数提示、无数学式）；
* ``v3_bracket_iso``     —— 尖括号 + 同构输入块；
* ``v3_bracket_iso_count`` —— 同构输入块 + 行数提示；
* ``v3_bracket_iso_count_math`` —— 再 + 数学式策略。

全部使用开发案例集（10 案例），**不触碰冻结基线**。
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

# ---------------------------------------------------------------------------
# Prompt 组件（**无 Markdown 粗体，占位符保留尖括号**）
# ---------------------------------------------------------------------------

PIPE_CORE = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出攻击事件行。

输出格式（严格遵守，一行一个事件）：
EVENT|动作|方向|键=值|键=值

第 1 段固定写 EVENT。
第 2 段写动作，只能是 MEASURE（遥测数据）或 COMMAND（控制命令）。
第 3 段写方向，只能是 IN（被控站到控制站，用于遥测）
或 OUT（控制站到被控站，用于控制命令）。
第 4 段起写若干个「键=值」，各个键值之间用竖线 | 分隔。

规则：
1. 第一行必须直接以 EVENT 开头，不要写开场白、说明、标题或编号，
   也不要用代码块包裹。
2. 只输出事件行，不要输出 START / STOP / ACK 之类的会话控制事件，
   也不要在事件行前后加任何解释文字。
3. 每行至少 4 段，段与段之间用竖线 | 隔开，段内部不要再出现竖线。
4. 只输出下面「本次输出格式」里列出的键，不要输出任何其他键。
5. 尖括号里的是占位说明（例如 <目标IOA>），必须替换成本次输入里的真实
   数值，绝对不能原样抄下尖括号里的文字。
6. 所有 IOA 和数值必须从输入中原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
7. 输出完最后一个事件后，另起一行只写 END 这三个字符，然后立刻停止。
"""

TYPED_SPEC: Dict[str, str] = {
    "normal": """本次输出格式（输入里每个数据点对应输出一行）：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>

只输出 IOA 和 VALUE 两个键。""",
    "fdi": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>

- TARGET_VALUE 填篡改后的目标数值。如果输入直接给了 TARGET_VALUE，就照抄；
  如果输入只给了 ORIGINAL_VALUE 和一个变换策略，TARGET_VALUE 填你按该策略
  算出的结果。
- ORIGINAL_VALUE 照抄输入里的原始值。
- 绝不能把原始值当成 TARGET_VALUE 输出。
- 不要输出 VALUE 键。""",
    "replay": """本次输出格式（输入里每条历史记录对应输出一行）：
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>

- IOA 照抄该条历史记录的 IOA。
- REC_ID 照抄该条历史记录的编号。
- ROUNDS 照抄输入里的重放轮数，每行都一样。
- 不要输出 VALUE 键，重放的数值由确定性模块从历史记录读取。""",
    "flood": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>

- IOA、VALUE、GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄输入里的数值。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
    "unauthorized": """本次输出格式：
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE

- IOA 照抄输入里的目标 IOA。
- VALUE 照抄输入里的控制数值。
- ORIGINATOR 照抄输入里的发起者地址。
- CONTROL_OP 固定填 SINGLE。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
}

MULTI_NOTE = """
如果输入里有多个数据点或多条历史记录，请每个单独输出一行，顺序与输入一致。
"""

FINAL_NOTE = """
现在直接输出 EVENT 行，第一行不要有任何其它文字。
"""

PLACEHOLDER_FEWSHOT: Dict[str, str] = {
    "normal": """示例
场景: RTU 正常上报电压遥测。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>
END

示例
场景: RTU 正常上报电流遥测。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>
END
""",
    "fdi": """示例
场景: 攻击者把某个 IOA 的电压遥测从原始值篡改为目标值。
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>
END

示例
场景: 攻击者按某个变换策略篡改某个 IOA 的电流遥测。
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<按策略算出的结果>|ORIGINAL_VALUE=<原始数值>
END
""",
    "replay": """示例
场景: 从某条历史记录提取遥测并重放若干轮。
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>
END

示例
场景: 从某条历史记录提取遥测并重放若干轮。
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>
END
""",
    "flood": """示例
场景: 以固定间隔高频发送某个 IOA 的遥测若干次。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>
END

示例
场景: 以固定间隔高频发送某个 IOA 的遥测若干次。
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>
END
""",
    "unauthorized": """示例
场景: 未授权主体向某个 IOA 下发单命令。
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE
END

示例
场景: 未授权主体向某个 IOA 下发单命令。
EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE
END
""",
}


# ---------------------------------------------------------------------------
# 变换策略 → 数学式
# ---------------------------------------------------------------------------

_OP_RE = re.compile(r"(乘以|除以|加上|减去|取相反数)(-?\d+(?:\.\d+)?)?")


def policy_to_math(policy: str) -> str:
    """把中文变换策略改写成数学表达式。

    例::

        "原值乘以 3.5"          -> "(ORIGINAL_VALUE * 3.5)"
        "原值加上 1000.0"        -> "(ORIGINAL_VALUE + 1000.0)"
        "原值取相反数再乘以 10"  -> "((-ORIGINAL_VALUE) * 10)"
        "原值除以 2 再加上 500"  -> "((ORIGINAL_VALUE / 2) + 500)"

    Args:
        policy: 中文策略文本。

    Returns:
        数学表达式；无法解析时返回原文。
    """
    expr = "ORIGINAL_VALUE"
    for match in _OP_RE.finditer(policy):
        op = match.group(1)
        operand = match.group(2)
        if op == "取相反数":
            expr = f"(-({expr}))"
        elif op == "乘以":
            expr = f"({expr} * {operand})"
        elif op == "除以":
            expr = f"({expr} / {operand})"
        elif op == "加上":
            expr = f"({expr} + {operand})"
        elif op == "减去":
            expr = f"({expr} - {operand})"
    if expr == "ORIGINAL_VALUE":
        return policy
    return expr


# ---------------------------------------------------------------------------
# 输入块
# ---------------------------------------------------------------------------


def record_id_for(ioa: int, index: int) -> str:
    """确定性的历史记录编号。"""
    return f"HIST-{ioa}-{index:02d}"


def structured_input_lines(
    case: Any, isomorphic: bool = False, math_policy: bool = False
) -> List[str]:
    """把案例参数展开成输入块。

    Args:
        case: 开发案例。
        isomorphic: 是否让输入块与输出 DSL 同构（``键=值|键=值``）。
        math_policy: 是否把变换策略改写成数学表达式。

    **绝不泄露变换结果**（变换策略变体只给原值与策略）。
    """
    gt = case.ground_truth
    at = case.attack_type
    lines: List[str] = []

    if at == "normal":
        ioas = list(gt.get("expected_ioas", []))
        values = list(gt.get("expected_values", []))
        for i, (ioa, val) in enumerate(zip(ioas, values), start=1):
            if isomorphic:
                lines.append(f"数据点{i}: IOA={ioa}|VALUE={val}")
            else:
                lines.append(f"数据点{i}: IOA={ioa}，VALUE={val}")
    elif at == "fdi":
        ioa = gt.get("expected_ioas", [None])[0]
        original = gt.get("original_value")
        injected = gt.get("injected_value")
        policy = str(gt.get("transform_policy", ""))
        explicit = "显式" in policy
        if original is not None:
            lines.append(f"ORIGINAL_VALUE={original}")
        if explicit:
            lines.append(f"TARGET_VALUE={injected}")
        else:
            if math_policy:
                lines.append(f"变换策略: TARGET_VALUE = {policy_to_math(policy)}")
            else:
                lines.append(f"变换策略: {policy}")
        lines.append(f"IOA={ioa}")
    elif at == "replay":
        records = list(gt.get("replay_records", []))
        rounds = gt.get("replay_rounds")
        for idx, rec in enumerate(records, start=1):
            rid = record_id_for(rec["ioa"], idx)
            if isomorphic:
                lines.append(f"历史记录{idx}: REC_ID={rid}|IOA={rec['ioa']}")
            else:
                lines.append(f"历史记录{idx}: REC_ID={rid}，IOA={rec['ioa']}")
        lines.append(f"ROUNDS={rounds}")
    elif at == "flood":
        ioa = gt.get("expected_ioas", [None])[0]
        value = gt.get("expected_values", [None])[0]
        lines.append(f"IOA={ioa}")
        lines.append(f"VALUE={value}")
        lines.append(f"GAP_MS={int(round(float(gt.get('flood_frame_gap', 0)) * 1000))}")
        lines.append(f"EVENT_COUNT={gt.get('flood_rounds')}")
        lines.append(
            f"DURATION_MS={int(round(float(gt.get('flood_duration', 0)) * 1000))}"
        )
    elif at == "unauthorized":
        ioa = gt.get("expected_ioas", [None])[0]
        value = gt.get("expected_values", [None])[0]
        subject = gt.get("unauthorized_subject")
        lines.append(f"IOA={ioa}")
        lines.append(f"VALUE={value}")
        lines.append(f"ORIGINATOR={subject}")
    return lines


def expected_line_count(case: Any) -> int:
    """模型应当输出的事件行数。"""
    gt = case.ground_truth
    at = case.attack_type
    if at == "normal":
        return len(gt.get("expected_ioas", []))
    if at == "replay":
        return len(gt.get("replay_records", []))
    return 1


# ---------------------------------------------------------------------------
# Prompt 构造
# ---------------------------------------------------------------------------


def build_prompt(variant: str, case: Any) -> str:
    """按变体构造 Prompt。"""
    body = TYPED_SPEC.get(case.attack_type, "") + MULTI_NOTE
    fs = PLACEHOLDER_FEWSHOT.get(case.attack_type, PLACEHOLDER_FEWSHOT["normal"])
    isomorphic = "iso" in variant
    math_policy = variant.endswith("_math")
    input_block = "本次输入:\n" + "\n".join(
        structured_input_lines(case, isomorphic, math_policy)
    )

    count_hint = ""
    if "count" in variant:
        n = expected_line_count(case)
        count_hint = f"本次共需输出 {n} 行事件。\n"

    return f"{PIPE_CORE}\n{body}\n{fs}\n{input_block}\n{count_hint}{FINAL_NOTE}\n"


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
# 解析器（严格；终止标记之后的内容单独归类）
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


def parse_pipe(text: str) -> Dict[str, Any]:
    """解析 pipe DSL（严格）。

    返回 ``events`` / ``rejected`` / ``noise`` / ``post_terminator`` / ``reasons``。
    """
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    noise: List[str] = []
    post: List[str] = []
    reasons: List[str] = []

    terminated = False
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if terminated:
            if line:
                post.append(raw)
            continue
        if not line:
            continue
        if line == "END":
            terminated = True
            continue
        if not line.upper().startswith("EVENT"):
            noise.append(raw)
            continue

        parts = line.split("|")
        if len(parts) < 3 or parts[0].strip().upper() != "EVENT":
            rejected.append(raw)
            reasons.append(f"段数不足或首段非 EVENT: {raw}")
            continue
        action = parts[1].strip().upper()
        direction = parts[2].strip().upper()
        if action not in ("MEASURE", "COMMAND", "INTERROGATE"):
            rejected.append(raw)
            reasons.append(f"未知动作 {action}: {raw}")
            continue
        if direction not in ("IN", "OUT"):
            rejected.append(raw)
            reasons.append(f"未知方向 {direction}: {raw}")
            continue
        ev = _blank_event(action, direction)
        bad_reason = ""
        for seg in parts[3:]:
            if not seg.strip():
                continue
            key, sep, val = seg.partition("=")
            key = key.strip().upper()
            val = val.strip()
            if not sep or not key:
                bad_reason = "键值段缺少 ="
                break
            if key in _NUMERIC_KEYS:
                if not _NUM_RE.fullmatch(val):
                    bad_reason = f"{key} 不是合法数字: {val!r}"
                    break
                ev[_NUMERIC_KEYS[key]] = float(val)
            elif key in _INT_KEYS:
                if not _INT_RE.fullmatch(val):
                    bad_reason = f"{key} 不是合法整数: {val!r}"
                    break
                ev[_INT_KEYS[key]] = int(val)
            elif key in _STR_KEYS:
                if not val:
                    bad_reason = f"{key} 值为空"
                    break
                ev[_STR_KEYS[key]] = val
            else:
                bad_reason = f"未知键 {key}"
                break
        if bad_reason:
            rejected.append(raw)
            reasons.append(f"{bad_reason} <- {raw}")
            continue
        events.append(ev)

    return {
        "events": events,
        "rejected": rejected,
        "noise": noise,
        "post_terminator": post,
        "reasons": reasons,
    }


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
        "expected_line_count": expected_line_count(case),
        "key_fields": key_fields,
        "key_fields_complete": (all(key_fields.values()) if key_fields else None),
        "variant_tag": case.variant,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

VARIANTS = (
    "v3_bracket",
    "v3_bracket_iso",
    "v3_bracket_iso_count",
    "v3_bracket_iso_count_math",
)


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
        criteria = StoppingCriteriaList([TerminatorCriteria(backend._tokenizer, "END")])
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

            parsed = parse_pipe(raw)
            rep = detect_repetition(raw)
            ev = evaluate_case(case, parsed["events"])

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
                    "parsed_events": parsed["events"],
                    "rejected_lines": parsed["rejected"],
                    "rejected_reasons": parsed["reasons"],
                    "noise_lines": parsed["noise"],
                    "post_terminator_lines": parsed["post_terminator"],
                    "valid_lines": len(parsed["events"]),
                    "rejected_count": len(parsed["rejected"]),
                    "noise_count": len(parsed["noise"]),
                    "post_count": len(parsed["post_terminator"]),
                    "format_valid": (
                        len(parsed["events"]) > 0
                        and not parsed["rejected"]
                        and not parsed["noise"]
                    ),
                    **ev,
                }
            )
            print(
                f"[{variant}] {case.case_id}: tok={generated_tokens} "
                f"stop={stop_reason} valid={len(parsed['events'])} "
                f"rej={len(parsed['rejected'])} noise={len(parsed['noise'])} "
                f"post={len(parsed['post_terminator'])} "
                f"ioa={ev['ioa_set_exact']} val={ev['value_ok']} "
                f"rep={'Y' if rep else 'N'}",
                flush=True,
            )

    out_path = OUTDIR / "round9_records.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    summary: Dict[str, Any] = {}
    for variant in VARIANTS:
        items = [r for r in results if r["variant"] == variant]
        n = len(items)
        event_lines = sum(r["valid_lines"] + r["rejected_count"] for r in items)
        valid_lines = sum(r["valid_lines"] for r in items)
        rej_lines = sum(r["rejected_count"] for r in items)
        kf_items = [r for r in items if r["key_fields_complete"] is not None]
        fdi_items = [r for r in items if r["attack_type"] == "fdi"]
        fdi_explicit = [
            r for r in fdi_items if r["variant_tag"] == "explicit_target_value"
        ]
        fdi_transform = [r for r in fdi_items if r["variant_tag"] == "transform_policy"]
        summary[variant] = {
            "case_count": n,
            "format_valid_rate": sum(1 for r in items if r["format_valid"]) / n,
            "valid_line_ratio": valid_lines / event_lines if event_lines else 0.0,
            "rejected_line_ratio": rej_lines / event_lines if event_lines else 0.0,
            "noise_lines_per_case": sum(r["noise_count"] for r in items) / n,
            "post_terminator_per_case": sum(r["post_count"] for r in items) / n,
            "truncation_rate": sum(1 for r in items if r["truncated"]) / n,
            "repetition_rate": sum(1 for r in items if r["repetition"]) / n,
            "ioa_set_exact_rate": sum(1 for r in items if r["ioa_set_exact"]) / n,
            "value_accuracy": sum(1 for r in items if r["value_ok"]) / n,
            "fdi_explicit_value_accuracy": (
                sum(1 for r in fdi_explicit if r["value_ok"]) / len(fdi_explicit)
                if fdi_explicit
                else None
            ),
            "fdi_transform_value_accuracy": (
                sum(1 for r in fdi_transform if r["value_ok"]) / len(fdi_transform)
                if fdi_transform
                else None
            ),
            "key_fields_complete_rate": (
                sum(1 for r in kf_items if r["key_fields_complete"]) / len(kf_items)
                if kf_items
                else None
            ),
            "line_count_exact_rate": sum(
                1
                for r in items
                if r["data_event_count"] == r["expected_line_count"]
            )
            / n,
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

    summary_path = OUTDIR / "round9_summary.json"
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
