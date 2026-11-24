"""DSL V2 第六轮实验 —— 修正方法论缺陷 + 定位 few-shot 污染。

===============================================================
方法论缺陷修正（重要）
===============================================================
第五轮（及第三、四轮）的结构化输入块在 **FDI 变换策略** 变体下
**泄露了 Ground Truth 的变换结果**::

    变换后的目标值: 105.0      <-- 这就是答案

因此第三～五轮报告的「FDI 数值准确率 100%」**是无效结论**，
本轮起必须修正：变换策略变体的输入块**只给原始值与策略文本，
不给计算结果**。本轮同时保留一个 ``leak_control`` 变体，
用于量化「泄露」与「真实计算」的差距（仅作内部对照，不进入最终协议）。

===============================================================
本轮要回答的问题
===============================================================
Q1  **few-shot 污染**：模型是否会照抄 few-shot 示例里的具体数值？
    对照：``numeric_fewshot``（示例用真实数字 50001…）
          vs ``placeholder_fewshot``（示例用 <目标IOA> 占位符，
          模型无从抄具体数值）。
Q2  **场景散文的作用**：在占位符 few-shot 下，
    保留散文 vs 去掉散文，哪种更好？
    （散文保留 ⇒ 模型仍需做语义抽取；散文去掉 ⇒ 模型纯抄写。）
Q3  **是否需要 few-shot**：完全不给 few-shot 是否可行？
Q4  **多 IOA 行数提示**：显式告知「共需输出 N 行」能否提高多 IOA 匹配率？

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

TYPED_SPEC: Dict[str, str] = {
    "normal": """本次输出格式（每个数据点单独一行）：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>

只输出 IOA 和 VALUE 两个键。""",
    "fdi": """本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>

- TARGET_VALUE 必须填输入里的**篡改后的目标值**；如果输入只给了原始值和一个
  变换策略（例如「乘以 2.5」），TARGET_VALUE 填你按该策略算出的结果。
- ORIGINAL_VALUE 填输入里的**原始值**。
- 绝不能把原始值当成 TARGET_VALUE 输出。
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

#: 数值 few-shot（5 位 IOA，与所有基准集不重合）。
NUMERIC_FEWSHOT: Dict[str, str] = {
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

#: 占位符 few-shot —— 示例中**没有任何具体数值**，模型无从抄。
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
# 结构化输入块（**不泄露变换结果**）
# ---------------------------------------------------------------------------


def structured_input_lines(case: Any, leak_transform: bool = False) -> List[str]:
    """把案例参数展开成逐行的结构化输入。

    Args:
        case: 开发案例。
        leak_transform: **仅用于内部对照**。为 ``True`` 时，变换策略变体
            会额外给出变换后的结果（= 泄露答案）。正式评测必须为 ``False``。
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
        if explicit:
            lines.append(f"篡改后的目标值: {injected}")
        else:
            lines.append(f"变换策略: {policy}")
            if leak_transform:
                lines.append(f"变换后的目标值: {injected}")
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


def expected_line_count(case: Any) -> int:
    """模型**应当**输出的数据事件行数。"""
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

    # 散文
    desc = case.description
    if case.parameters:
        desc = f"{desc}\n可用参数: {case.parameters}"

    # 输入块
    leak = variant == "leak_control"
    input_block = "本次输入:\n" + "\n".join(structured_input_lines(case, leak))

    # 行数提示
    count_hint = ""
    if variant in ("placeholder_prose", "placeholder_noscene_count"):
        n = expected_line_count(case)
        count_hint = f"\n本次共需输出 {n} 行数据事件。\n"

    if variant == "numeric_fewshot":
        fs = NUMERIC_FEWSHOT.get(case.attack_type, NUMERIC_FEWSHOT["normal"])
        return f"{PIPE_CORE}\n{body}\n{fs}\n场景: {desc}\n\n{input_block}\n{FINAL_NOTE}\n"

    if variant in ("placeholder_prose", "placeholder_noscene_count"):
        fs = PLACEHOLDER_FEWSHOT.get(
            case.attack_type, PLACEHOLDER_FEWSHOT["normal"]
        )
        return (
            f"{PIPE_CORE}\n{body}\n{fs}\n场景: {desc}\n\n{input_block}\n"
            f"{count_hint}{FINAL_NOTE}\n"
        )

    if variant == "placeholder_noscene":
        fs = PLACEHOLDER_FEWSHOT.get(
            case.attack_type, PLACEHOLDER_FEWSHOT["normal"]
        )
        return f"{PIPE_CORE}\n{body}\n{fs}\n{input_block}\n{FINAL_NOTE}\n"

    if variant == "no_fewshot":
        return f"{PIPE_CORE}\n{body}\n{input_block}\n{FINAL_NOTE}\n"

    if variant == "leak_control":
        fs = PLACEHOLDER_FEWSHOT.get(
            case.attack_type, PLACEHOLDER_FEWSHOT["normal"]
        )
        return f"{PIPE_CORE}\n{body}\n{fs}\n{input_block}\n{FINAL_NOTE}\n"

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
    """解析 pipe DSL（严格）。"""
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

    # 少数派变体单独统计
    variant_tag = case.variant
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
        "variant_tag": variant_tag,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

VARIANTS = (
    "numeric_fewshot",
    "placeholder_prose",
    "placeholder_noscene",
    "placeholder_noscene_count",
    "no_fewshot",
    "leak_control",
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

    out_path = OUTDIR / "round6_records.json"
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
        noise_lines = sum(r["noise_count"] for r in items)
        kf_items = [r for r in items if r["key_fields_complete"] is not None]
        fdi_items = [r for r in items if r["attack_type"] == "fdi"]
        fdi_explicit = [
            r
            for r in fdi_items
            if r["variant_tag"] == "explicit_target_value"
        ]
        fdi_transform = [
            r for r in fdi_items if r["variant_tag"] == "transform_policy"
        ]
        line_count_ok = sum(
            1
            for r in items
            if r["data_event_count"] == r["expected_line_count"]
        )
        summary[variant] = {
            "case_count": n,
            "format_valid_rate": sum(1 for r in items if r["format_valid"]) / n,
            "valid_line_ratio": valid_lines / event_lines if event_lines else 0.0,
            "rejected_line_ratio": rej_lines / event_lines if event_lines else 0.0,
            "noise_lines_per_case": noise_lines / n,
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
            "line_count_exact_rate": line_count_ok / n,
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

    summary_path = OUTDIR / "round6_summary.json"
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
