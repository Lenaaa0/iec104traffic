"""DSL V2 第二轮格式实验 —— 验证两个关键设计假设。

假设 A：**只让模型输出数据事件**（会话骨架 START/ACK/STOP 本就 100% 由规则补齐），
       可显著降低截断率与字符循环退化率。

假设 B：**把「原始值」与「目标值」分成两个不同的键**
       （``ORIGINAL_VALUE`` / ``TARGET_VALUE``），
       可解决 FDI 显式目标值模式下模型抄回原始值的问题。

候选格式：v1（尖括号）/ pipe（竖线）/ jsonl。
所有变体均使用开发案例集（10 案例），**不触碰冻结基线**。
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
# 变体定义
# ---------------------------------------------------------------------------

#: V1 基础（仅数据事件 + 明确 TARGET 指令）
V1_DATA_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出**数据事件**。

输出格式（严格遵守，一行一个事件）：
EVENT: <动作> <方向> [IOA=<整数>] [VALUE=<数字>] [TARGET_VALUE=<数字>] [ORIGINAL_VALUE=<数字>]

动作（只能选这两个）：
- MEASURE     遥测数据
- COMMAND     控制命令

方向（只能选这两个）：
- OUT         控制站 -> 被控站（控制命令用）
- IN          被控站 -> 控制站（遥测用）

规则：
1. 只输出**数据事件**行，不要输出 START / STOP / ACK 之类的会话控制事件，
   不要写任何解释、标题或结束语。
2. MEASURE 事件写 IOA= 和 VALUE=；COMMAND 事件写 IOA= 和 VALUE=。
3. 如果场景里同时给了「原始值」和「篡改后的目标值」，
   必须输出 TARGET_VALUE=目标值 和 ORIGINAL_VALUE=原始值 两个字段，
   **绝不能**把原始值当作 VALUE 输出。
4. 所有 IOA 和数值必须从**本次场景描述**中原样抄写，不要沿用示例中的编号，
   也不要修改数值的小数位。
5. 输出完最后一个数据事件后，另起一行输出 END，然后立刻停止。
"""

V1_DATA_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
EVENT: <MEASURE> <IN> IOA=900 VALUE=111.1
END

示例2
场景: 攻击者把 IOA 901 的电压遥测从 500.0 篡改为 8888.8。
EVENT: <MEASURE> <IN> IOA=901 TARGET_VALUE=8888.8 ORIGINAL_VALUE=500.0
END

示例3
场景: 未授权主站向 IOA 902 下发单命令，控制值 1。
EVENT: <COMMAND> <OUT> IOA=902 VALUE=1
END

现在按同样格式处理下面的场景。"""

#: V1 全事件（对照：保留会话骨架）
V1_ALL_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出一条**结构化的事件计划**。

输出格式（严格遵守，一行一个事件）：
EVENT: <动作> <方向> [IOA=<整数>] [VALUE=<数字>] [TARGET_VALUE=<数字>] [ORIGINAL_VALUE=<数字>]

动作取值（只能从这 6 个里选）：
- START       启动数据传输
- STOP        停止数据传输
- MEASURE     遥测数据
- COMMAND     控制命令
- INTERROGATE 总召唤
- ACK         确认帧

方向取值（只能从这 2 个里选）：
- OUT         控制站 -> 被控站
- IN          被控站 -> 控制站

规则：
1. 只输出 EVENT 开头的行，不要写任何解释、标题或结束语。
2. 一个完整的 IEC104 会话至少包含：
   EVENT: <START> <OUT>
   EVENT: <START> <IN>
   （数据事件）
   EVENT: <ACK> <OUT>
   EVENT: <STOP> <OUT>
   EVENT: <STOP> <IN>
3. MEASURE / COMMAND / INTERROGATE 事件应带上 IOA= 与 VALUE=。
4. 如果场景里同时给了「原始值」和「篡改后的目标值」，
   必须输出 TARGET_VALUE=目标值 和 ORIGINAL_VALUE=原始值 两个字段，
   **绝不能**把原始值当作 VALUE 输出。
5. 所有 IOA 和 VALUE 必须从**本次场景描述**中原样抄写，不要沿用示例中的编号或数值，
   也不要修改数值的小数位。
6. 输出完最后一个事件后，另起一行输出 END，然后立刻停止。
"""

V1_ALL_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=900 VALUE=111.1
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>
END

示例2
场景: 攻击者把 IOA 901 的电压遥测从 500.0 篡改为 8888.8。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=901 TARGET_VALUE=8888.8 ORIGINAL_VALUE=500.0
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>
END

现在按同样格式处理下面的场景。"""

#: pipe（仅数据事件）—— **不给出字面模板行**，避免模型复读
PIPE_DATA_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出**数据事件**。

每行一个数据事件，行内用竖线分隔若干段：
第 1 段固定是 EVENT；
第 2 段是动作；
第 3 段是方向；
第 4 段起是若干「键=值」。

动作（只能选这两个）：
MEASURE = 遥测数据
COMMAND = 控制命令

方向（只能选这两个）：
OUT = 控制站到被控站（控制命令用）
IN = 被控站到控制站（遥测用）

可用的键：
IOA = 目标信息对象地址（整数）
VALUE = 要发送的业务数值（数字）
TARGET_VALUE = 要篡改成的目标数值（数字）
ORIGINAL_VALUE = 原始业务数值（数字）
HIST_ID = 历史记录编号
ROUNDS = 重放轮数（整数）
GAP_MS = 发送间隔毫秒（整数）
EVENT_COUNT = 发送次数（整数）
DURATION_MS = 持续毫秒（整数）
ORIGINATOR = 发起者地址（整数）
CONTROL_OP = 控制操作（如 SINGLE）
CONTROL_VALUE = 控制数值（数字）

规则：
1. 只输出**数据事件**行，不要输出 START / STOP / ACK 之类的会话控制事件，
   不要写任何解释、标题或编号。
2. 每行至少 4 段，用竖线隔开，每段内部不要再出现竖线。
3. 如果场景里同时给了「原始值」和「篡改后的目标值」，
   必须同时写 TARGET_VALUE=目标值 和 ORIGINAL_VALUE=原始值，
   **绝不能**把原始值当作 VALUE 输出。
4. 所有 IOA 和数值必须从**本次场景描述**中原样抄写，不要沿用示例中的编号，
   也不要修改数值的小数位。
5. 输出完最后一个数据事件后，另起一行输出 END，然后立刻停止。
"""

PIPE_DATA_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
EVENT|MEASURE|IN|IOA=900|VALUE=111.1
END

示例2
场景: 攻击者把 IOA 901 的电压遥测从 500.0 篡改为 8888.8。
EVENT|MEASURE|IN|IOA=901|TARGET_VALUE=8888.8|ORIGINAL_VALUE=500.0
END

示例3
场景: 未授权主站向 IOA 902 下发单命令，控制值 1。
EVENT|COMMAND|OUT|IOA=902|CONTROL_VALUE=1
END

现在按同样格式处理下面的场景。"""

#: JSONL（仅数据事件）—— 同样不给出字面模板行
JSONL_DATA_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出**数据事件**。

每行一个 JSON 对象（不要写成数组），字段含义：
action — MEASURE（遥测）或 COMMAND（控制命令）
direction — IN（被控站到控制站）或 OUT（控制站到被控站）
ioa — 目标信息对象地址（整数）
value — 要发送的业务数值（数字）
target_value — 要篡改成的目标数值（数字）
original_value — 原始业务数值（数字）
hist_id — 历史记录编号
rounds — 重放轮数（整数）
gap_ms — 发送间隔毫秒（整数）
event_count — 发送次数（整数）
duration_ms — 持续毫秒（整数）
originator — 发起者地址（整数）
control_op — 控制操作，如 SINGLE
control_value — 控制数值（数字）

规则：
1. 只输出**数据事件**的 JSON 行，不要输出 START / STOP / ACK 之类的会话控制事件，
   不要写任何解释、标题或编号，也不要用 Markdown 代码块包裹。
2. 如果场景里同时给了「原始值」和「篡改后的目标值」，
   必须同时写 target_value 和 original_value，
   **绝不能**把原始值当作 value 输出。
3. 所有 ioa 和数值必须从**本次场景描述**中原样抄写，不要沿用示例中的编号，
   也不要修改数值的小数位。
4. 输出完最后一个数据事件后，另起一行输出 END，然后立刻停止。
"""

JSONL_DATA_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
{"action": "MEASURE", "direction": "IN", "ioa": 900, "value": 111.1}
END

示例2
场景: 攻击者把 IOA 901 的电压遥测从 500.0 篡改为 8888.8。
{"action": "MEASURE", "direction": "IN", "ioa": 901, "target_value": 8888.8, "original_value": 500.0}
END

示例3
场景: 未授权主站向 IOA 902 下发单命令，控制值 1。
{"action": "COMMAND", "direction": "OUT", "ioa": 902, "control_value": 1}
END

现在按同样格式处理下面的场景。"""

VARIANTS: Dict[str, Dict[str, str]] = {
    "v1_data": {"system": V1_DATA_SYSTEM, "fewshot": V1_DATA_FEWSHOT, "parser": "v1"},
    "v1_all": {"system": V1_ALL_SYSTEM, "fewshot": V1_ALL_FEWSHOT, "parser": "v1"},
    "pipe_data": {"system": PIPE_DATA_SYSTEM, "fewshot": PIPE_DATA_FEWSHOT, "parser": "pipe"},
    "jsonl_data": {"system": JSONL_DATA_SYSTEM, "fewshot": JSONL_DATA_FEWSHOT, "parser": "jsonl"},
}


def build_prompt(variant: str, description: str, parameters: Optional[str]) -> str:
    """构造变体 Prompt。"""
    spec = VARIANTS[variant]
    desc = description
    if parameters:
        desc = f"{desc}\n可用参数: {parameters}"
    return f"{spec['system']}\n\n{spec['fewshot']}\n场景: {desc}\n"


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
# 解析器
# ---------------------------------------------------------------------------

_V1_RE = re.compile(
    r"^EVENT\s*[:：]\s*<([^<>]+)>\s*<([^<>]+)>"
    r"(\s+IOA\s*=\s*(\d+))?"
    r"(\s+VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"(\s+TARGET_VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"(\s+ORIGINAL_VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"(\s+HIST_ID\s*=\s*(\S+))?"
    r"(\s+ROUNDS\s*=\s*(\d+))?"
    r"(\s+GAP_MS\s*=\s*(\d+))?"
    r"(\s+EVENT_COUNT\s*=\s*(\d+))?"
    r"(\s+DURATION_MS\s*=\s*(\d+))?"
    r"(\s+ORIGINATOR\s*=\s*(\d+))?"
    r"(\s+CONTROL_OP\s*=\s*(\S+))?"
    r"(\s+CONTROL_VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"\s*$",
    re.IGNORECASE,
)

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_INT_RE = re.compile(r"\d+")


def _v1_event(action: str, direction: str) -> Dict[str, Any]:
    return {
        "action": action,
        "direction": direction,
        "ioa": None,
        "value": None,
        "target_value": None,
        "original_value": None,
        "hist_id": None,
        "rounds": None,
        "gap_ms": None,
        "event_count": None,
        "duration_ms": None,
        "originator": None,
        "control_op": None,
        "control_value": None,
    }


def parse_v1(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 V1 格式（严格）。"""
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if not line or line == "END":
            continue
        m = _V1_RE.match(line)
        if not m:
            rejected.append(raw)
            continue
        ev = _v1_event(m.group(1).upper(), m.group(2).upper())
        ev["ioa"] = int(m.group(4)) if m.group(4) else None
        ev["value"] = float(m.group(6)) if m.group(6) else None
        ev["target_value"] = float(m.group(8)) if m.group(8) else None
        ev["original_value"] = float(m.group(10)) if m.group(10) else None
        ev["hist_id"] = m.group(12) if m.group(12) else None
        ev["rounds"] = int(m.group(14)) if m.group(14) else None
        ev["gap_ms"] = int(m.group(16)) if m.group(16) else None
        ev["event_count"] = int(m.group(18)) if m.group(18) else None
        ev["duration_ms"] = int(m.group(20)) if m.group(20) else None
        ev["originator"] = int(m.group(22)) if m.group(22) else None
        ev["control_op"] = m.group(24) if m.group(24) else None
        ev["control_value"] = float(m.group(26)) if m.group(26) else None
        events.append(ev)
    return events, rejected


_NUMERIC_KEYS = {
    "VALUE": "value",
    "TARGET_VALUE": "target_value",
    "ORIGINAL_VALUE": "original_value",
    "CONTROL_VALUE": "control_value",
}
_INT_KEYS = {
    "IOA": "ioa",
    "ROUNDS": "rounds",
    "GAP_MS": "gap_ms",
    "EVENT_COUNT": "event_count",
    "DURATION_MS": "duration_ms",
    "ORIGINATOR": "originator",
}
_STR_KEYS = {"HIST_ID": "hist_id", "CONTROL_OP": "control_op"}


def parse_pipe(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 pipe DSL（严格）。"""
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if not line or line == "END":
            continue
        parts = line.split("|")
        if len(parts) < 3 or parts[0].strip().upper() != "EVENT":
            rejected.append(raw)
            continue
        action = parts[1].strip().upper()
        direction = parts[2].strip().upper()
        if not action or not direction:
            rejected.append(raw)
            continue
        ev = _v1_event(action, direction)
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
    return events, rejected


_JSON_KEYS = {
    "value": "value",
    "target_value": "target_value",
    "original_value": "original_value",
    "control_value": "control_value",
    "ioa": "ioa",
    "rounds": "rounds",
    "gap_ms": "gap_ms",
    "event_count": "event_count",
    "duration_ms": "duration_ms",
    "originator": "originator",
    "hist_id": "hist_id",
    "control_op": "control_op",
}


def parse_jsonl(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 JSONL（严格）。"""
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if not line or line == "END":
            continue
        try:
            obj = json.loads(line)
        except (ValueError, TypeError):
            rejected.append(raw)
            continue
        if not isinstance(obj, dict) or "action" not in obj or "direction" not in obj:
            rejected.append(raw)
            continue
        ev = _v1_event(str(obj.get("action", "")).upper(), str(obj.get("direction", "")).upper())
        bad = False
        for key, val in obj.items():
            if key in ("action", "direction"):
                continue
            if key not in _JSON_KEYS:
                bad = True
                break
            target = _JSON_KEYS[key]
            if target in ("ioa", "rounds", "gap_ms", "event_count", "duration_ms", "originator"):
                if not isinstance(val, int) or isinstance(val, bool):
                    bad = True
                    break
                ev[target] = int(val)
            elif target in ("value", "target_value", "original_value", "control_value"):
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    bad = True
                    break
                ev[target] = float(val)
            else:
                ev[target] = str(val)
        if bad:
            rejected.append(raw)
            continue
        events.append(ev)
    return events, rejected


PARSERS = {"v1": parse_v1, "pipe": parse_pipe, "jsonl": parse_jsonl}


# ---------------------------------------------------------------------------
# 重复检测 + 评估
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
    """按 Ground Truth 评估单个案例的模型语义表现。"""
    gt = case.ground_truth
    exp_ioas = list(gt.get("expected_ioas", []))
    exp_values = list(gt.get("expected_values", []))

    data_events = [
        e
        for e in events
        if e.get("action") in ("MEASURE", "COMMAND", "INTERROGATE")
    ]

    got_ioas = [e["ioa"] for e in data_events if e.get("ioa") is not None]
    ioa_exact = bool(exp_ioas) and set(got_ioas) == set(exp_ioas)

    # 有效业务值：显式目标值优先（TARGET_VALUE），否则 VALUE / CONTROL_VALUE
    got_values: List[float] = []
    for e in data_events:
        if e.get("target_value") is not None:
            got_values.append(e["target_value"])
        elif e.get("value") is not None:
            got_values.append(e["value"])
        elif e.get("control_value") is not None:
            got_values.append(e["control_value"])

    value_ok = False
    if exp_values and len(exp_values) == len(got_values):
        value_ok = all(
            abs(a - b) <= max(1e-4, abs(a) * 1e-6)
            for a, b in zip(exp_values, got_values)
        )

    # FDI 专项：显式目标值模式下不得输出原始值
    original = gt.get("original_value")
    fdi_explicit_ok: Optional[bool] = None
    if case.attack_type == "fdi" and original is not None:
        if exp_values:
            fdi_explicit_ok = value_ok

    return {
        "ioa_set_exact": ioa_exact,
        "value_ok": value_ok,
        "fdi_explicit_ok": fdi_explicit_ok,
        "got_ioas": got_ioas,
        "got_values": got_values,
        "expected_ioas": exp_ioas,
        "expected_values": exp_values,
        "data_event_count": len(data_events),
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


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

    for variant, spec in VARIANTS.items():
        parser = PARSERS[spec["parser"]]
        criteria = StoppingCriteriaList(
            [TerminatorCriteria(backend._tokenizer, "END")]
        )
        for case in cases:
            prompt = build_prompt(variant, case.description, case.parameters)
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

            events, rejected = parser(raw)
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
                    "valid_lines": len(events),
                    "rejected_count": len(rejected),
                    "format_valid": (len(events) > 0 and not rejected),
                    **ev,
                }
            )
            print(
                f"[{variant}] {case.case_id}: tok={generated_tokens} "
                f"stop={stop_reason} valid={len(events)} rej={len(rejected)} "
                f"ioa_exact={ev['ioa_set_exact']} value_ok={ev['value_ok']} "
                f"rep={'Y' if rep else 'N'}",
                flush=True,
            )

    out_path = OUTDIR / "round2_records.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    summary: Dict[str, Any] = {}
    for variant in VARIANTS:
        items = [r for r in results if r["variant"] == variant]
        n = len(items)
        total_lines = sum(r["valid_lines"] + r["rejected_count"] for r in items)
        valid_lines = sum(r["valid_lines"] for r in items)
        rej_lines = sum(r["rejected_count"] for r in items)
        fdi_items = [r for r in items if r["attack_type"] == "fdi"]
        summary[variant] = {
            "case_count": n,
            "format_valid_rate": sum(1 for r in items if r["format_valid"]) / n,
            "valid_line_ratio": valid_lines / total_lines if total_lines else 0.0,
            "rejected_line_ratio": rej_lines / total_lines if total_lines else 0.0,
            "truncation_rate": sum(1 for r in items if r["truncated"]) / n,
            "repetition_rate": sum(1 for r in items if r["repetition"]) / n,
            "ioa_set_exact_rate": sum(1 for r in items if r["ioa_set_exact"]) / n,
            "value_accuracy": sum(1 for r in items if r["value_ok"]) / n,
            "fdi_value_accuracy": (
                sum(1 for r in fdi_items if r["value_ok"]) / len(fdi_items)
                if fdi_items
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

    summary_path = OUTDIR / "round2_summary.json"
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
