"""DSL V2 第七轮（定型）实验 —— 确定最终协议与最终 Prompt。

第六轮的决定性结论：

* ``placeholder_noscene``（占位符 few-shot + 结构化输入块，**无场景散文**）
  达到：截断率 0%、重复退化 0%、IOA 集合完全匹配 90%、关键字段完整 100%、
  FDI **显式**目标值 100%（真实，无泄露）。
* ``leak_control`` 证实：FDI **变换策略**变体的 100% 来自输入块泄露答案；
  真实能力是 **0%**（模型输出 34.5 而不是 30.0×3.5=105.0）。
* ``numeric_fewshot`` 严重退化（截断 60%）—— few-shot 里的**具体数值会污染输出**。
* ``placeholder_prose``（散文在前）大幅退化 —— **散文会诱发模型复述与幻觉**。

本轮只回答**两个定型问题**：

Q1  场景散文放在**输入块之后**（紧邻输出位置）是否优于完全去掉？
Q2  保持 V1 的 ``EVENT: <ACTION> <DIR>`` 格式 + 全部 V2 改进，
    与 pipe 格式相比差多少？（隔离「分隔符」这一因素的贡献）

变体：

* ``final_pipe_noscene``  —— pipe + 占位符 few-shot + 输入块（无散文）；
* ``final_pipe_proseafter`` —— pipe + 占位符 few-shot + 输入块 + 散文在后；
* ``final_v1_proseafter`` —— V1 格式 + 同样的 Prompt 改进。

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

V1_CORE = """你是 IEC 60870-5-104 攻击事件规划器。
根据下面的输入，输出**数据事件**。

输出格式（严格遵守，一行一个事件）：
EVENT: <动作> <方向> [IOA=<整数>] [VALUE=<数字>] [TARGET_VALUE=<数字>] [ORIGINAL_VALUE=<数字>] [REC_ID=<编号>] [ROUNDS=<整数>] [GAP_MS=<整数>] [EVENT_COUNT=<整数>] [DURATION_MS=<整数>] [ORIGINATOR=<整数>] [CONTROL_OP=<操作>]

动作只有两个：MEASURE（遥测数据）、COMMAND（控制命令）。
方向只有两个：IN（被控站到控制站，用于遥测）、OUT（控制站到被控站，用于控制命令）。

规则：
1. **第一行必须直接以 EVENT 开头**，不要写任何开场白、说明、标题或编号。
2. 只输出数据事件行，不要输出 START / STOP / ACK 之类的会话控制事件。
3. **只输出「本次输出格式」里列出的键，不要输出任何其他键**；
   某个键的值输入里没给，就不要输出这个键。
4. 所有 IOA 和数值必须从输入中原样抄写：不要沿用示例里的编号，
   不要改小数位，不要把两个数字连在一起，也不要漏掉数字位。
5. 输出完最后一个数据事件后，另起一行写 END，然后立刻停止。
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

PLACEHOLDER_FEWSHOT_V1: Dict[str, str] = {
    "normal": """示例
场景: RTU 正常上报电压遥测。
EVENT: <MEASURE> <IN> IOA=<目标IOA> VALUE=<测量值>
END

示例
场景: RTU 正常上报电流遥测。
EVENT: <MEASURE> <IN> IOA=<目标IOA> VALUE=<测量值>
END
""",
    "fdi": """示例
场景: 攻击者把某个 IOA 的电压遥测从原始值篡改为目标值。
EVENT: <MEASURE> <IN> IOA=<目标IOA> TARGET_VALUE=<篡改后的目标数值> ORIGINAL_VALUE=<原始数值>
END

示例
场景: 攻击者按某个变换策略篡改某个 IOA 的电流遥测。
EVENT: <MEASURE> <IN> IOA=<目标IOA> TARGET_VALUE=<按策略算出的结果> ORIGINAL_VALUE=<原始数值>
END
""",
    "replay": """示例
场景: 从某条历史记录提取遥测并重放若干轮。
EVENT: <MEASURE> <IN> IOA=<历史记录的IOA> REC_ID=<历史记录编号> ROUNDS=<重放轮数>
END

示例
场景: 从某条历史记录提取遥测并重放若干轮。
EVENT: <MEASURE> <IN> IOA=<历史记录的IOA> REC_ID=<历史记录编号> ROUNDS=<重放轮数>
END
""",
    "flood": """示例
场景: 以固定间隔高频发送某个 IOA 的遥测若干次。
EVENT: <MEASURE> <IN> IOA=<目标IOA> VALUE=<测量值> GAP_MS=<间隔毫秒> EVENT_COUNT=<发送次数> DURATION_MS=<持续毫秒>
END

示例
场景: 以固定间隔高频发送某个 IOA 的遥测若干次。
EVENT: <MEASURE> <IN> IOA=<目标IOA> VALUE=<测量值> GAP_MS=<间隔毫秒> EVENT_COUNT=<发送次数> DURATION_MS=<持续毫秒>
END
""",
    "unauthorized": """示例
场景: 未授权主体向某个 IOA 下发单命令。
EVENT: <COMMAND> <OUT> IOA=<目标IOA> VALUE=<控制数值> ORIGINATOR=<发起者地址> CONTROL_OP=SINGLE
END

示例
场景: 未授权主体向某个 IOA 下发单命令。
EVENT: <COMMAND> <OUT> IOA=<目标IOA> VALUE=<控制数值> ORIGINATOR=<发起者地址> CONTROL_OP=SINGLE
END
""",
}


def structured_input_lines(case: Any) -> List[str]:
    """结构化输入块（**不泄露变换结果**）。"""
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


def build_prompt(variant: str, case: Any) -> str:
    """按变体构造 Prompt。"""
    body = TYPED_SPEC.get(case.attack_type, "") + MULTI_NOTE
    desc = case.description
    if case.parameters:
        desc = f"{desc}\n可用参数: {case.parameters}"
    input_block = "本次输入:\n" + "\n".join(structured_input_lines(case))

    if variant == "final_pipe_noscene":
        fs = PLACEHOLDER_FEWSHOT.get(case.attack_type, PLACEHOLDER_FEWSHOT["normal"])
        return f"{PIPE_CORE}\n{body}\n{fs}\n{input_block}\n{FINAL_NOTE}\n"

    if variant == "final_pipe_proseafter":
        fs = PLACEHOLDER_FEWSHOT.get(case.attack_type, PLACEHOLDER_FEWSHOT["normal"])
        return (
            f"{PIPE_CORE}\n{body}\n{fs}\n{input_block}\n"
            f"场景背景（仅供参考，参数以「本次输入」为准）: {desc}\n{FINAL_NOTE}\n"
        )

    if variant == "final_v1_proseafter":
        fs = PLACEHOLDER_FEWSHOT_V1.get(
            case.attack_type, PLACEHOLDER_FEWSHOT_V1["normal"]
        )
        # V1 用尖括号格式 —— 把 TYPED_SPEC 的 pipe 模板转成 V1 模板
        v1_body = (
            body.replace(
                "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>",
                "EVENT: <MEASURE> <IN> IOA=<目标IOA> VALUE=<测量值>",
            )
            .replace(
                "EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>",
                "EVENT: <MEASURE> <IN> IOA=<目标IOA> TARGET_VALUE=<篡改后的目标数值> ORIGINAL_VALUE=<原始数值>",
            )
            .replace(
                "EVENT|MEASURE|IN|IOA=<历史记录的IOA>|REC_ID=<历史记录编号>|ROUNDS=<重放轮数>",
                "EVENT: <MEASURE> <IN> IOA=<历史记录的IOA> REC_ID=<历史记录编号> ROUNDS=<重放轮数>",
            )
            .replace(
                "EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>",
                "EVENT: <MEASURE> <IN> IOA=<目标IOA> VALUE=<测量值> GAP_MS=<间隔毫秒> EVENT_COUNT=<发送次数> DURATION_MS=<持续毫秒>",
            )
            .replace(
                "EVENT|COMMAND|OUT|IOA=<目标IOA>|VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE",
                "EVENT: <COMMAND> <OUT> IOA=<目标IOA> VALUE=<控制数值> ORIGINATOR=<发起者地址> CONTROL_OP=SINGLE",
            )
        )
        return (
            f"{V1_CORE}\n{v1_body}\n{fs}\n{input_block}\n"
            f"场景背景（仅供参考，参数以「本次输入」为准）: {desc}\n{FINAL_NOTE}\n"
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
# 解析器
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


_V1_RE = re.compile(
    r"^EVENT\s*[:：]\s*<([^<>]+)>\s*<([^<>]+)>"
    r"(\s+IOA\s*=\s*(\d+))?"
    r"(\s+VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"(\s+TARGET_VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"(\s+ORIGINAL_VALUE\s*=\s*(-?\d+(?:\.\d+)?))?"
    r"(\s+REC_ID\s*=\s*(\S+))?"
    r"(\s+ROUNDS\s*=\s*(\d+))?"
    r"(\s+GAP_MS\s*=\s*(\d+))?"
    r"(\s+EVENT_COUNT\s*=\s*(\d+))?"
    r"(\s+DURATION_MS\s*=\s*(\d+))?"
    r"(\s+ORIGINATOR\s*=\s*(\d+))?"
    r"(\s+CONTROL_OP\s*=\s*(\S+))?"
    r"\s*$",
    re.IGNORECASE,
)


def parse_v1(text: str) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """解析 V1 格式（严格）。"""
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    noise: List[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if not line or line == "END":
            continue
        m = _V1_RE.match(line)
        if not m:
            if line.upper().startswith("EVENT"):
                rejected.append(raw)
            else:
                noise.append(raw)
            continue
        ev = _blank_event(m.group(1).upper(), m.group(2).upper())
        ev["ioa"] = int(m.group(4)) if m.group(4) else None
        ev["value"] = float(m.group(6)) if m.group(6) else None
        ev["target_value"] = float(m.group(8)) if m.group(8) else None
        ev["original_value"] = float(m.group(10)) if m.group(10) else None
        ev["rec_id"] = m.group(12) if m.group(12) else None
        ev["rounds"] = int(m.group(14)) if m.group(14) else None
        ev["gap_ms"] = int(m.group(16)) if m.group(16) else None
        ev["event_count"] = int(m.group(18)) if m.group(18) else None
        ev["duration_ms"] = int(m.group(20)) if m.group(20) else None
        ev["originator"] = int(m.group(22)) if m.group(22) else None
        ev["control_op"] = m.group(24) if m.group(24) else None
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
        "variant_tag": case.variant,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

VARIANTS = ("final_pipe_noscene", "final_pipe_proseafter", "final_v1_proseafter")
PARSERS = {
    "final_pipe_noscene": parse_pipe,
    "final_pipe_proseafter": parse_pipe,
    "final_v1_proseafter": parse_v1,
}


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
        parser = PARSERS[variant]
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

            events, rejected, noise = parser(raw)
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
                f"rep={'Y' if rep else 'N'}",
                flush=True,
            )

    out_path = OUTDIR / "round7_records.json"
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
            r for r in fdi_items if r["variant_tag"] == "explicit_target_value"
        ]
        fdi_transform = [
            r for r in fdi_items if r["variant_tag"] == "transform_policy"
        ]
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

    summary_path = OUTDIR / "round7_summary.json"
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
