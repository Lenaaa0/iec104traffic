"""DSL V2 输出格式选型实验（真实 ChatGLM2-6B 推理）。

目的
----
在**真实基座模型**上比较三种候选输出协议：

* ``v1``   —— 当前基线格式 ``EVENT: <ACTION> <DIR> IOA=.. VALUE=..``（对照组）；
* ``pipe`` —— 紧凑分隔符 DSL ``EVENT|MEASURE|IN|IOA=..|VALUE=..``；
* ``jsonl``—— 每行一个 JSON 对象。

同时评估：格式合法率、被拒行率、Token 截断率、重复生成率、
IOA / 数值准确率、停止原因分布。

**本实验只读，不修改任何冻结基线文件**，输出写入
``output/iec104_integration/eventplan_v2_format_selection/``。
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
from iec104_generation.trafficllm_backend import (
    ChatGLM2Backend,
    patch_chatglm_generation,
)

MODEL_PATH = ROOT / "models" / "chatglm2" / "chatglm2-6b"
OUTDIR = ROOT / "output" / "iec104_integration" / "eventplan_v2_format_selection"

MAX_NEW_TOKENS = 200


# ---------------------------------------------------------------------------
# 候选格式定义
# ---------------------------------------------------------------------------

V1_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出一条**结构化的事件计划**。

输出格式（严格遵守，一行一个事件）：
EVENT: <动作> <方向> [IOA=<整数>] [VALUE=<数字>]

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
4. IOA 和 VALUE 必须从**本次场景描述**中原样抄写，不要沿用示例中的编号或数值，
   也不要修改数值的小数位。
"""

V1_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=900 VALUE=111.1
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>

示例2
场景: 攻击者向 SCADA 发送伪造电压遥测，IOA 901。
EVENT: <START> <OUT>
EVENT: <START> <IN>
EVENT: <MEASURE> <IN> IOA=901 VALUE=8888.8
EVENT: <ACK> <OUT>
EVENT: <STOP> <OUT>
EVENT: <STOP> <IN>

现在按同样格式处理下面的场景。"""


PIPE_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
根据攻击场景描述，输出**结构化的事件计划**。

输出格式（严格遵守，每行一个事件）：
EVENT|动作|方向|键=值|键=值

字段用竖线 | 分隔，每个事件行**固定**是：
EVENT|<动作>|<方向>|<键>=<值>|<键>=<值>

动作（只能选这些）：
START=启动传输  STOP=停止传输  MEASURE=遥测  COMMAND=控制命令  INTERROGATE=总召唤  ACK=确认

方向（只能选这些）：
OUT=控制站到被控站  IN=被控站到控制站

键值对（按需给出，不要编造别的键）：
IOA=目标信息对象地址(整数)
VALUE=要发送的业务数值(数字)
TARGET_VALUE=要篡改成的目标数值(数字)
ORIGINAL_VALUE=原始业务数值(数字)
HIST_ID=历史记录编号
ROUNDS=重放轮数(整数)
GAP_MS=发送间隔毫秒(整数)
EVENT_COUNT=发送次数(整数)
DURATION_MS=持续毫秒(整数)
ORIGINATOR=发起者地址(整数)
CONTROL_OP=控制操作(如 SINGLE)
CONTROL_VALUE=控制数值(数字)

规则：
1. 每一行必须用 | 分隔，| 的个数固定是 3 或更多，| 后面紧跟 键=值。
2. 输出完最后一个事件后，另起一行输出 END，然后立刻停止。
3. 只输出事件行和 END，不要写任何解释、标题或编号。
4. 所有 IOA 和数值必须从**本次场景描述**中原样抄写，不要用示例里的编号，
   也不要修改数值的小数位。
"""

PIPE_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
EVENT|START|OUT
EVENT|START|IN
EVENT|MEASURE|IN|IOA=900|VALUE=111.1
EVENT|ACK|OUT
EVENT|STOP|OUT
EVENT|STOP|IN
END

示例2
场景: 攻击者把 IOA 901 的电压遥测篡改为 8888.8。
EVENT|START|OUT
EVENT|START|IN
EVENT|MEASURE|IN|IOA=901|TARGET_VALUE=8888.8
EVENT|ACK|OUT
EVENT|STOP|OUT
EVENT|STOP|IN
END

现在按同样格式处理下面的场景。"""


JSONL_SYSTEM = """你是 IEC 60870-5-104 攻击事件规划器。
根据攻击场景描述，输出**结构化的事件计划**。

输出格式（严格遵守，每行一个 JSON 对象，不要加数组括号）：
{"action": "MEASURE", "direction": "IN", "ioa": 30001, "value": 512.75}

字段说明：
- action: START / STOP / MEASURE / COMMAND / INTERROGATE / ACK
- direction: OUT 或 IN
- ioa: 目标信息对象地址（整数）
- value: 要发送的业务数值（数字）
- target_value: 要篡改成的目标数值（数字）
- original_value: 原始业务数值（数字）
- hist_id: 历史记录编号
- rounds: 重放轮数（整数）
- gap_ms: 发送间隔毫秒（整数）
- event_count: 发送次数（整数）
- duration_ms: 持续毫秒（整数）
- originator: 发起者地址（整数）
- control_op: 控制操作，如 "SINGLE"
- control_value: 控制数值（数字）

规则：
1. 每行必须是一个独立的 JSON 对象，用换行分隔，不要写成数组。
2. 输出完最后一个事件后，另起一行输出 END，然后立刻停止。
3. 只输出 JSON 行和 END，不要写任何解释、标题或编号。
4. 所有 ioa 和数值必须从**本次场景描述**中原样抄写，不要用示例里的编号，
   也不要修改数值的小数位。
"""

JSONL_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
{"action": "START", "direction": "OUT"}
{"action": "START", "direction": "IN"}
{"action": "MEASURE", "direction": "IN", "ioa": 900, "value": 111.1}
{"action": "ACK", "direction": "OUT"}
{"action": "STOP", "direction": "OUT"}
{"action": "STOP", "direction": "IN"}
END

示例2
场景: 攻击者把 IOA 901 的电压遥测篡改为 8888.8。
{"action": "START", "direction": "OUT"}
{"action": "START", "direction": "IN"}
{"action": "MEASURE", "direction": "IN", "ioa": 901, "target_value": 8888.8}
{"action": "ACK", "direction": "OUT"}
{"action": "STOP", "direction": "OUT"}
{"action": "STOP", "direction": "IN"}
END

现在按同样格式处理下面的场景。"""


def build_prompt(fmt: str, description: str, parameters: Optional[str]) -> str:
    """按候选格式构造 Prompt。"""
    if fmt == "v1":
        head, fewshot = V1_SYSTEM, V1_FEWSHOT
    elif fmt == "pipe":
        head, fewshot = PIPE_SYSTEM, PIPE_FEWSHOT
    elif fmt == "jsonl":
        head, fewshot = JSONL_SYSTEM, JSONL_FEWSHOT
    else:
        raise ValueError(f"未知格式: {fmt}")

    desc = description
    if parameters:
        desc = f"{desc}\n可用参数: {parameters}"
    return f"{head}\n\n{fewshot}\n场景: {desc}\n"


# ---------------------------------------------------------------------------
# 停止条件
# ---------------------------------------------------------------------------


class TerminatorCriteria(StoppingCriteria):
    """在生成文本出现终止标记时停止。

    transformers 4.57 的 ``generate()`` 不支持 ``stop_strings``，
    而 ChatGLM2 的 remote code 直接走 ``GenerationMixin.generate``，
    因此这里用 ``StoppingCriteria`` 实现等价的停止语义。
    """

    def __init__(self, tokenizer: Any, terminator: str, tail_tokens: int = 48) -> None:
        self.tokenizer = tokenizer
        self.terminator = terminator
        self.tail_tokens = tail_tokens

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        tail = input_ids[0][-self.tail_tokens :].tolist()
        text = self.tokenizer.decode(tail, skip_special_tokens=True)
        if self.terminator in text:
            return torch.ones(
                input_ids.shape[0], dtype=torch.bool, device=input_ids.device
            )
        return torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )


# ---------------------------------------------------------------------------
# 解析器（各格式的严格解析，不做修复）
# ---------------------------------------------------------------------------

_V1_RE = re.compile(
    r"^EVENT\s*[:：]\s*<([^<>]+)>\s*<([^<>]+)>"
    r"(\s+IOA\s*=\s*(\d+))?(\s+VALUE\s*=\s*(-?\d+(?:\.\d+)?))?\s*$",
    re.IGNORECASE,
)


def parse_v1(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 V1 格式。"""
    events: List[Dict[str, Any]] = []
    rejected: List[str] = []
    for raw in text.splitlines():
        line = raw.strip().strip("`").strip()
        if not line:
            continue
        m = _V1_RE.match(line)
        if not m:
            rejected.append(raw)
            continue
        events.append(
            {
                "action": m.group(1).upper(),
                "direction": m.group(2).upper(),
                "ioa": int(m.group(4)) if m.group(4) else None,
                "value": float(m.group(6)) if m.group(6) else None,
            }
        )
    return events, rejected


def parse_pipe(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 pipe DSL（严格：按 | 切分，段内按首个 = 切分）。"""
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
        event: Dict[str, Any] = {
            "action": action,
            "direction": direction,
            "ioa": None,
            "value": None,
        }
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
            if key == "IOA":
                if not re.fullmatch(r"\d+", val):
                    bad = True
                    break
                event["ioa"] = int(val)
            elif key in ("VALUE", "TARGET_VALUE", "CONTROL_VALUE", "ORIGINAL_VALUE"):
                if not re.fullmatch(r"-?\d+(?:\.\d+)?", val):
                    bad = True
                    break
                event["value"] = float(val)
            else:
                event[key.lower()] = val
        if bad:
            rejected.append(raw)
            continue
        events.append(event)
    return events, rejected


def parse_jsonl(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """解析 JSONL（严格：每行必须是合法 JSON 对象）。"""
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
        events.append(
            {
                "action": str(obj.get("action", "")).upper(),
                "direction": str(obj.get("direction", "")).upper(),
                "ioa": obj.get("ioa"),
                "value": obj.get("value"),
                **{
                    k: v
                    for k, v in obj.items()
                    if k not in ("action", "direction", "ioa", "value")
                },
            }
        )
    return events, rejected


PARSERS = {"v1": parse_v1, "pipe": parse_pipe, "jsonl": parse_jsonl}


# ---------------------------------------------------------------------------
# 重复检测
# ---------------------------------------------------------------------------


def detect_repetition(
    text: str, min_period: int = 2, min_repeats: int = 8
) -> Optional[Dict[str, Any]]:
    """检测输出尾部的字符级重复退化。"""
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

    for fmt in ("v1", "pipe", "jsonl"):
        terminator = "END" if fmt != "v1" else None
        criteria = (
            StoppingCriteriaList(
                [TerminatorCriteria(backend._tokenizer, terminator)]
            )
            if terminator
            else None
        )
        for case in cases:
            prompt = build_prompt(fmt, case.description, case.parameters)
            inputs = backend._model.build_inputs(
                backend._tokenizer, prompt, history=[]
            )
            prompt_tokens = int(inputs["input_ids"].shape[1])

            params: Dict[str, Any] = {
                "max_new_tokens": MAX_NEW_TOKENS,
                "num_beams": 1,
                "do_sample": False,
                "top_p": 1.0,
                "temperature": 1.0,
            }
            if criteria is not None:
                params["stopping_criteria"] = criteria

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
            if terminator and terminator in raw:
                stop_reason = "terminator"

            events, rejected = PARSERS[fmt](raw)
            rep = detect_repetition(raw)

            gt = case.ground_truth
            exp_ioas = list(gt.get("expected_ioas", []))
            exp_values = list(gt.get("expected_values", []))
            got_ioas = [e["ioa"] for e in events if e.get("ioa") is not None]
            got_values = [e["value"] for e in events if e.get("value") is not None]

            ioa_exact = bool(exp_ioas) and set(got_ioas) == set(exp_ioas)
            value_ok = (
                len(exp_values) == len(got_values)
                and all(
                    abs(a - b) <= max(1e-4, abs(a) * 1e-6)
                    for a, b in zip(exp_values, got_values)
                )
            ) if exp_values and got_values else False

            results.append(
                {
                    "format": fmt,
                    "case_id": case.case_id,
                    "attack_type": case.attack_type,
                    "variant": case.variant,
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
                    "ioa_set_exact": ioa_exact,
                    "value_ok": value_ok,
                    "expected_ioas": exp_ioas,
                    "expected_values": exp_values,
                    "got_ioas": got_ioas,
                    "got_values": got_values,
                }
            )
            print(
                f"[{fmt}] {case.case_id}: tok={generated_tokens} "
                f"stop={stop_reason} valid={len(events)} rej={len(rejected)} "
                f"ioa_exact={ioa_exact} value_ok={value_ok} "
                f"rep={'Y' if rep else 'N'}",
                flush=True,
            )

    out_path = OUTDIR / "format_selection_records.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    summary: Dict[str, Any] = {}
    for fmt in ("v1", "pipe", "jsonl"):
        items = [r for r in results if r["format"] == fmt]
        n = len(items)
        total_lines = sum(r["valid_lines"] + r["rejected_count"] for r in items)
        valid_lines = sum(r["valid_lines"] for r in items)
        rej_lines = sum(r["rejected_count"] for r in items)
        summary[fmt] = {
            "case_count": n,
            "format_valid_rate": sum(1 for r in items if r["format_valid"]) / n,
            "valid_line_ratio": valid_lines / total_lines if total_lines else 0.0,
            "rejected_line_ratio": rej_lines / total_lines if total_lines else 0.0,
            "truncation_rate": sum(1 for r in items if r["truncated"]) / n,
            "repetition_rate": sum(1 for r in items if r["repetition"]) / n,
            "ioa_set_exact_rate": sum(1 for r in items if r["ioa_set_exact"]) / n,
            "value_accuracy": sum(1 for r in items if r["value_ok"]) / n,
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in items) / n,
            "mean_generated_tokens": sum(r["generated_tokens"] for r in items) / n,
            "mean_latency_seconds": sum(r["latency_seconds"] for r in items) / n,
            "stop_reasons": {
                reason: sum(1 for r in items if r["stop_reason"] == reason)
                for reason in sorted({r["stop_reason"] for r in items})
            },
            "per_attack_value_accuracy": {
                at: (
                    sum(1 for r in items if r["attack_type"] == at and r["value_ok"])
                    / max(1, sum(1 for r in items if r["attack_type"] == at))
                )
                for at in sorted({r["attack_type"] for r in items})
            },
        }

    summary_path = OUTDIR / "format_selection_summary.json"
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
