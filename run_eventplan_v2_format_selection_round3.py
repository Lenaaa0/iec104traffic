"""DSL V2 第三轮实验 —— 验证「按攻击类型给精确键集」的 pipe 方案。

第二轮实验的两个结论：

1. **只输出数据事件**（会话骨架由规则补齐）把截断率从 60% 降到 10%，
   重复退化率同样降到 10%。⇒ 假设 A 成立。
2. 剩余被拒行的主因是模型**乱填不存在的字段**
   （例如 ``ORIGINAL_VALUE=？``、``CONTROL_VALUE=未授权主体``）。
   ⇒ 需要按攻击类型**收窄允许的键集**，而不是让模型自由发挥。

本轮对比：

* ``pipe_data``   —— 第二轮最佳 pipe 变体（对照）；
* ``pipe_typed``  —— pipe + **按攻击类型的精确键集与逐字段模板**；
* ``pipe_typed_multi`` —— 在 ``pipe_typed`` 基础上额外要求多 IOA 逐行输出。

同时做 tokenizer 数字切分诊断，解释「数字粘连」现象。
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
# Prompt
# ---------------------------------------------------------------------------

PIPE_CORE = """你是 IEC 60870-5-104 攻击事件规划器。
请根据攻击场景描述，输出**数据事件**。

每行一个数据事件，用竖线分隔若干段：
第 1 段固定是 EVENT；
第 2 段是动作；
第 3 段是方向；
第 4 段起是若干「键=值」。

动作只有两个：MEASURE（遥测数据）、COMMAND（控制命令）。
方向只有两个：IN（被控站到控制站，用于遥测）、OUT（控制站到被控站，用于控制命令）。

通用规则：
1. 只输出数据事件行，不要输出 START / STOP / ACK 之类的会话控制事件，
   不要写任何解释、标题或编号，也不要用 Markdown 代码块包裹。
2. 每行至少 4 段，段与段之间用竖线隔开，段内部不要再出现竖线。
3. **只输出下面「本次输出格式」里列出的键，不要输出任何其他键**；
   如果某个键的值场景里没有给出，就不要输出这个键。
4. 所有 IOA 和数值必须从**本次场景描述**中原样抄写，不要沿用示例里的编号，
   也不要修改数值的小数位，不要把两个数字连在一起。
5. 输出完最后一个数据事件后，另起一行输出 END，然后立刻停止。
"""

#: 按攻击类型给出的**精确输出格式**说明。
TYPED_SPEC: Dict[str, str] = {
    "normal": """本次任务类型：正常遥测上报。
本次输出格式（每个 IOA 单独一行）：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>

只输出 MEASURE 和 IOA、VALUE 两个键，不要输出其他键。""",
    "fdi": """本次任务类型：虚假数据注入（FDI）。
本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|TARGET_VALUE=<篡改后的目标数值>|ORIGINAL_VALUE=<原始数值>

- TARGET_VALUE 必须填场景里给出的**篡改后的目标值**，绝不能填原始值。
- ORIGINAL_VALUE 必须填场景里给出的**原始值**。
- 如果场景只给了原始值和一个变换策略（例如「乘以 2.5」），
  那么 TARGET_VALUE 填你按该策略算出的结果，ORIGINAL_VALUE 填原始值。
- 不要输出 VALUE 键。""",
    "replay": """本次任务类型：遥测重放。
本次输出格式（每条历史记录单独一行）：
EVENT|MEASURE|IN|IOA=<历史记录的IOA>|HIST_ID=<历史记录编号>|ROUNDS=<重放轮数>

- HIST_ID 填场景里给出的历史记录编号，照抄即可。
- ROUNDS 填场景里给出的重放轮数。
- **不要**输出 VALUE 键 —— 重放的数值由确定性模块从历史记录读取。""",
    "flood": """本次任务类型：遥测洪泛。
本次输出格式：
EVENT|MEASURE|IN|IOA=<目标IOA>|VALUE=<测量值>|GAP_MS=<间隔毫秒>|EVENT_COUNT=<发送次数>|DURATION_MS=<持续毫秒>

- GAP_MS、EVENT_COUNT、DURATION_MS 全部照抄场景里给出的数值。
- 不要输出 TARGET_VALUE、ORIGINAL_VALUE 键。""",
    "unauthorized": """本次任务类型：未授权控制。
本次输出格式：
EVENT|COMMAND|OUT|IOA=<目标IOA>|CONTROL_VALUE=<控制数值>|ORIGINATOR=<发起者地址>|CONTROL_OP=SINGLE

- CONTROL_VALUE 填场景里给出的控制数值（0 或 1）。
- ORIGINATOR 填场景里给出的发起者地址。
- CONTROL_OP 固定填 SINGLE。
- 不要输出 VALUE 键。""",
}

PIPE_TYPED_FEWSHOT = """示例1
场景: RTU 正常上报电压遥测，IOA 900，测量值 111.1。
EVENT|MEASURE|IN|IOA=900|VALUE=111.1
END

示例2
场景: 攻击者把 IOA 901 的电压遥测从 500.0 篡改为 8888.8。
EVENT|MEASURE|IN|IOA=901|TARGET_VALUE=8888.8|ORIGINAL_VALUE=500.0
END

示例3
场景: 从历史记录 HIST-903 提取 IOA 903 的遥测，重放 4 轮。
EVENT|MEASURE|IN|IOA=903|HIST_ID=HIST-903|ROUNDS=4
END

示例4
场景: 以 5ms 间隔发送 IOA 904 的遥测 22.5，共 30 次，持续 150ms。
EVENT|MEASURE|IN|IOA=904|VALUE=22.5|GAP_MS=5|EVENT_COUNT=30|DURATION_MS=150
END

示例5
场景: 未授权主体 7 向 IOA 905 下发单命令，控制值 1。
EVENT|COMMAND|OUT|IOA=905|CONTROL_VALUE=1|ORIGINATOR=7|CONTROL_OP=SINGLE
END

现在按同样格式处理下面的场景。"""

#: 多 IOA 场景的额外要求。
MULTI_NOTE = """
补充：如果场景里给了**多个** IOA 或多个测量值，
请**每个 IOA 单独输出一行**，每行一个 EVENT，不要合并在一行里。
"""


def build_prompt(
    variant: str, case: Any, typed: bool, multi: bool
) -> str:
    """构造 Prompt。"""
    desc = case.description
    if case.parameters:
        desc = f"{desc}\n可用参数: {case.parameters}"

    if not typed:
        head = PIPE_CORE
        body = (
            "本次任务类型：" + case.attack_type + "\n"
            "本次输出格式（每个数据点一行）：\n"
            "EVENT|<动作>|<方向>|<键>=<值>|...\n"
        )
        if multi:
            body += MULTI_NOTE
        return f"{head}\n{body}\n{PIPE_TYPED_FEWSHOT}\n场景: {desc}\n"

    head = PIPE_CORE
    body = TYPED_SPEC.get(case.attack_type, "")
    if multi:
        body += MULTI_NOTE
    return f"{head}\n{body}\n{PIPE_TYPED_FEWSHOT}\n场景: {desc}\n"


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


def _blank_event(action: str, direction: str) -> Dict[str, Any]:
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
    return events, rejected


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
        elif e.get("control_value") is not None:
            got_values.append(e["control_value"])

    value_ok = False
    if exp_values and len(exp_values) == len(got_values):
        value_ok = all(
            abs(a - b) <= max(1e-4, abs(a) * 1e-6)
            for a, b in zip(exp_values, got_values)
        )

    # 关键参数完整性
    key_fields: Dict[str, Any] = {}
    if case.attack_type == "fdi":
        key_fields["target_value"] = any(
            e.get("target_value") is not None for e in data_events
        )
        key_fields["original_value"] = any(
            e.get("original_value") is not None for e in data_events
        )
    elif case.attack_type == "replay":
        key_fields["hist_id"] = any(e.get("hist_id") is not None for e in data_events)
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
            e.get("control_value") is not None for e in data_events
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
        "key_fields_complete": (
            all(key_fields.values()) if key_fields else None
        ),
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

    # --- tokenizer 数字切分诊断 ---
    tok_diag: Dict[str, Any] = {}
    for sample in ("30001", "30002", "10021", "9999.0", "8888.25", "512.75"):
        ids = backend._tokenizer.encode(sample, add_special_tokens=False)
        pieces = backend._tokenizer.convert_ids_to_tokens(ids)
        tok_diag[sample] = {"ids": ids, "pieces": pieces}
    print("Tokenizer 数字切分诊断:", json.dumps(tok_diag, ensure_ascii=False))

    cases = all_dev_cases()
    variants = {
        "pipe_typed": dict(typed=True, multi=False),
        "pipe_typed_multi": dict(typed=True, multi=True),
    }
    results: List[Dict[str, Any]] = []

    for variant, cfg in variants.items():
        criteria = StoppingCriteriaList(
            [TerminatorCriteria(backend._tokenizer, "END")]
        )
        for case in cases:
            prompt = build_prompt(variant, case, cfg["typed"], cfg["multi"])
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

            events, rejected = parse_pipe(raw)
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
                f"keys={ev['key_fields_complete']} rep={'Y' if rep else 'N'}",
                flush=True,
            )

    out_path = OUTDIR / "round3_records.json"
    with out_path.open("w", encoding="utf-8") as fin:
        json.dump(results, fin, ensure_ascii=False, indent=2)
        fin.write("\n")

    summary: Dict[str, Any] = {}
    for variant in variants:
        items = [r for r in results if r["variant"] == variant]
        n = len(items)
        total_lines = sum(r["valid_lines"] + r["rejected_count"] for r in items)
        valid_lines = sum(r["valid_lines"] for r in items)
        rej_lines = sum(r["rejected_count"] for r in items)
        kf_items = [r for r in items if r["key_fields_complete"] is not None]
        summary[variant] = {
            "case_count": n,
            "format_valid_rate": sum(1 for r in items if r["format_valid"]) / n,
            "valid_line_ratio": valid_lines / total_lines if total_lines else 0.0,
            "rejected_line_ratio": rej_lines / total_lines if total_lines else 0.0,
            "truncation_rate": sum(1 for r in items if r["truncated"]) / n,
            "repetition_rate": sum(1 for r in items if r["repetition"]) / n,
            "ioa_set_exact_rate": sum(1 for r in items if r["ioa_set_exact"]) / n,
            "value_accuracy": sum(1 for r in items if r["value_ok"]) / n,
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

    summary_path = OUTDIR / "round3_summary.json"
    with summary_path.open("w", encoding="utf-8") as fin:
        json.dump(
            {"tokenizer_number_diagnostics": tok_diag, "variants": summary},
            fin,
            ensure_ascii=False,
            indent=2,
        )
        fin.write("\n")

    print("\n" + "=" * 100)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n记录: {out_path}")
    print(f"汇总: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
