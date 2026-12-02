#!/usr/bin/env python
# coding=utf-8
"""中文指令 → 统一指令模型 → 确定性核对 → 路由到流量生成模型 → 回读校验。

用法::

    python -m iec104_native.scripts.run_instruction \\
        --instruction "请生成5条连接，每条500个包的iec104流量" \\
        --out iec104_native/output/instruction_unified/demo.pcap
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
UNIFIED = ROOT / "iec104_native/output/instruction_unified"
if str(UNIFIED) not in sys.path:
    sys.path.insert(0, str(UNIFIED))

from corpus import prompt  # noqa: E402

# ----------------------------------------------------------------------------
# 确定性证据抽取（生成语义）：只从原文抠“明写”的数字与场景，并做生成侧约束。
# 与 match.py 的 evidence() 一致，但字段名用 type，且 normal 不支持速率/时长。
# ----------------------------------------------------------------------------
NUM = r"[0-9]+|[零〇一二两三四五六七八九十百千万]+"
SESSION = re.compile(rf"({NUM})\s*(?:条|个|组|路)?\s*(?:TCP\s*)?(?:连接|会话)")
PACKET = re.compile(rf"({NUM})\s*(?:个|条|份)?\s*(?:数据包|报文|包)")
POSTFIX = re.compile(rf"(?:包数|包的数量|报文总数|数据包数量)\s*(?:正好|恰好|刚好|总共)?\s*(?:为|是|等于|定为)?\s*({NUM})")
DIGITS = dict(zip("零一二三四五六七八九", range(10)), 两=2, 〇=0)
SCENE = re.compile(r"正常|常规|普通|洪泛|洪水|flood", re.I)
NEGATIVE = re.compile(r"(?:不要|排除|并非|不是)\s*(?:正常|常规|普通|洪泛|洪水|flood)", re.I)
UNRESOLVED = re.compile(
    r"大约|大概|约|上下|左右|至少|至多|不少于|不超过|以上|以下|附近|还是|未定|没定|"
    r"ASDU|APDU|字节|[KMG]?bps|帧|"
    r"[0-9零〇一二两三四五六七八九十百千万]\s*[-~～到至.]\s*[0-9零〇一二两三四五六七八九十百千万]",
    re.I,
)
RATE = [re.compile(rf"每秒\s*({NUM})\s*(?:个)?(?:数据包|包)"),
        re.compile(rf"({NUM})\s*(?:pps|(?:个)?包\s*/\s*秒)", re.I)]
TIME = re.compile(rf"({NUM})\s*(?:秒|s(?![a-z]))", re.I)


def _number(token):
    if token.isdecimal():
        return int(token)
    if all(c in DIGITS for c in token):
        return int("".join(str(DIGITS[c]) for c in token))
    total = section = 0
    digit = None
    for c in token:
        if c in DIGITS:
            digit = DIGITS[c]
        elif c == "万":
            total += (section + (digit or 0)) * 10000
            section, digit = 0, None
        else:
            section += (1 if digit is None else digit) * {"十": 10, "百": 100, "千": 1000}[c]
            digit = None
    return total + section + (digit or 0)


def _normal_count_text(text):
    # A scene/protocol adjective can occur between the count and its noun.
    text = re.sub(r"IEC[ -]?104|一〇四协议", " ", text, flags=re.I)
    return re.sub(r"(?:正常|普通|常规)(?=\s*(?:TCP\s*)?(?:连接|会话|数据包|包))", "", text, flags=re.I)


def evidence(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"IEC[ -]?104|一〇四协议", "", text, flags=re.I)
    if UNRESOLVED.search(text):
        return None, "含近似、范围、未定场景或未支持单位"
    positive = NEGATIVE.sub("", text)
    scenes = {"flood" if m[0].lower() in ("洪泛", "洪水", "flood") else "normal"
              for m in SCENE.finditer(positive)}
    if len(scenes) > 1 or (NEGATIVE.search(text) and not scenes):
        return None, "请明确所需场景"
    fields = {"type": next(iter(scenes), "normal")}
    remaining = _normal_count_text(text) if fields["type"] == "normal" else text
    for field, pats in [("rate_pps", RATE), ("duration_s", [TIME]),
                        ("sessions", [SESSION]), ("packets", [PACKET, POSTFIX])]:
        values = set()
        for pat in pats:
            values.update(_number(m[1]) for m in pat.finditer(remaining))
            remaining = pat.sub(" ", remaining)
        if len(values) > 1 or 0 in values:
            return None, "同一字段有冲突或无效数值"
        if values:
            fields[field] = values.pop()
    residual = re.sub(r"(?<![零〇一二两三四五六七八九十百千万])一(?:份|共|共计|共要|下|起)|每一条", "", remaining)
    if re.search(NUM, residual):
        return None, "有未能确定单位的数值"
    if "sessions" in fields and "packets" in fields:
        each = bool(re.search(r"每(?:一)?条|各(?:有|自|要)|分别|单条", remaining))
        total = bool(re.search(r"共|合计|合起来|加起来|合在一起|全文件|总", remaining))
        if each == total and fields["sessions"] > 1:
            return None, "请明确按每条还是按合计计数"
        fields["scope"] = "each" if each else "total"
    if fields["type"] == "normal" and ("rate_pps" in fields or "duration_s" in fields):
        return None, "normal 流量不支持速率/时长"
    return fields, None


def dispatch_flood(intent, out):
    rate = intent.get("rate_pps")
    dur = intent.get("duration_s")
    pkts = intent.get("packets")
    if rate is not None:
        n = pkts if pkts is not None else (rate * dur if dur else rate)
        return [sys.executable, "-m", "iec104_native.scripts.make_rate_flood",
                "--rate", str(rate), "--packets", str(n), "--sender-only", "--out", out]
    if dur is not None and pkts is not None:
        rate = max(1, pkts // dur)
        return [sys.executable, "-m", "iec104_native.scripts.make_rate_flood",
                "--rate", str(rate), "--packets", str(pkts), "--sender-only", "--out", out]
    if pkts is not None:
        return [sys.executable, "-m", "iec104_native.scripts.make_flood_pcap",
                "--packets", str(pkts), "--out", out]
    raise ValueError("flood 需要速率、或时长+包数、或包数")


def dispatch_normal(params, out):
    from iec104_native.packet_instruction import PacketRequest
    from iec104_native.sandi2.generate import write
    from iec104_native.sandi_peft.generate import Generator
    from iec104_native.sandi_peft.model import load as load_peft

    adapter = str(ROOT / "iec104_native/output/sandi_peft/adapter.pt")
    model, schema = load_peft(adapter, str(ROOT / "models/chatglm2/chatglm2-6b"))
    generator = Generator(model, schema)
    req = PacketRequest(**params)
    out = Path(out)
    write(generator, req.budgets(), 20261115, out,
          out.with_suffix(".report.json"), "peft", None, None)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    defaults: dict
    validate: Callable
    generate: Callable


def validate_normal(params):
    from iec104_native.packet_instruction import PacketRequest

    PacketRequest(**params).budgets()


TASKS = {
    "normal": TaskSpec("iec104.normal", {"sessions": 1, "packets": 32, "scope": "total"},
                       validate_normal, dispatch_normal),
}

# After consuming supported slots, only ordinary request wording may remain.
# This catches new or textual constraints even if the model silently drops them.
NORMAL_WORDS = re.compile(
    r"IEC[ -]?104|一〇四协议|TCP|PCAP|正常|普通|常规|离线|协议|"
    r"不要洪泛|排除洪泛|并非洪泛|不是洪泛|"
    r"请问|请|麻烦|帮我|给我|我想要|我需要|我要|想要|需要|提供|准备|"
    r"生成|生|成|制作|做成|做|来|分成|合在一起|合起来|加起来|加在一起|"
    r"每一条|每条|单条|各自|各有|各要|分别|合计|总共|一共|共计|整个|全文件|总计|"
    r"数据包|抓包|样本|流量|记录|文件|这样的|一份|一下|连接|会话|"
    r"默认|的|把|在|中|里|各|放|有|要|共|包|和|内|吧|谢谢|[\s,，。.!！、:：]+",
    re.I,
)
NORMAL_SUBJECT = re.compile(r"IEC[ -]?104|一〇四协议|正常|普通|常规|抓包|流量|样本|PCAP", re.I)
FOREIGN_FIELD = re.compile(r"HTTP|Modbus|DNS", re.I)
IEC_FIELD = re.compile(r"Type[ _-]?ID|IOA|ASDU|传送原因|公共地址|信息体地址|测点值", re.I)


def normal_request(text, model_query, known, error):
    """Return a validated public request or a structured refusal/clarification."""
    normalized = unicodedata.normalize("NFKC", text)
    if match := FOREIGN_FIELD.search(normalized):
        return {"status": "rejected", "reason": f"{match[0]} 不属于当前 IEC-104 任务支持的协议字段"}
    if match := IEC_FIELD.search(normalized):
        return {"status": "rejected", "reason": f"当前 IEC-104 任务尚不支持指定 {match[0]}"}
    if error:
        status = "needs_clarification" if error.startswith("请明确") else "rejected"
        return {"status": status, "reason": error}
    if not NORMAL_SUBJECT.search(normalized) and not (SESSION.search(normalized) or PACKET.search(normalized)):
        return {"status": "needs_clarification", "reason": "请说明需要生成的任务"}

    remainder = _normal_count_text(normalized)
    for pattern in (SESSION, PACKET, POSTFIX):
        remainder = pattern.sub(" ", remainder)
    unknown = NORMAL_WORDS.sub("", remainder).strip()
    if unknown:
        return {"status": "rejected", "reason": f"当前任务无法识别或满足以下要求：{unknown}"}

    # The original model emits a flat object. Ground its proposed task in the
    # request and take quantities from the user's words before applying defaults.
    if model_query is not None and (not isinstance(model_query, dict) or model_query.get("type") != known["type"]):
        return {"status": "needs_clarification", "reason": "模型识别的任务与指令不一致，请明确任务"}
    task = TASKS[known["type"]]
    explicit = {k: v for k, v in known.items() if k != "type"}
    if "sessions" not in explicit and "packets" in explicit and re.search(r"每(?:一)?条|单条|各有|各自", normalized):
        explicit["scope"] = "each"
    unsupported = explicit.keys() - task.defaults.keys()
    if unsupported:
        return {"status": "rejected", "reason": "任务不支持参数 " + ", ".join(sorted(unsupported))}
    params = {**task.defaults, **explicit}
    try:
        task.validate(params)
    except ValueError as exc:
        return {"status": "rejected", "reason": str(exc)}
    return {"task": task.name, "params": params}


def flood_request(text, known, model_query=None):
    """Build a receipt only for constraints represented by the offline backend."""
    params = {k: v for k, v in known.items() if k != "type"}
    unsupported = params.keys() - {"packets", "duration_s", "rate_pps"}
    if unsupported:
        return {"status": "rejected", "reason": "当前任务不支持参数 " + ", ".join(sorted(unsupported))}

    remainder = unicodedata.normalize("NFKC", text)
    if re.search(r"每(?:一)?条|各自|各有|单条|分别", remainder):
        return {"status": "rejected", "reason": "当前任务不支持按连接计数"}
    if model_query is not None and (not isinstance(model_query, dict) or model_query.get("type") != known["type"]):
        return {"status": "needs_clarification", "reason": "模型识别的任务与指令不一致，请明确任务"}
    remainder = NEGATIVE.sub(" ", remainder)
    for pattern in (*RATE, TIME, PACKET, POSTFIX, SCENE):
        remainder = pattern.sub(" ", remainder)
    remainder = re.sub(r"历时|持续|耗时|速率|时长", "", remainder)
    unknown = NORMAL_WORDS.sub("", remainder).strip()
    if unknown:
        return {"status": "rejected", "reason": f"当前任务无法识别或满足以下要求：{unknown}"}
    if not (params.keys() & {"rate_pps", "packets"}):
        return {"status": "needs_clarification", "reason": "当前离线任务没有默认样本规模，请明确所需样本"}
    if params.keys() == {"duration_s", "rate_pps", "packets"}:
        return {"status": "rejected", "reason": "现有后端不能独立校验这三项约束"}
    return {"task": "iec104.flood", "params": params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out")
    ap.add_argument("--model-path", default=str(ROOT / "models/chatglm2/chatglm2-6b"))
    ap.add_argument("--instruction-peft", default=str(UNIFIED / "adapter"))
    ap.add_argument("--dry-run", action="store_true", help="只解析与路由，不真正生成")
    ap.add_argument("--verbose", action="store_true", help="输出模型原文及参数核对记录")
    args = ap.parse_args()

    from iec104_generation.trafficllm_backend import ChatGLM2Backend

    backend = ChatGLM2Backend(args.model_path, args.instruction_peft,
                              device="cuda", dtype="float16", max_new_tokens=72)
    raw = backend.generate(prompt(args.instruction)).strip()
    del backend
    import gc
    import torch as _torch
    gc.collect()
    _torch.cuda.empty_cache()
    try:
        model_q = None if raw in ("", "null") else json.loads(raw)
    except (ValueError, TypeError):
        model_q = None

    known, known_err = evidence(args.instruction)
    result = {"instruction": args.instruction, "model_raw": raw, "model_query": model_q,
              "evidence": known, "evidence_err": known_err}

    if known is None or known["type"] in TASKS:
        request = normal_request(args.instruction, model_q, known, known_err)
        if "task" in request and not args.dry_run:
            out = args.out or str(UNIFIED / "capture.pcap")
            TASKS[known["type"]].generate(request["params"], out)
            result["generated"] = out
    else:
        request = flood_request(args.instruction, known, model_q)
        if "task" in request and not args.dry_run:
            out = args.out or str(UNIFIED / "capture.pcap")
            cmd = dispatch_flood(known, out)
            subprocess.run(cmd, check=True)
            result["generated"] = out

    result["result"] = request
    print(json.dumps(result if args.verbose else request, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
