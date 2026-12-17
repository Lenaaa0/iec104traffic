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
from iec104_native.shared_scene import DEFAULT_ADAPTER, DEFAULT_MODEL, flood_controls

# ----------------------------------------------------------------------------
# 确定性证据抽取（生成语义）：只从原文抠“明写”的数字与场景，并做生成侧约束。
# 与 match.py 的 evidence() 一致，但字段名用 type，且 normal 不支持速率/时长。
# ----------------------------------------------------------------------------
NUM = r"[0-9]+|[零〇一二两三四五六七八九十百千万]+"
SESSION = re.compile(rf"({NUM})\s*(?:条|个|组|路)?\s*(?:TCP\s*)?(?:连接|会话)")
PACKET = re.compile(rf"({NUM})\s*(?:个|条|份)?\s*(?:数据包|报文|包)")
POSTFIX = re.compile(rf"(?:包数|包的数量|报文总数|数据包数量)\s*(?:正好|恰好|刚好|总共)?\s*(?:为|是|等于|定为)?\s*({NUM})")
DIGITS = dict(zip("零一二三四五六七八九", range(10)), 两=2, 〇=0)
SCENE = re.compile(r"正常|常规|普通|洪泛|洪水|flood|端口扫描|扫描", re.I)
NEGATIVE = re.compile(r"(?:不要|排除|并非|不是)\s*(?:正常|常规|普通|洪泛|洪水|flood|端口扫描|扫描)", re.I)
TARGET = re.compile(rf"({NUM})\s*(?:台|个|路)?\s*(?:主机|服务器|目标|IP)", re.I)
PORT = re.compile(rf"({NUM})\s*(?:个)?\s*端口", re.I)
ROUNDS = re.compile(rf"({NUM})\s*轮", re.I)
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
    def scene(m):
        word = m[0].lower()
        if word in ("洪泛", "洪水", "flood"):
            return "flood"
        if "扫描" in word:
            return "portscan"
        return "normal"
    scenes = {scene(m) for m in SCENE.finditer(positive)}
    if len(scenes) > 1 or (NEGATIVE.search(text) and not scenes):
        return None, "请明确所需场景"
    fields = {"type": next(iter(scenes), "normal")}
    remaining = _normal_count_text(text) if fields["type"] == "normal" else text
    for field, pats in [("rate_pps", RATE), ("duration_s", [TIME]),
                        ("sessions", [SESSION]), ("packets", [PACKET, POSTFIX]),
                        ("targets", [TARGET]), ("ports", [PORT]),
                        ("rounds", [ROUNDS])]:
        values = set()
        for pat in pats:
            values.update(_number(m[1]) for m in pat.finditer(remaining))
            remaining = pat.sub(" ", remaining)
        if len(values) > 1 or 0 in values:
            return None, "同一字段有冲突或无效数值"
        if values:
            fields[field] = values.pop()
    residual = re.sub(r"(?<![零〇一二两三四五六七八九十百千万])一(?:份|共|共计|共要|下|起|次|回)|每一条", "", remaining)
    if re.search(NUM, residual):
        return None, "有未能确定单位的数值"
    if ("sessions" in fields and "packets" in fields) or ("targets" in fields and "ports" in fields):
        each = bool(re.search(r"每(?:一)?(?:条|台|个)|各(?:有|自|要)|分别|单条", remaining))
        total = bool(re.search(r"共|合计|合起来|加起来|合在一起|全文件|总", remaining))
        count_key = "targets" if "targets" in fields else "sessions"
        if each == total and fields[count_key] > 1:
            if count_key == "sessions":
                return None, "请明确按每条还是按合计计数"
            return None, "请明确按每个目标还是按合计计数"
        fields["scope"] = "each" if each else "total"
    if fields["type"] == "normal" and ("rate_pps" in fields or "duration_s" in fields):
        return None, "normal 流量不支持速率/时长"
    return fields, None


def dispatch_flood(intent, out, *, adapter=DEFAULT_ADAPTER, model_path=DEFAULT_MODEL, seed=927):
    pkts, rate = flood_controls(intent)
    options = ["--adapter", str(adapter), "--model-path", str(model_path), "--seed", str(seed)]
    if rate is not None:
        return [sys.executable, "-m", "iec104_native.scripts.make_rate_flood",
                "--rate", str(rate), "--packets", str(pkts), "--sender-only", "--out", str(out), *options]
    return [sys.executable, "-m", "iec104_native.scripts.make_flood_pcap",
            "--sessions", "1", "--packets", str(pkts), "--out", str(out), *options]


def dispatch_portscan(params, out, seed=927):
    return [sys.executable, "-m", "iec104_native.scripts.make_portscan_pcap",
            "--ports", str(params["ports"]), "--targets", str(params["targets"]),
            "--scope", params["scope"], "--rounds", str(params["rounds"]),
            "--out", out, "--seed", str(seed)]


def dispatch_normal(params, out, **options):
    from iec104_native.shared_scene import generate_full

    return generate_full("normal", out=out, **params, **options)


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
    r"每一条|每条|每台|每个|单条|各自|各有|各要|分别|合计|总共|一共|共计|整个|全文件|总计|"
    r"数据包|抓包|样本|流量|记录|文件|这样的|一份|一下|连接|会话|端口|主机|服务器|目标|"
    r"默认|的|把|在|中|里|各|放|有|要|共|包|和|内|吧|谢谢|一次|一回|用|每轮|[\s,，。.!！、:：]+",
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
    try:
        flood_controls(params)
    except ValueError as exc:
        return {"status": "rejected", "reason": str(exc)}
    return {"task": "iec104.flood", "params": params}


def validate_portscan(params):
    for key in ("targets", "ports", "rounds"):
        if type(params[key]) is not int:
            raise ValueError("目标数、端口数和轮数必须是正整数")
    if params["targets"] < 1 or params["ports"] < 1 or params["rounds"] < 1 \
            or params["scope"] not in ("each", "total"):
        raise ValueError("无效的目标数、端口数、轮数或计数范围")
    if params["rounds"] > 50:
        raise ValueError("扫描轮数超过生成器上限")
    if params["scope"] == "total":
        per_target, _ = divmod(params["ports"], params["targets"])
        if per_target < 1:
            raise ValueError("每个目标至少分配 1 个端口")


def portscan_request(text, known, model_query=None):
    """端口扫描只按端口数与主机数计数，交付 SYN 扫描 PCAP。"""
    normalized = unicodedata.normalize("NFKC", text)
    if match := FOREIGN_FIELD.search(normalized):
        return {"status": "rejected", "reason": f"{match[0]} 不属于当前 IEC-104 任务支持的协议字段"}
    if known is None:
        return {"status": "needs_clarification", "reason": "请明确端口扫描的目标数与端口数"}
    params = {k: v for k, v in known.items() if k != "type"}
    if "sessions" in params:
        return {"status": "rejected", "reason": "端口扫描任务不支持按连接计数"}
    if "packets" in params:
        return {"status": "rejected", "reason": "端口扫描任务按端口数计数，不支持按包数计数"}
    unsupported = params.keys() - {"ports", "targets", "scope", "rounds"}
    if unsupported:
        return {"status": "rejected", "reason": "当前任务不支持参数 " + ", ".join(sorted(unsupported))}
    # 指令适配器目前只训练过 normal/flood，对端口扫描指令必然输出不一致；
    # 场景词与数量由确定性证据负责，模型输出只作旁证，待适配器补训
    # portscan 后恢复“任务不一致请明确”的一致性检查。
    remainder = re.sub(r"IEC[ -]?104|一〇四协议", " ", normalized, flags=re.I)
    remainder = NEGATIVE.sub(" ", remainder)
    # 先消费带数量的模式，SCENE 最后消费，避免把“扫描”相关的复合词提前拆掉。
    for pattern in (TARGET, PORT, ROUNDS, SESSION, PACKET, POSTFIX, *RATE, TIME, SCENE):
        remainder = pattern.sub(" ", remainder)
    unknown = NORMAL_WORDS.sub("", remainder).strip()
    if unknown:
        return {"status": "rejected", "reason": f"当前任务无法识别或满足以下要求：{unknown}"}
    params = {**{"targets": 1, "rounds": 1,
                 "ports": 1000, "scope": "total"}, **params}
    try:
        validate_portscan(params)
    except ValueError as exc:
        return {"status": "rejected", "reason": str(exc)}
    return {"task": "iec104.portscan", "params": params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out")
    ap.add_argument("--model-path", default=str(ROOT / "models/chatglm2/chatglm2-6b"))
    ap.add_argument("--instruction-device", choices=("cuda", "cpu"), default="cuda", help="中文解析模型运行设备；流量模型仍使用GPU")
    ap.add_argument("--instruction-peft", default=str(UNIFIED / "adapter"))
    ap.add_argument("--traffic-peft", default=str(DEFAULT_ADAPTER), help="normal/flood 共用的场景逐字段权重")
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--dry-run", action="store_true", help="只解析与路由，不真正生成")
    ap.add_argument("--verbose", action="store_true", help="输出模型原文及参数核对记录")
    args = ap.parse_args()

    from iec104_generation.trafficllm_backend import ChatGLM2Backend

    backend = ChatGLM2Backend(args.model_path, args.instruction_peft,
                              device=args.instruction_device, dtype="bfloat16" if args.instruction_device == "cpu" else "float16", max_new_tokens=72)
    raw = backend.generate(prompt(args.instruction)).strip()
    backend.unload()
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
            TASKS[known["type"]].generate(request["params"], out, adapter=args.traffic_peft,
                                          model_path=args.model_path, seed=args.seed,
                                          instruction=args.instruction)
            result["generated"] = out
    elif known["type"] == "portscan":
        request = portscan_request(args.instruction, known, model_q)
        if "task" in request and not args.dry_run:
            out = args.out or str(UNIFIED / "capture.pcap")
            cmd = dispatch_portscan(request["params"], out, args.seed)
            subprocess.run(cmd, check=True)
            result["generated"] = out
    else:
        request = flood_request(args.instruction, known, model_q)
        if "task" in request and not args.dry_run:
            out = args.out or str(UNIFIED / "capture.pcap")
            cmd = dispatch_flood(request["params"], out, adapter=args.traffic_peft,
                                 model_path=args.model_path, seed=args.seed)
            subprocess.run(cmd, check=True)
            result["generated"] = out

    if "generated" in result:
        from iec104_native.offline_receipt import verify_capture
        report_path = Path(result["generated"]).with_suffix(".report.json")
        report = json.loads(report_path.read_text())
        report["instruction_parse"] = dict(instruction=args.instruction, model_raw=raw,
                                            model_query=model_q, evidence=known, request=request,
                                            instruction_adapter=args.instruction_peft)
        receipt = verify_capture(result["generated"], request, known, model_q, report)
        report["offline_delivery"] = receipt
        result["delivery"] = {k: v for k,v in receipt.items() if k != "summary"}
        pending = report_path.with_suffix(".json.pending")
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        pending.replace(report_path)
        result["report"] = str(report_path)
        if "checkpoint" in report:
            result["checkpoint"] = report["checkpoint"]
    result["result"] = request
    public = result if args.verbose else request
    if result.get("delivery", {}).get("status", "matched") != "matched" and not args.verbose:
        public = dict(request, delivery=result["delivery"])
    print(json.dumps(public, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
