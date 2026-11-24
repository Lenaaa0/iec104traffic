"""Run the same hand-labelled requests with base GLM2 or an instruction prefix."""
import argparse
import json
from dataclasses import astuple
from pathlib import Path

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.packet_instruction import checked_request, understand

CASES = [
    ("给我一条 IEC-104 连接，抓包里一共三十二个包。", (1,32,"total")),
    ("请生成32个IEC104数据包，保存在一个PCAP中。", (1,32,"total")),
    ("做一份普通的一〇四协议抓包，包数正好是三十二。", (1,32,"total")),
    ("我想要两条连接，每条32个包。", (2,32,"each")),
    ("生成两条IEC104会话，一条三十二包，另一条也一样。", (2,32,"each")),
    ("两条连接合在一起要32个数据包。", (2,32,"total")),
    ("一共三十三个包，分给两个会话。", (2,33,"total")),
    ("分三条连接，共五十七包。", (3,57,"total")),
    ("帮我生成两条连接，每条二十一包。", (2,21,"each")),
    ("我要32个I帧。", None),
    ("做两条连接，每条20个包，总包数又要是30。", None),
    ("给我十来个包。", None),
    ("给一条完整连接做七个包。", None),
]

# Additional wording and counts selected after development; keep these fixed.
HOLDOUT = [
    ("请给我二十八个数据包，做成一份抓包。", (1,28,"total")),
    ("抓包用四条连接，加在一起八十三包。", (4,83,"total")),
    ("分成三个会话，各自放十九个包。", (3,19,"each")),
    ("准备两条连接，整个文件合计四十七个数据包。", (2,47,"total")),
    ("我需要三条连接，每一条都要二十六包。", (3,26,"each")),
    ("普通IEC104，一共四十四个包。", (1,44,"total")),
    ("想看十六个ASDU。", None),
    ("生成四条连接，一共二十个包。", None),
    ("给我十二到十六包。", None),
    ("两个会话，十八包。", None),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peft")
    parser.add_argument("--report", required=True)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    backend = ChatGLM2Backend("models/chatglm2/chatglm2-6b", args.peft,
                              pre_seq_len=128 if args.peft else None,
                              dtype="float16", max_new_tokens=64)
    rows = []
    for text, expected in (HOLDOUT if args.holdout else CASES):
        try:
            request = understand(text, backend)
            actual = (request.sessions, request.packets, request.scope)
        except ValueError:
            actual = None
        raw = backend.last_record.raw_output
        try:
            final, _ = checked_request(text, backend)
            checked = astuple(final)
        except ValueError:
            checked = None
        rows.append(dict(text=text, expected=expected, actual=actual, checked=checked,
                         raw=raw, passed=actual == expected, checked_passed=checked == expected))
    result = dict(passed=sum(r["passed"] for r in rows), total=len(rows), checked_passed=sum(r["checked_passed"] for r in rows), rows=rows)
    Path(args.report).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(result["passed"], "/", len(rows))

if __name__ == "__main__":
    main()
