"""Run the public CLI, reread each artifact and compare with hand-written budgets."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from iec104_native.verify_packet_budget import verify

CASES = [
    ("one_32", "给我一条 IEC-104 连接，抓包里一共三十二个包。", [32]),
    ("file_32", "请生成32个IEC104数据包，保存在一个PCAP中。", [32]),
    ("ordinary_32", "做一份普通的一〇四协议抓包，包数正好是三十二。", [32]),
    ("total_odd", "一共三十三个包，分给两个会话。", [17, 16]),
    ("each", "帮我生成两条连接，每条二十一包。", [21, 21]),
]

def main():
    out = Path("iec104_native/output/instruction_v1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-failed", action="store_true", help="重试失败项，并重新读盘验证成功项")
    args = parser.parse_args()
    prior_path = out / "acceptance.json"
    previous = {}
    if args.retry_failed and prior_path.exists():
        previous = {r["name"]: r for r in json.loads(prior_path.read_text())}
    rows = []
    for name, instruction, expected in CASES:
        path = out / (name + ".pcap")
        prior = previous.get(name, {})
        if prior.get("passed") and prior.get("instruction") == instruction and path.is_file():
            prior["verification"] = verify(path, expected)
            rows.append(prior)
            continue
        with (out / (name + ".accept.log")).open("w") as log:
            run = subprocess.run([sys.executable, "-m", "iec104_native.scripts.make_demo_pcap",
                                  "--engine", "sherlock", "--instruction", instruction, "--out", str(path)],
                                 stdout=log, stderr=subprocess.STDOUT)
        row = dict(name=name, instruction=instruction, expected=expected, passed=False)
        if run.returncode == 0:
            row["verification"] = verify(path, expected)
            row["passed"] = True
        rows.append(row)
        (out / "acceptance.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(name, row["passed"], flush=True)
    prior_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(not all(row["passed"] for row in rows))

if __name__ == "__main__":
    raise SystemExit(main())
