"""P0 组流、repair 审计和 Session schema 回归测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from iec104_generation.apdu_encoder import encode_u_frame
from iec104_generation.constants import UFrameFunction

ROOT = Path(__file__).resolve().parents[2]
ASSEMBLER = ROOT / "iec104_native/scripts/assemble_sherlock_flow.py"


def _sample(apdu_hex: str, src: str, dst: str, sport: int, dport: int) -> dict:
    return {
        "packet_id": f"{src}:{sport}-{dst}:{dport}",
        "header": {
            "src": src,
            "dst": dst,
            "proto": 6,
            "sport": sport,
            "dport": dport,
            "apci": apdu_hex[:12],
        },
        "apdu_hex": apdu_hex,
    }


def test_assembler_repair_inserts_startdt_once_and_audits(tmp_path: Path) -> None:
    samples = [
        _sample(encode_u_frame(int(UFrameFunction.STARTDT_ACT)).hex(), "10.0.0.1", "10.0.0.2", 5000, 2404),
        _sample(encode_u_frame(int(UFrameFunction.STARTDT_CON)).hex(), "10.0.0.2", "10.0.0.1", 2404, 5000),
        _sample("680401000200", "10.0.0.1", "10.0.0.2", 5000, 2404),
    ]
    samples_path = tmp_path / "samples.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")
    report_path = tmp_path / "repair.report.json"
    pcap_path = tmp_path / "repair.pcap"

    subprocess.run(
        [
            sys.executable,
            str(ASSEMBLER),
            "--samples",
            str(samples_path),
            "--out",
            str(pcap_path),
            "--report",
            str(report_path),
            "--sequence-mode",
            "repair",
        ],
        check=True,
        cwd=ROOT,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    session = report["sessions"][0]
    assert session["startdt_existing_act"] == 1
    assert session["startdt_existing_con"] == 1
    assert session["startdt_inserted"] is False
    assert all(
        action["field"] != "STARTDT_ACT" and action["field"] != "STARTDT_CON"
        for action in report["repairs"]
    )

    from scapy.all import IP, TCP, PcapReader

    payloads = []
    with PcapReader(str(pcap_path)) as reader:
        for packet in reader:
            if packet.haslayer(TCP):
                payloads.append(bytes(packet[TCP].payload))
    assert payloads.count(bytes.fromhex("680407000000")) == 1
    assert payloads.count(bytes.fromhex("68040b000000")) == 1


def test_assembler_preserves_rejected_record_in_report(tmp_path: Path) -> None:
    samples = [{"packet_id": "bad", "header": {}, "apdu_hex": "not-hex"}]
    samples_path = tmp_path / "samples.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")
    report_path = tmp_path / "preserve.report.json"

    subprocess.run(
        [
            sys.executable,
            str(ASSEMBLER),
            "--samples",
            str(samples_path),
            "--out",
            str(tmp_path / "preserve.pcap"),
            "--report",
            str(report_path),
            "--sequence-mode",
            "preserve",
        ],
        check=True,
        cwd=ROOT,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["rejected_records"] == 1
    assert report["rejected_records"][0]["packet_id"] == "bad"
    assert report["rejected_records"][0]["raw_record"] == samples[0]
