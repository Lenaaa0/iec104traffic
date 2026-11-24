"""P0 Session schema 与数据构建器单元测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "iec104_native/scripts/build_sherlock_generation_dataset_v2.py"
SPEC = importlib.util.spec_from_file_location("build_sherlock_v2", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_session_event_does_not_own_sequence_or_asdu() -> None:
    event = {
        "direction": "control_to_monitor",
        "type": "I",
        "asdu": b"\x0d\x01",
        "relative_session_time": 0.1,
        "interarrival": 0.01,
        "n_s": 7,
        "n_r": 8,
    }
    output = MODULE.session_event_output(event)
    assert output["direction"] == "control_to_monitor"
    assert output["frame_type"] == "I"
    assert output["type_id"] == 13
    assert "n_s" not in output
    assert "n_r" not in output
    assert "asdu" not in output


def test_session_window_metadata_tracks_source_and_session() -> None:
    session = MODULE.SessionRecord(
        source_pcap_id="sample.pcap",
        session_id="sample.pcap:session-1",
        canonical_key=("10.0.0.1", "10.0.0.2", 5000, 2404),
        events=[
            {
                "src": "10.0.0.1",
                "dst": "10.0.0.2",
                "sport": 5000,
                "dport": 2404,
                "direction": "control_to_monitor",
                "type": "S",
                "asdu": b"",
                "relative_session_time": 0.0,
                "interarrival": 0.0,
                "event_index": 0,
            }
        ],
    )
    windows = MODULE.make_windows(session, window_size=16, stride=8)
    assert len(windows) == 1
    metadata = windows[0]["metadata"]
    assert metadata["source_pcap_id"] == "sample.pcap"
    assert metadata["session_id"] == "sample.pcap:session-1"
    assert metadata["window_event_count"] == 1
