"""PCAP-side tests for the v1 tamper pipeline (no GPU required)."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("scapy")
from scapy.all import IP, TCP, rdpcap
from iec104_generation.flow_validator import verify_ip_checksum, verify_tcp_checksum
from iec104_native.tamper.pcap_channel import (chunks, load_capture, target_samples,
                                               write_patched_capture)

ROOT = Path(__file__).resolve().parents[1]
NORMAL = ROOT / "iec104_native/output/sandi_fields/normal-500.pcap"
SKIP = not NORMAL.exists()


@pytest.mark.skipif(SKIP, reason="normal-500.pcap is not present")
def test_channel_parse_and_patch(tmp_path):
    flow, packets, first_i = load_capture(NORMAL)
    assert first_i is not None
    assert len(packets) == 500
    occurrences = target_samples(flow, 302, 36, 50301)
    assert len(occurrences) > 24
    assert [o.t_ms for o in occurrences] == sorted(o.t_ms for o in occurrences)
    assert len(chunks(occurrences, 24)) == 4
    out = tmp_path / "tampered.pcap"
    edits = [{"idx": 0, "value": 123.456}, {"idx": 1, "value": -77.25}]
    applied = write_patched_capture(flow, packets, occurrences, edits, out)
    assert applied == edits
    original = rdpcap(str(NORMAL))
    patched = rdpcap(str(out))
    assert len(original) == len(patched) == 500
    assert [p.time for p in original] == [p.time for p in patched]
    changed = [i for i, (a, b) in enumerate(zip(original, patched)) if bytes(a) != bytes(b)]
    assert changed == [10, 12]
    for index in changed:
        assert verify_ip_checksum(bytes(patched[index][IP]))[0]
        tcp = patched[index][TCP]
        assert verify_tcp_checksum(bytes(patched[index]), patched[index][IP].src,
                                   patched[index][IP].dst)[0]
    flow2, _, _ = load_capture(out)
    occurrence2 = target_samples(flow2, 302, 36, 50301)
    assert occurrence2[0].value == pytest.approx(123.456, abs=1e-3)
    assert occurrence2[1].value == pytest.approx(-77.25, abs=1e-3)


@pytest.mark.skipif(SKIP, reason="normal-500.pcap is not present")
def test_edit_outside_target_list_is_rejected(tmp_path):
    flow, packets, _ = load_capture(NORMAL)
    occurrences = target_samples(flow, 302, 36, 50301)
    with pytest.raises(ValueError):
        write_patched_capture(flow, packets, occurrences, [{"idx": len(occurrences), "value": 1.0}],
                              tmp_path / "bad.pcap")
