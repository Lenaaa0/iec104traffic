import json
from types import SimpleNamespace

import pytest
from scapy.all import wrpcap

from iec104_generation.session_plan import SessionPlan, SessionPlanEvent
from iec104_native.packet_instruction import checked_request
from iec104_native.scripts.build_planner_flow import build_plan_pcap, FixedHeaderProvider
from iec104_native.verify_packet_budget import verify


def test_real_record_counts_and_rejection(tmp_path):
    # Periodic short float information object, SQ=0, one object.
    body = bytes.fromhex("0d01010001000100000000803f00")
    tries = []
    def sample_asdu(type_id):
        tries.append(type_id)
        if len(tries) == 1:
            raise ValueError("candidate rejected")
        return body
    plan = SessionPlan("test", [SessionPlanEvent("monitor_to_control", "I", type_id=13),
                                 SessionPlanEvent("control_to_monitor", "S")])
    packets = []
    for i, size in enumerate([8, 9, 23]):
        packets.extend(build_plan_pcap(plan, header=FixedHeaderProvider("10.1.0.1","10.1.0.2",41000+i,2404),
                        payload=SimpleNamespace(asdu=sample_asdu),
                        sampler=SimpleNamespace(sample=lambda n, _: ([j*.01 for j in range(n)],None)),
                        base_timestamp=1000+i, client_isn=100,server_isn=200,packet_budget=size))
    out = tmp_path / "test.pcap"
    wrpcap(str(out), packets)
    assert verify(out,[8,9,23])["packets"] == 40
    with pytest.raises(ValueError, match="包数不匹配"):
        verify(out,[9,8,23])


@pytest.mark.parametrize("text", ["两条连接32个包", "做4.5个包", "每条20个包，一共3条连接、总共30个包",
                                  "只要七个包", "IEC-104 大概十几个包"])
def test_unsupported_constraints(text):
    with pytest.raises(ValueError):
        checked_request(text, None)
