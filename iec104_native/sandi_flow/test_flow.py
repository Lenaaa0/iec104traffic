import json
from unittest.mock import Mock

import pytest
from scapy.all import wrpcap

from .generate import make_flow
from .schema import prompt
from .verify import verify_capture


def test_free_generation_uses_own_history_and_exact_budget(tmp_path):
    header=[2,56000,3]
    multi=[0,"R","I",36,3,1,[[15,2.25,0],[16,5.25,0]]]
    ack=[0,"C","S"]
    records=Mock()
    records.generate.side_effect=[json.dumps(header),"oops",json.dumps([multi,ack]),
                                  json.dumps([ack,multi])]
    packets,trace=make_flow(records,11,1700000000,set())
    assert trace["events"]==[multi,ack,ack]
    assert records.generate.call_args.args==(prompt(header,[multi,ack]),)
    path=tmp_path/"sample.pcap"
    wrpcap(str(path),packets)
    verify_capture(path,[11],[trace])
    trace["events"][0][6][0][1]=23
    with pytest.raises(ValueError,match="differs"):
        verify_capture(path,[11],[trace])


def test_no_history_seed_needed_for_minimum_budget():
    backend=Mock()
    backend.generate.return_value="[2,56000,3]"
    packets,trace=make_flow(backend,8,1700000000,set())
    assert len(packets)==8 and not trace["events"]
    assert backend.generate.call_count==1
