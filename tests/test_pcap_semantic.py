"""Score serialized hand-authored packets, not the generator's own objects."""
import pytest
from scapy.all import wrpcap
from iec104_native.evaluation.semantic import evaluate_pcap
from iec104_native.scripts.accept_semantic import case_definitions

CASES=case_definitions()

@pytest.mark.parametrize('name',list(CASES))
def test_controls(name,tmp_path):
    ps,rule,mode=CASES[name]
    path=tmp_path/'input.pcap';wrpcap(str(path),ps);r=evaluate_pcap(path,profile={'clock_response':'echo'} if name=='bad_clock_response' else None)
    if rule:assert rule in {d['rule'] for d in r['diagnostics']}
    if mode in ('good','sender','partial'):
        assert not r['errors'],r['errors']
        assert r['semantic']['rate_percent']==100
    if mode=='good':assert r['interaction']['rate_percent']==100
    if mode=='sender':assert r['interaction']['rate_percent'] is None
    if mode=='bad':
        assert rule in {d['rule'] for d in r['errors']}
        assert r['semantic']['failed'] or r['interaction']['failed']
    if mode=='unknown':assert not r['acceptance']['eligible']


def test_message_union_and_unknown_coverage(tmp_path):
    from iec104_native.scripts.accept_semantic import packets,apdu
    # First message has two semantic failures but is counted only once.
    events=[(1,apdu(0,0,cot=6,body=b'\x03')),(1,apdu(1,0)),(1,apdu(2,0,200))]
    path=tmp_path/'union.pcap';wrpcap(str(path),packets(events,False))
    r=evaluate_pcap(path)
    assert r['semantic']['failed']==1
    assert r['semantic']['passed']==1
    assert r['semantic']['unknown']==1
    assert r['semantic']['rate_percent']==50
    assert abs(r['semantic']['coverage_percent']-200/3)<1e-5
    assert not r['acceptance']['semantic_over_90']


def test_no_iec104_has_no_score(tmp_path):
    from scapy.all import Ether,IP,TCP
    p=tmp_path/'scan.pcap';wrpcap(str(p),[Ether(src='02:00:00:00:00:01',dst='02:00:00:00:00:02')/IP()/TCP(dport=80,flags='S')])
    r=evaluate_pcap(p)
    assert r['semantic']['rate_percent'] is None
    assert r['interaction']['rate_percent'] is None
    assert not r['acceptance']['eligible']
