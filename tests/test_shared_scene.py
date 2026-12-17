"""Public shared-route, budget, and saved-byte rate regressions (no GPU)."""
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from iec104_native.shared_scene import (
    DEFAULT_ADAPTER, flood_controls, packet_budgets, validate_rate, check_business,
)
from iec104_native.scripts.run_instruction import dispatch_flood, dispatch_normal, evidence, flood_request
from iec104_native.scripts.make_rate_flood import assemble_sender_only, offset_us, verify_rate_capture


def test_normal_and_both_flood_routes_share_checkpoint(monkeypatch, tmp_path):
    import iec104_native.shared_scene as shared
    seen = {}
    monkeypatch.setattr(shared, 'generate_full', lambda scene, **kw: seen.update(scene=scene, **kw))
    dispatch_normal(dict(sessions=2, packets=17, scope='each'), tmp_path/'normal.pcap')
    assert seen['scene'] == 'normal' and seen['scope'] == 'each'
    for intent in ({'packets':32}, {'packets':7,'rate_pps':3000}):
        cmd = dispatch_flood(intent,tmp_path/'flood.pcap')
        assert Path(cmd[cmd.index('--adapter')+1]) == DEFAULT_ADAPTER
        assert 'delta.pt' not in ' '.join(cmd)
        if '--sender-only' not in cmd:
            assert cmd[cmd.index('--sessions')+1] == '1'
    # Defaults are one shared constant; custom paths propagate too.
    cmd=dispatch_flood({'packets':9},tmp_path/'x.pcap',adapter='chosen.pt',seed=99)
    assert cmd[cmd.index('--adapter')+1]=='chosen.pt'
    assert cmd[cmd.index('--seed')+1]=='99'


def test_counts_duration_and_rate_preserve_fraction():
    assert flood_controls({'packets':5,'duration_s':2})==(5,2.5)
    assert flood_controls({'rate_pps':3000,'duration_s':1})==(3000,3000.)
    assert flood_controls({'rate_pps':7,'packets':1})==(1,7.)
    assert packet_budgets(2,35)==[18,17]
    assert packet_budgets(2,17,'each')==[17,17]
    assert packet_budgets(1,1,sender_only=True)==[1]
    with pytest.raises(ValueError):packet_budgets(1,7)


@pytest.mark.parametrize('rate',[0,-1,float('inf'),float('nan'),1_000_001,True])
def test_bad_rate_rejected_before_model_loading(rate):
    with pytest.raises(ValueError):validate_rate(rate)


def test_small_packet_only_flood_is_a_sender_stream():
    text='洪泛流量共7包'
    known,error=evidence(text)
    assert error is None
    assert flood_request(text,known)['task']=='iec104.flood'
    text='洪泛流量共1包，每秒7包'
    known,error=evidence(text)
    assert flood_request(text,known)['task']=='iec104.flood'


def test_rate_rounding_does_not_accumulate_error():
    assert offset_us(3000,3000)==1_000_000
    assert offset_us(6,7)==857143
    assert offset_us(5,2.5)==2_000_000


def events(n):
    layout=(True, (('I',13,0,1,0,1,((100,0,()),)),))
    return [(layout,123,[1.25],[]) for _ in range(n)]


def capture(tmp_path,n=7,rate=3000):
    from scapy.all import wrpcap
    packets=assemble_sender_only(events(n),(10,45000,5),Decimal('1700000000'),rate)
    p=tmp_path/'rate.pcap';wrpcap(str(p),packets)
    return p,packets


def test_sender_bytes_count_sequence_and_schedule(tmp_path):
    p,_=capture(tmp_path)
    r=verify_rate_capture(p,[7],3000,True)
    assert r['packets']==7 and r['max_schedule_error_us']==0
    with pytest.raises(ValueError,match='budget'):verify_rate_capture(p,[8],3000,True)


def test_tampered_saved_time_is_rejected(tmp_path):
    from scapy.all import wrpcap
    p,packets=capture(tmp_path)
    packets[-1].time+=Decimal('0.000003')
    wrpcap(str(p),packets)
    with pytest.raises(ValueError,match='schedule'):verify_rate_capture(p,[7],3000,True)


def test_tampered_tcp_sequence_is_rejected(tmp_path):
    from scapy.all import wrpcap,TCP
    p,packets=capture(tmp_path)
    packets[2][TCP].seq+=1
    wrpcap(str(p),packets)
    with pytest.raises(ValueError,match='sequence'):verify_rate_capture(p,[7],3000,True)


def test_legacy_checkpoint_is_rejected_without_gpu(tmp_path):
    import torch
    from iec104_native.sandi_fields.model import load
    p=tmp_path/'legacy.pt';torch.save({'scene_conditioned':False},p)
    with pytest.raises(ValueError,match='scene-conditioned'):load(p,require_scene=True)


def test_broken_normal_business_fails_even_when_packet_encoding_is_valid(tmp_path):
    from scapy.all import wrpcap
    from iec104_native.sandi2.generate import assemble_events
    # One GI request without confirmation/data/termination, but valid wire bytes.
    layout=(False,(('I',100,0,6,0,1,((0,0,()),)),))
    packets,_,_=assemble_events([(layout,1000,[20],[])],(10,45000,5),1700000000.)
    p=tmp_path/'broken.pcap';wrpcap(str(p),packets)
    with pytest.raises(ValueError,match='general-interrogation'):
        check_business(p,'normal',SimpleNamespace())
