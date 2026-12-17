from decimal import Decimal
from types import SimpleNamespace
import pytest
from iec104_native.shared_scene import project_sender_records,flood_controls
from iec104_native.scripts.make_rate_flood import assemble_sender_only,verify_rate_capture
from iec104_native.sandi_fields.context import EventContext,rebase_history,physical_key
from iec104_native.sandi_fields.dynamics import PointDynamics


def event(server=True,gap=1000,value=1.):
    l=(server,(('I',13,0,1,0,1,((100,0,()),)),)) if server else (False,(('S',),))
    return l,gap,[value] if server else [],[]


def test_projection_preserves_inter_sender_time_without_emitting_ack():
    rows=[event(True,10),event(False,7000),event(False,3000),event(True,2000),event(True,4000)]
    selected,indices=project_sender_records(rows,3)
    assert indices==[0,3,4] and [r[1] for r in selected]==[10,12000,4000]
    assert all(r[0][0] and all(f[0]=='I' for f in r[0][1]) for r in selected)


def test_natural_sender_wire_exact_count_and_timestamps(tmp_path):
    from scapy.all import wrpcap,TCP
    rows,_=project_sender_records([event(),event(False,7000),event(True,2000)],2)
    pkts=assemble_sender_only(rows,(10,45000,5),Decimal('1700000000'))
    assert len(pkts)==2 and pkts[1].time-pkts[0].time==Decimal('.009')
    assert all(p[TCP].sport==2404 and p[TCP].ack==0 for p in pkts)
    path=tmp_path/'sender.pcap';wrpcap(str(path),pkts)
    assert verify_rate_capture(path,[2],None,True)['packets']==2
    assert flood_controls({'packets':1})==(1,None)


def test_physical_state_survives_cache_reset_without_hidden_codec_anchor():
    l=(True,(('I',36,0,3,0,1,((100,0,(0,0,0,0,0)),)),))
    c=EventContext('delta');c.ingest(l,1000,[21.],[0]);c.ingest(l,1000,[21.1],[0])
    new,_=rebase_history([],c)
    assert new.anchor((True,1,36,100))==0 and not new.values
    assert new.physical[physical_key((True,1,36,100))]==c.physical[physical_key((True,1,36,100))]


def test_compatible_representations_share_physical_state_only():
    c=EventContext('delta');c.ingest(event(value=21.)[0],1000,[21.],[])
    assert c.anchor((True,1,36,100))==0
    assert c.physical[physical_key((True,1,36,100))][2]==21.


def test_joint_prior_learns_relation_from_training_records():
    l=(True,(('I',36,0,3,0,1,((100,0,(0,0,0,0,0)),(101,0,(0,0,0,0,0)))),))
    rows=[(0,1000,[float(i),float(2*i+3)],[0,0]) for i in range(200)]
    d=PointDynamics([l],[('train',(1,10000,6),rows)]);c=EventContext('delta')
    w=d.weights((True,1,36,101),c,{v:1 for v in range(3000,401001,1000)},{(True,1,13,100):10000},1000)
    assert set(w)=={23000}


def test_sender_feature_view_matches_full_context_projection(tmp_path):
    from scapy.all import wrpcap
    from iec104_native.sandi2.generate import assemble_events
    from iec104_native.evaluation.canonical import pcap_runs
    from iec104_native.evaluation.fidelity import enhanced_features
    rows=[event()]+[r for _ in range(40) for r in (event(False,7000),event(True,2000))]
    full,_,_=assemble_events(rows,(10,45000,5),1700000000.)
    selected,_=project_sender_records(rows,41);sender=assemble_sender_only(selected,(10,45000,5),1700000000.)
    a=tmp_path/'full.pcap';b=tmp_path/'oneway.pcap';wrpcap(str(a),full);wrpcap(str(b),sender)
    x=pcap_runs(a,'a',flood=True)[0][0][1];y=pcap_runs(b,'b',flood=True)[0][0][1]
    assert len(x)==len(y)==41
    assert enhanced_features(x)==enhanced_features(y)


def test_natural_timestamp_tampering_is_detected_when_expected_schedule_provided(tmp_path):
    from scapy.all import wrpcap
    packets=assemble_sender_only([event(),event(gap=2000)],(10,45000,5),Decimal('1700000000'))
    packets[-1].time+=Decimal('.001');p=tmp_path/'bad.pcap';wrpcap(str(p),packets)
    with pytest.raises(ValueError,match='schedule'):verify_rate_capture(p,[2],None,True,sender_expected_offsets=[[0,2000]])


@pytest.mark.parametrize('module_name,extra',[
    ('iec104_native.scripts.make_flood_pcap',[]),
    ('iec104_native.scripts.make_scene_pcap',['--scenario','flood']),
])
def test_public_flood_cli_defaults_to_sender_only(monkeypatch,module_name,extra):
    import importlib,sys
    m=importlib.import_module(module_name);calls=[]
    def sender(**kw):
        calls.append(kw);return dict(budgets=[kw['packets']],endpoints=[(10,45000,5)],checkpoint={'sha256':'test'},verified=True)
    monkeypatch.setattr(m,'generate_sender',sender)
    monkeypatch.setattr(sys,'argv',['cmd',*extra,'--sessions','1','--packets','1','--out','x.pcap'])
    m.main();assert calls[0]['packets']==1


def test_rate_cli_has_explicit_full_session_opt_in(monkeypatch):
    import sys
    import iec104_native.scripts.make_rate_flood as m
    seen=[]
    def generate(**kw):seen.append(kw);return dict(verified=True,checkpoint={},validation={})
    monkeypatch.setattr(m,'generate_rate',generate)
    for flags in ([],['--full-session']):
        monkeypatch.setattr(sys,'argv',['cmd','--packets','16','--out','x.pcap',*flags]);m.main()
    assert seen[0]['sender_only'] is True and seen[1]['sender_only'] is False


def test_step_prior_conditions_on_previous_magnitude():
    l=(True,(('I',36,0,3,0,1,((100,0,(0,0,0,0,0)),)),))
    values=list(range(100))+[100+10*i for i in range(100)]
    rows=[(0,1000,[float(v)],[0]) for v in values]
    d=PointDynamics([l],[('train',(1,10000,6),rows)])
    c=EventContext('delta');c.transactions.time_us=5000
    c.physical[(True,1,13,100)]=(5,5000,300.,10.)
    weights=d.weights((True,1,36,100),c,{301000:1,310000:1},{},1000)
    assert weights[310000]>weights.get(301000,0)*20
