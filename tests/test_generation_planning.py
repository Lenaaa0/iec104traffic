"""Scheduling contracts and legal boundaries, independent of neural logits."""
import json,random
from collections import Counter
import pytest
from iec104_native.sandi_fields.planning import Profile,Plan,optimization_rows
from iec104_native.sandi_fields.events import select_record
from iec104_native.sandi_fields.context import EventContext
from iec104_native.sandi_fields.station import StationPoints
from iec104_native.sandi_peft.generate import IDLE,advance,interactions
from iec104_native.sandi_portscan.timing import ScanTiming


def frame(t=1,c=3,n=1):return ('I',t,0,c,0,1,tuple((a,0,()) for a in range(100,100+n)))

def consume(plan,context,station,state,left):
    grammar=select_record(context,station,state,left,source_shapes=True,planned=plan);domain=next(grammar)
    while True:
        try:domain=grammar.send(domain[0])
        except StopIteration as done:return done.value


def normal_fixture():
    command=lambda c:('I',100,0,c,0,1,((0,0,()),))
    layouts=[(False,(command(6),)),(True,(command(7),)),(True,(frame(c=20,n=4),)),(True,(command(10),)),(True,(frame(),)),(False,(('S',),))]
    rows=[(i,1000,[20] if i in (0,1,3) else [0]*(4 if i==2 else 1),[]) for i in range(6)]*30
    return layouts,[('train',(1,10000,6),rows)]


def test_scheduler_completes_gi_and_visits_entire_configured_table():
    layouts,flows=normal_fixture();p=Profile(layouts,flows,0);plans,meta=p.plans(100,12)
    catalog=StationPoints()
    for l in layouts:catalog.observe(l)
    catalog.finish();ctx=EventContext('delta');state=IDLE;seen=set()
    for i,plan in enumerate(plans):
        layout,gap,values,clocks=consume(plan,ctx,catalog,state,len(plans)-i-1)
        state=advance(state,interactions(layout));assert state is not None
        ctx.ingest(layout,gap,values,clocks)
        for f in layout[1]:
            if f[0]=='I' and f[3]==20:seen.update(o[0] for o in f[-1])
    assert state==IDLE and seen==set(range(100,104))


def test_short_budget_never_starts_unfinishable_gi():
    layouts,flows=normal_fixture();p=Profile(layouts,flows,0)
    for n in range(1,9):
        plans,_=p.plans(n,1);state=IDLE
        for plan in plans:state=advance(state,interactions(plan.layout));assert state is not None
        assert state==IDLE and len(plans)==n


def test_flood_connection_keeps_one_training_mode_and_explicit_type():
    layouts=[(True,(frame(1,1),)),(True,(frame(13,1),))]
    flows=[('a',(1,10000,5),[(0,10,[0],[])]*80),('b',(1,10001,5),[(1,900,[0],[])]*80)]
    p=Profile(layouts,flows,1)
    for seed in range(10):
        plans,meta=p.plans(50,seed);assert len({f[1] for x in plans for f in x.layout[1]})==1
        assert set(x.gap_us for x in plans) in ({10},{900})
    plans,_=p.plans(50,1,flood_type=1);assert all(x.layout[1][0][1]==1 for x in plans)
    with pytest.raises(ValueError):p.plans(1,0,flood_type=36)


def test_training_tail_is_excluded_and_seed_is_reproducible():
    layout=(True,(frame(),));rows=[(0,1,[0],[])]*32+[(0,999,[0],[])]*8
    assert all(r[1]==1 for r in optimization_rows([layout],rows,1))
    p=Profile([layout],[('x',(1,10000,5),rows)],1)
    assert p.plans(20,22)==p.plans(20,22)


def test_planned_shape_cannot_bypass_grammar_or_gap_limit():
    l=(True,(frame(),));c=StationPoints();c.observe(l);c.finish();ctx=EventContext('delta')
    g=select_record(ctx,c,planned=Plan(l,9999999,'x'),gap_cap=100)
    dom=next(g)
    while True:
        try:dom=g.send(dom[0])
        except StopIteration as done:assert done.value[1]==100;break
    bad=Plan((True,(frame(n=2),)),1,'x')
    with pytest.raises(ValueError):consume(bad,ctx,c,None,20)


def test_scan_timing_uses_four_byte_microseconds_and_only_supplied_training_file(tmp_path):
    p=tmp_path/'train.jsonl';tokens=[];bounds=[]
    for gap in [0,12,100,2000000,40,90]:
        bounds.append(len(tokens));tokens += [256,*gap.to_bytes(4,'big'),0,80]
    p.write_text(json.dumps(dict(tokens=tokens,boundaries=bounds))+'\n')
    (tmp_path/'test.jsonl').write_text('NOT JSON: MUST NOT BE READ')
    t=ScanTiming(p);g=t.sample(100,23)
    assert len(g)==100 and g==t.sample(100,23)
    assert set(g)<={0,12,100,2000000,40,90} and sum(x>0 for x in g)>95 and 2000000 in g
    assert max(t.sample(20,5,cap=50))<=50


def test_scan_wire_timestamps_do_not_accumulate_float_rounding(tmp_path):
    from decimal import Decimal
    from iec104_native.scripts.make_portscan_pcap import build_packets,verify
    from scapy.all import wrpcap
    plan=[(1,80)]*1000
    packets=build_packets([plan],12345)
    assert packets[-1].time-packets[0].time==Decimal(999)/1000000
    path=tmp_path/'scan.pcap';wrpcap(str(path),packets)
    assert verify(path,1000,{80})['packets']==1000


def test_one_record_budget_contains_business_not_only_supervision():
    layouts,flows=normal_fixture()
    for scene in (0,1):
        profile=Profile(layouts,flows,scene)
        for seed in range(20):
            plans,_=profile.plans(1,seed)
            assert any(f[0]=='I' for f in plans[0].layout[1])


def test_neural_background_cannot_start_unscheduled_transactions():
    from types import SimpleNamespace
    from iec104_native.sandi_fields.generate import Generator
    layouts,flows=normal_fixture()
    layouts.append((False,(("U",7),)))
    g=Generator(SimpleNamespace(representation="delta",gap_profiles={}),data=(layouts,[flows,[],[]],{}),training_planner=True)
    headers=[h for d in (False,True) for h in g.background_stations[6].candidates(d,IDLE,100)]
    assert headers and all(h[0] not in (100,103) and h[1]!=20 for h in headers)


def test_chinese_scan_dispatch_preserves_explicit_seed():
    from iec104_native.scripts.run_instruction import dispatch_portscan
    cmd=dispatch_portscan(dict(ports=2000,targets=1,scope="total",rounds=1),"x.pcap",2401)
    assert cmd[cmd.index("--seed")+1]=="2401"


def test_scan_receipt_hash_identifies_loaded_bytes_even_if_file_changes(tmp_path,monkeypatch):
    import torch,hashlib
    import iec104_native.sandi_portscan.model as module
    path=tmp_path/'adapter.pt';torch.save({'weights':{'p':torch.ones(1)}},path)
    expected=hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path/'train.jsonl').write_text(json.dumps({'tokens':[256,0,0,0,0,0,80,256,0,0,0,1,0,80],'boundaries':[0,7]})+'\n')
    class Tiny(torch.nn.Module):
        def __init__(self,*args):
            super().__init__();self.p=torch.nn.Parameter(torch.zeros(1));path.write_bytes(b'changed after the weight bytes were read')
    monkeypatch.setattr(module,'PortscanModel',Tiny)
    model=module.load(path)
    assert model.p.item()==1 and model.checkpoint['sha256']==expected
    assert model.checkpoint['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()


def test_cache_rebase_makes_first_retained_measurement_absolute():
    from copy import deepcopy
    from iec104_native.sandi_fields.context import rebase_history
    from iec104_native.sandi_fields.events import encode
    layout=(True,(('I',36,0,3,0,1,((100,0,(0,0,0,0,0)),)),))
    ctx=EventContext('delta');ctx.ingest(layout,1000,[100.],[0])
    retained=[]
    for value in [100.001,100.002]:
        event=(layout,1000,[value],[0]);retained.append((event,deepcopy(ctx.transactions)));ctx.ingest(*event)
    rebuilt,records=rebase_history(retained,ctx)
    fresh=EventContext('delta');fresh.transactions=deepcopy(retained[0][1])
    assert records[0][5:]==list(encode(layout,1000,[100.001],fresh))
    assert rebuilt.anchor((True,1,36,100))==100.002
    assert rebuilt.transactions.time_us==ctx.transactions.time_us
    assert rebuilt.transactions.index==ctx.transactions.index


def test_empty_cache_rebase_drops_hidden_values_but_preserves_transaction_state():
    from iec104_native.sandi_fields.context import rebase_history
    layout=(False,(('I',100,0,6,0,1,((0,0,()),)),))
    ctx=EventContext('delta');ctx.ingest(layout,1000,[20],[]);ctx.values[(True,1,36,100)]=(0,10.)
    rebuilt,records=rebase_history([],ctx)
    assert not records and not rebuilt.values
    assert rebuilt.prefix()==ctx.prefix() and rebuilt.transactions.time_us==ctx.transactions.time_us


def test_clock_schedule_does_not_add_a_request_at_every_session_start():
    layouts,flows=normal_fixture()
    request=(False,(("I",103,0,6,0,1,((0,0,(0,0,0,0,0)),)),))
    response=(True,(("I",103,0,7,0,1,((0,0,(0,0,0,0,0)),)),))
    layouts += [request,response]
    rows=[]
    for _ in range(10):rows += [(4,1000,[0],[])]*30+[(6,1000,[],[0]),(7,1000,[],[0])]
    flows[0][2].extend(rows)
    p=Profile(layouts,flows,0);first=[]
    for seed in range(20):
        plans,_=p.plans(100,seed)
        first.append(next(i for i,x in enumerate(plans) if x.role=='clock_sync'))
    assert len(set(first))>5 and max(first)>20


def test_connection_mode_does_not_override_neural_gap_prediction():
    from iec104_native.sandi_fields.events import encode
    l=(True,(frame(),));c=StationPoints();c.observe(l);c.finish();ctx=EventContext('delta')
    ctx.gap_profile=[1000*i for i in range(129)];ctx.gap_jitter=.5
    plan=Plan(l,99999,'flood',neural_gap=True)
    grammar=select_record(ctx,c,source_shapes=True,planned=plan);domain=next(grammar)
    for token in encode(l,1500,[0],ctx):
        assert token in domain
        try:domain=grammar.send(token)
        except StopIteration as done:
            assert done.value[1]==1500 and done.value[0]==l
            break
    else:raise AssertionError('No complete record')
