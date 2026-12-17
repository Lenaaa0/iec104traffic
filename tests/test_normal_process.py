"""Normal-only trajectory, split and accounting regression controls."""

import pytest

from iec104_native.sandi_fields.context import EventContext, rebase_history
from iec104_native.sandi_fields.events import encode, select_record
from iec104_native.sandi_fields.normal_process import Level, NormalProcess, _segments
from iec104_native.sandi_fields.planning import Plan
from iec104_native.sandi_fields.station import StationPoints
from iec104_native.sandi_fields.support import FieldSupport
from iec104_native.sandi_portscan.lineage import grouped_ranges
from iec104_native.sample_receipts import probe_summary, sender_summary


def layout(*addresses):
    objects = tuple((i,0,(0,0,0,0,0)) for i in addresses)
    return (True,(('I',36,0,3,0,1,objects),))


@pytest.fixture(scope='module')
def profile():
    # Artificial fixture, unrelated addresses and repeated quiet/ramp cycles.
    layouts = [layout(17,29),layout(17),(False,(('S',),))]
    rows = []
    for _ in range(22):
        for v in list(range(120))+[130,145,160,175,190,205,190,175,160,145,130,119]+list(range(118,-1,-1)):
            rows.extend([(0,1200,[v,2*v+3],[0,0]),(2,1100,[],[])])
        rows.append(None)
    flows=[('train',(1,12345,6),rows)]
    support=FieldSupport(layouts,flows,0)
    return NormalProcess(layouts,flows,support.dynamics,[i*100 for i in range(129)])


def test_level_rounding_and_clip():
    q=Level(-45,45,10)
    assert [q.nearest(v) for v in (-999,-26,14,999)]==[-45,-25,15,45]


def test_ramps_cannot_cross_sign_change_or_quiet_rows():
    assert list(_segments([1,5,9,13,9,5,1,1,9,15],4))==[(1,13,3),(13,1,3)]


def test_unsupported_channels_do_not_get_an_artificial_driver():
    l=layout(50)
    rows=[(0,100,[1.],[0])]*1000
    data=[('only',(1,12345,6),rows)]
    p=NormalProcess([l],data,FieldSupport([l],data,0).dynamics,[100]*129)
    assert not p.ready
    with pytest.raises(ValueError):
        p.session(1)


def test_driver_and_peer_are_inferred_from_train(profile):
    assert profile.ready and profile.driver==(True,1,13,17)
    assert set(profile.curves)=={(True,1,13,29)}
    assert len(profile.motion)==44


def test_trajectory_is_reproducible_and_not_shared_between_sessions(profile):
    def run(seed):
        state=profile.session(seed)
        output=[]
        for _ in range(1000):
            plan=state.prepare(Plan(layout(17),99,'background'))
            output.append((plan.layout,state.level,dict(state.targets)))
            assert profile.bounds.low<=state.level<=profile.bounds.high
        assert state.usage['excursions']>0
        return output
    first=run(7)
    assert first!=run(8) and first==run(7)


def test_poll_vs_spontaneous_and_rebase(profile):
    state=profile.session(9)
    ctx=EventContext('delta')
    ctx.ingest(layout(17,29),1100,[10.,23.],[0,0])
    ctx,_=rebase_history([],ctx)
    state.targets={(True,1,13,17):10000,(True,1,13,29):23000}
    assert ctx.anchor((True,1,36,17))==0
    for address,old in [(17,10000),(29,23000)]:
        key=(True,1,36,address)
        assert old in state.numeric_prior(key,ctx,20)
        assert old not in state.numeric_prior(key,ctx,3)
    assert state.numeric_prior((True,1,36,100),ctx,3) is None


@pytest.mark.parametrize('cap',[0,50,1050,1200,99999])
def test_time_prior_never_overrides_explicit_cap(cap):
    l=layout(17)
    ctx=EventContext('delta')
    ctx.gap_profile=[100*i for i in range(129)]
    ctx.gap_jitter=.25
    plan=Plan(l,1234,'background',neural_gap=True)
    plan.gap_histogram={11:[1100,1110],12:[1200]}
    cat=StationPoints()
    cat.observe(l)
    cat.finish()
    grammar=select_record(ctx,cat,planned=plan,gap_cap=cap,source_shapes=True)
    dom=next(grammar)
    tokens=[]
    while True:
        tokens.append(dom[0])
        try:
            dom=grammar.send(dom[0])
        except StopIteration as done:
            layout_out,gap,values,_=done.value
            break
    assert 0<=gap<=cap and l==layout_out
    if cap>=1200:
        assert gap==1100 and list(encode(l,gap,values,ctx))==tokens


def test_status_segments_do_not_join_across_targets():
    q=probe_summary([[(1,80),(4,80)],[(1,80),(1000000,81)]])
    assert q['segment_sizes']==[2,1,1] and q['observed_segments']==3
    assert q['pause_boundaries']==1 and q['target_port_pairs']==3
    assert q['by_target'][0]['repeated_probes']==1


def test_emitted_type_coverage_is_not_the_latent_budget():
    frame=layout(17)[1][0]
    item=((True,(frame,frame)),1,[1.,1.],[0,0])
    d=sender_summary([item],[dict(types={36,1}),dict(types={13})])
    assert d['emitted_packets']==1 and d['emitted_i_apdus']==2
    assert d['unobserved_training_types']==[1,13]


@pytest.mark.parametrize('sizes',[[1,1,1],[1,999,1,1],[200,10,10,10,1],[5]*40])
def test_split_is_contiguous_disjoint_and_exhaustive(sizes):
    result=grouped_ranges(sizes)
    r=list(result['ranges'].values())
    assert all(v['records']>0 for v in r)
    assert sum(v['records'] for v in r)==sum(sizes)
    assert [i for v in r for i in range(*v['group_range'])]==list(range(len(sizes)))


def test_cannot_create_three_independent_splits_from_two_groups():
    assert grouped_ranges([1,200])['ranges'] is None
    with pytest.raises(ValueError):grouped_ranges([1,0,1])


def test_initial_status_needs_repeated_independent_connection_support():
    from iec104_native.sandi_fields.normal_process import initial_status
    discrete = ('I',1,0,3,0,99,((710,0,()),))
    ack = ('I',100,0,7,0,1,((0,0,()),))
    layouts=[(True,(ack,discrete,discrete)),(True,(discrete,))]
    rows=[(0,10,[20,0,1],[])]
    data=[(str(i),(1,6000+i,6),rows) for i in range(40)]
    assert initial_status(layouts,data)==(discrete,(0,1),40,40)
    assert initial_status(layouts,data[:31]) is None
    assert initial_status(layouts,[(i,e,[None]+seq) for i,e,seq in data]) is None
    assert initial_status(layouts,[(i,e,[(1,10,[0],[])]*8+seq) for i,e,seq in data]) is None
    assert initial_status(layouts,[(i,e,[(0,10,[20,0,0],[])]) for i,e,_ in data]) is None


def test_initial_status_must_not_use_an_unseen_aggregate_shape():
    from iec104_native.sandi_fields.normal_process import initial_status
    status=('I',1,0,3,0,1,((99,0,()),))
    layouts=[(True,(status,)),(True,(status,status,status))]
    rows=[(0,20,[0],[]),(0,20,[1],[])]
    data=[(str(i),(1,6000+i,6),rows) for i in range(40)]
    assert initial_status(layouts,data) is None


def test_initial_transition_only_once_and_inside_grammar(profile):
    from iec104_native.sandi_peft.generate import advance,interactions,IDLE
    from copy import copy
    p=copy(profile)
    status=('I',1,0,3,0,99,((710,0,()),))
    p.startup=(status,(0,1),40,40)
    state=p.session(8)
    command=lambda cot:('I',100,0,cot,0,1,((0,0,()),))
    req=(False,(command(6),))
    ack=(True,(command(7),))
    reply=(True,(command(7),status,status))
    data=(True,(('I',1,0,20,0,1,((100,0,()),)),))
    end=(True,(command(10),))
    catalog=StationPoints()
    for l in (req,reply,data,end,ack):
        catalog.observe(l)
    catalog.finish()
    ctx=EventContext('delta')
    ctx.normal_process=state
    tx=IDLE
    for j,l in enumerate([req,ack,data,end,req,ack,data,end]):
        plan=state.prepare(Plan(l,200,'interrogation'))
        assert plan.layout==(reply if j==1 else l)
        grammar=select_record(ctx,catalog,tx,7-j,source_shapes=True,planned=plan)
        dom=next(grammar)
        while True:
            try:
                dom=grammar.send(dom[0])
            except StopIteration as done:
                event=done.value
                break
        if j==1:
            assert event[2]==[20,0,1]
        tx=advance(tx,interactions(event[0]))
        ctx.ingest(*event)
    assert tx==IDLE and not state.status_values
    assert state.metadata()['initial_status_transitions']==1


def test_record_coverage_uses_emitted_view_only():
    from iec104_native.shared_scene import sample_sender_records
    from types import SimpleNamespace
    layout_i=layout(17)
    block=[(layout_i,100,[1.],[0]),((False,(('S',),)),10,[],[])]*12
    gen=SimpleNamespace(sequence=lambda *a:(block,[],{}),
        planning_profiles={6:SimpleNamespace(regimes=[dict(types={36}),dict(types={13})])})
    rng=SimpleNamespace(get_state=lambda:None,set_state=lambda s:None)
    selected,stats=sample_sender_records(gen,2,rng,6)
    assert len(selected)==2 and stats['output_coverage']['emitted_i_apdus']==2
    assert stats['output_coverage']['unobserved_training_types']==[13]


def test_normal_policy_is_explicit_in_cli(tmp_path,monkeypatch):
    import sys
    from iec104_native.scripts import make_scene_pcap as cli
    seen={}
    def fake(scene,**args):
        seen.update(args)
        return dict(budgets=[32],endpoints=[],checkpoint={},verified=True)
    monkeypatch.setattr(cli,'generate_full',fake)
    monkeypatch.setattr(sys,'argv',['cmd','--scenario','normal','--normal-policy','legacy',
                                   '--out',str(tmp_path/'normal.pcap')])
    cli.main()
    assert seen['normal_policy']=='legacy'
