"""No checkpoint needed for the normal multiscale scheduling controls."""
from collections import Counter, defaultdict
from random import Random
from types import SimpleNamespace

import pytest

from iec104_native.sandi_fields.normal_multiscale import (
    STRIDE, MultiscaleProfile, activity_blocks, draw_schedule, duration_counts,
    gap_keys, visits,
)
from iec104_native.sandi_fields.planning import Plan, shape
from iec104_native.sandi_fields.support import FieldSupport
from iec104_native.sandi_fields.context import EventContext, rebase_history
from iec104_native.sandi_fields.events import select_record
from iec104_native.sandi_fields.station import StationPoints


def synthetic_profile():
    return SimpleNamespace(
        moves={0: Counter({1: 8}), 1: Counter({0: 2, 2: 7}), 2: Counter({1: 8})},
        durations={0: Counter({3: 9, 1: 3}), 1: Counter({2: 4}), 2: Counter({2: 1, 1: 1})},
        bands=[0, 1, 2], paces=[[0]*60, [0]*30, [0]*20])


@pytest.mark.parametrize('n', [0, 1, 7, 31, 32, 33, 63, 64, 65, 599, 1001, 5000])
def test_finite_schedule_is_reproducible_and_exact(n):
    p = synthetic_profile()
    for seed in range(12):
        result = draw_schedule(n, p, Random(seed))
        assert len(result) == n and set(result) <= set(p.bands)
        assert draw_schedule(n, p, Random(seed)) == result
        if n > 500:
            assert set(result) == set(p.bands)


def test_unknown_blocks_and_capture_breaks_interrupt_transitions():
    lengths, edges = defaultdict(Counter), defaultdict(Counter)
    duration_counts([0, 0, 1, 1, None, 2, 2, 2], lengths, edges)
    duration_counts([0, 1], lengths, edges)
    assert dict(edges) == {0: Counter({1: 2})}
    assert lengths[0] == Counter({2: 1, 1: 1})
    assert lengths[2] == Counter({3: 1})


def test_phase_durations_not_locked_to_classifier_window():
    p = synthetic_profile()
    slots = draw_schedule(1024, p, Random(54))
    boundaries = [i for i in range(1,len(slots)) if slots[i-1] != slots[i]]
    assert any(i % 32 for i in boundaries)
    assert any((b-a)>64 for a,b in zip(boundaries,boundaries[1:]))


def analog(address=12, kind=36, q=0):
    return True, (('I',kind,0,3,0,1,((address,q,(0,0,0,0,0)),)),)


def test_invalid_reading_and_tail_cannot_manufacture_a_phase():
    layouts=[analog(),analog(q=128)]
    rows=[(0,100,[0.],[0]),(1,100,[1.],[0])]*STRIDE
    assert list(activity_blocks(layouts, rows+[(0,100,[1.],[0])], (True,1,13,12), 1000)) == [None,None]


def test_revisit_keys_do_not_change_packet_shape():
    assert not visits(analog())
    assert visits(analog(1,34)) == ((True,1,1),)
    assert shape(analog(1,34)) == shape(analog(2,34))


def test_gap_backoff_retains_state_and_direction():
    k=gap_keys(2,(0,(0,)),1,(1,(36,)))
    assert list(k)[0]==(2,(0,(0,)),1,(1,(36,)))
    assert list(k)[-1]==(2,0,None,1)
    assert all(x[0]==2 for x in k)


@pytest.fixture(scope='module')
def fit():
    objs=tuple((v,0,(0,0,0,0,0)) for v in (11,22))
    layouts=[(True,(('I',36,0,3,0,10,objs),)),(False,(('S',),))]
    data=[]
    for speed in [1]*50+[2]*24+[6]*24+[20]*24+[60]*24:
        for i in range(32):
            x=(i if i<16 else 31-i)*speed
            data.extend([(0,900,[x,2*x+20],[0,0]),(1,1200,[],[])])
        data.append(None)
    flows=[('fit',(1,10000,6),data)]
    support=FieldSupport(layouts,flows,0)
    return MultiscaleProfile(layouts,flows,support.dynamics,[100*i for i in range(129)]),layouts


def test_fitted_duration_table_has_no_cross_gap_edges(fit):
    p,_=fit
    assert p.ready and p.bands==list(range(5))
    assert not p.moves
    assert p.durations[0][2]==50
    assert all(k[0] in p.bands for k in p.gap_memory)


def test_timing_memory_is_connection_local_and_cap_safe(fit):
    p,layouts=fit
    cat=StationPoints()
    for l in layouts:
        cat.observe(l)
    cat.finish()
    st=p.session(7)
    plans=st.schedule_session([Plan(layouts[0],900,'background')]*95)
    context=EventContext('delta')
    context.gap_profile=p.boundaries
    for i,plan in enumerate(plans):
        if i%7==0:
            context,_=rebase_history([],context)
        context.normal_process=st
        plan=st.prepare(plan)
        grammar=select_record(context,cat,planned=plan,gap_cap=500,source_shapes=True)
        tokens=next(grammar)
        while True:
            try:
                tokens=grammar.send(tokens[0])
            except StopIteration as done:
                event=done.value
                break
        assert 0<=event[1]<=500
        st.observe_gap(event[1])
        context.ingest(*event)
    assert st.usage['gap_memory']>0
    assert sum(n for _,n in st.phase_lengths)==len(plans)
    other=p.session(7)
    assert other.last_gap is None and not other.last_seen
    assert st.metadata()['model']=='normal-multiscale-v5'


def test_snapshot_counts_do_not_cross_invalid_quality_or_gap():
    from iec104_native.sandi_fields.normal_multiscale import snapshot_support
    poll=(True,(('I',13,0,20,0,1,((12,0,()),)),))
    layouts=[analog(),poll,analog(q=128)]
    report=(0,12,[1.],[0])
    read=(1,12,[1.],[])
    invalid=(2,12,[1.],[0])
    rows=[report,read,None,read,invalid,read,None]*40
    observed=snapshot_support(layouts,[('fit',None,rows)])
    assert observed=={(True,1,13,12):(40,40)}
    assert not snapshot_support(layouts,[('fit',None,[report,read])])
    assert not snapshot_support(layouts,[('fit',None,[report,(1,1,[2.],[])]*50)])


def test_polled_observation_delegates_snapshot_channels_to_conditional_prior(fit):
    from copy import copy
    p=copy(fit[0])
    p.snapshots={(True,10,13,11):(62,64)}
    state=p.session(44)
    ctx=EventContext('delta')
    key=(True,10,13,11)
    ctx.physical[key]=(5,300,2.345,None)
    ctx,_=rebase_history([],ctx)
    assert ctx.anchor(key)==0
    # Non-target snapshot channels must not hard-repeat the stored wire value;
    # they fall through to the train-only conditional support prior instead.
    assert state.numeric_prior(key,ctx,20) is None
    assert state.numeric_prior(key,ctx,3) is None
    assert state.numeric_prior(key,EventContext('delta'),20) is None
    assert state.usage['snapshot_conditional']==1


def test_poll_does_not_advance_motion_or_consume_a_co_report(fit):
    state=fit[0].session(10)
    frame=('I',13,0,20,0,10,((11,0,()),))
    plan=Plan((True,(frame,)),900,'interrogation')
    state.schedule_session([plan])
    previous=state.level
    state.pending=frozenset({(True,10,13,11)})
    state.band=state.schedule[0]
    assert state.prepare(plan).layout==plan.layout
    assert state.level==previous
    assert (True,10,13,11) in state.pending


def test_fallback_cli_exposes_previous_normal_policy(monkeypatch,tmp_path):
    import sys
    from iec104_native.scripts import make_scene_pcap
    seen={}
    def stub(scene,**kw):
        seen.update(kw)
        return dict(budgets=[12],endpoints=[],verified=True,checkpoint={})
    monkeypatch.setattr(sys,'argv',['cmd','--scenario','normal','--normal-policy','regimes_v4',
                                  '--out',str(tmp_path/'sample.pcap')])
    monkeypatch.setattr(make_scene_pcap,'generate_full',stub)
    make_scene_pcap.main()
    assert seen['normal_policy']=='regimes_v4'
