"""Normal regime and transaction packing controls, no GPU or corpus required."""
from random import Random

import pytest

from iec104_native.sandi_fields.context import EventContext, rebase_history
from iec104_native.sandi_fields.normal_regimes import (
    RegimeProfile, WINDOW, _interrogations, activity, repack_gi,
)
from iec104_native.sandi_fields.planning import Plan
from iec104_native.sandi_fields.support import FieldSupport
from iec104_native.sandi_peft.generate import IDLE, advance, interactions


def cmd(reason):
    return ('I',100,0,reason,0,1,((0,0,()),))


def data(idx, cause=20):
    return ('I',1,0,cause,0,1,((idx,0,()),))


def gi(extra):
    frames=tuple(data(i) for i in range(4))
    plans=[Plan((server,fs),10,'interrogation') for server,fs in
           [(False,(cmd(6),)),(True,(cmd(7),)),(True,frames),(True,(cmd(10),))]]
    return plans+[Plan((True,(data(i+10,3),)),10,'background') for i in range(extra)]


@pytest.mark.parametrize('steps,expected', [([1],None),([0,1,-1],0),([2,-2],1),
                                            ([2,6],2),([12,20],3),([51,-52],4)])
def test_activity_uses_magnitude_and_respects_scale(steps,expected):
    assert activity(steps,1)==activity([1000*x for x in steps],1000)==expected


def test_complete_shapes_counted_with_client_supervision():
    rows=gi(0)
    layouts=[p.layout for p in rows]
    layouts.extend([(True,(data(0),data(1))),(False,(('S',),)),(True,(data(2),data(3)))])
    def stream(ids):
        return [(i,10,[],[]) for i in ids]
    assert list(_interrogations(layouts,stream([0,1,4,5,6,3])))==[(2,0,2)]
    assert list(_interrogations(layouts,stream([0,1,4])))==[]
    assert list(_interrogations(layouts,stream([6,3])))==[]


@pytest.mark.parametrize('extra',[0,1,2,3,20])
def test_repacking_never_steals_the_next_transaction(extra):
    plans=gi(extra)+[Plan((False,(('I',103,0,6,0,1,((0,0,()),)),)),10,'clock_sync')]
    result=repack_gi(plans,{(2,0,2):1},Random(3))
    assert len(result)==len(plans) and result[-1] is plans[-1]
    assert result[2].layout==plans[2].layout if extra<2 else result[3].layout==(False,(('S',),))
    state=IDLE
    for p in result[:-1]:
        state=advance(state,interactions(p.layout))
        assert state is not None
    assert state==IDLE
    assert [f for p in result for f in p.layout[1] if f[0]=='I' and f[3]==20]==list(plans[2].layout[1])


def test_unmatched_gi_sizes_cannot_delete_addresses():
    plans=gi(10)
    assert repack_gi(plans,{(2,0,3):100},Random(22))==plans


@pytest.fixture(scope='module')
def learned():
    objects=tuple((k,0,(0,0,0,0,0)) for k in (101,202))
    layouts=[(True,(('I',36,0,3,0,5,objects),)),(False,(('S',),))]
    rows=[]
    for step in [1]*40+[2]*20+[6]*20+[18]*20+[64]*20:
        for i in range(WINDOW//2):
            value=(i if i<16 else 31-i)*step
            rows.extend([(0,1100,[value,2*value+1],[0,0]),(1,1300,[],[])])
        rows.append(None)
    flows=[('train',(1,1200,6),rows)]
    support=FieldSupport(layouts,flows,0)
    return RegimeProfile(layouts,flows,support.dynamics,[100*i for i in range(129)])


def test_support_is_estimated_per_contiguous_block(learned):
    assert learned.ready
    assert learned.bands==list(range(5))
    assert sum(map(len,learned.paces.values()))==120
    assert learned.driver==(True,5,13,101)


def test_new_session_never_inherits_state(learned):
    def sample(seed):
        state=learned.session(seed)
        plans=state.schedule_session([Plan((False,(('S',),)),1,'background')]*1200)
        rows=[]
        for i,p in enumerate(plans):
            l=state.prepare(p,require_business=i==len(plans)-1)
            assert learned.bounds.low<=state.level<=learned.bounds.high
            rows.append((l.layout,state.level))
        assert set(state.schedule)==set(learned.bands)
        assert sum(state.visits.values())==19
        assert state.metadata()['model']=='normal-regimes-v4'
        return rows
    first=sample(90)
    assert first!=sample(91)
    assert first==sample(90)


def test_no_synthetic_motion_for_empty_session(learned):
    state=learned.session(10)
    assert state.schedule_session([])==[] and not state.visits


def test_peer_measurement_reads_surviving_physical_state(learned):
    state=learned.session(55)
    state.band=2
    key=(True,5,36,202)
    other=(True,5,13,202)
    ctx=EventContext('delta')
    ctx.physical[other]=(0,0,41.,1.)
    ctx,_=rebase_history([],ctx)
    state.last_level[other]=20000
    state.level=26000
    state.targets={other:53000}
    assert ctx.anchor(key)==0
    weights=state.numeric_prior(key,ctx,3)
    assert all(n>41000 for n in weights)
    assert all(learned.levels[other].low<=n<=learned.levels[other].high for n in weights)
    assert max(weights,key=weights.get)==53000


def test_slow_block_cannot_freeze_on_unreported_fast_group(learned):
    state=learned.session(122)
    state.schedule=[4,0]
    state.index=WINDOW
    state.band=4
    state.pending=frozenset({(True,5,13,777)})
    state.prepare(Plan((False,(('S',),)),100,'clock_sync'))
    assert not state.pending and state.usage['expired_group_boundaries']==1


def test_joint_cycle_does_not_select_a_superset_when_it_exists(learned):
    assert all(len(learned.hits[k])==len(learned.layouts[k][1][0][-1]) for k in learned.bundles)


def test_turnover_near_rail_respects_fit_bounds(learned):
    state=learned.session(88)
    state.schedule=[4]
    state.level=learned.bounds.high
    for _ in range(WINDOW):
        state.prepare(Plan((True,(data(1,3),)),10,'background'))
        assert learned.bounds.low<=state.level<=learned.bounds.high


def test_singleton_budget_requires_data(learned):
    for seed in range(20):
        state=learned.session(seed)
        plans=state.schedule_session([Plan((True,(data(1,3),)),10,'background')])
        plan=state.prepare(plans[0],require_business=True)
        assert any(f[0]=='I' for f in plan.layout[1])


def test_previous_policy_is_available_from_cli(monkeypatch,tmp_path):
    from iec104_native.scripts import make_scene_pcap
    import sys
    seen={}
    def dummy(scene,**kwargs):
        seen.update(kwargs)
        return dict(verified=True, checkpoint={}, endpoints=[], budgets=[32])
    monkeypatch.setattr(make_scene_pcap,'generate_full',dummy)
    monkeypatch.setattr(sys,'argv',['cmd','--scenario','normal','--normal-policy','trajectory_v3',
                                   '--out',str(tmp_path/'test.pcap')])
    make_scene_pcap.main()
    assert seen['normal_policy']=='trajectory_v3'
