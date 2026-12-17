from types import SimpleNamespace

import pytest

from iec104_native.normal_support import (
    WIDTH, attach_concentration, concentration, corroborate_station, fit_shape, fit_station,
    normal_limit, point_keys, screen, station_rows, station_score,
)
from iec104_native.evaluation.hard_utility import timing_rows


def row(i, group):
    return dict(group=group,features=[i/10.,.1,.3,.5,.8,1.,0.,1.,.1])


def test_upper_rank_calibration_and_minimum_support():
    assert normal_limit(list(range(20)))==19
    assert normal_limit(list(range(100)))==95
    with pytest.raises(ValueError):
        normal_limit([1.]*18)
    with pytest.raises(ValueError):
        normal_limit([float('nan')]*200)


def test_shape_support_requires_disjoint_groups_and_finite_data():
    r=[row(i,'a') for i in range(50)]
    with pytest.raises(ValueError,match='overlap'):
        fit_shape(r,r)
    m=fit_shape(r,[row(i,'b') for i in range(50)])
    assert m.scores([row(4000,'x')['features']])[0]>m.cutoff
    with pytest.raises(ValueError):
        m.scores([[1]*8])


def test_station_windows_are_never_split_on_label_or_merged_across_stations():
    data=[('x',i,i,[100],'normal' if i<12 else 'other') for i in range(WIDTH)]
    data += [('y',i,0,[100],'normal') for i in range(WIDTH-1)]
    got,tail=station_rows(reversed(data))
    assert len(got)==1 and tail==WIDTH-1
    assert got[0]['label']=='MIXED' and got[0]['session_dispersion']==1-1/WIDTH


def test_coincident_readings_are_one_instant_and_address_numbers_are_irrelevant():
    rows=[('a',10,1,[2],0)]*200
    assert station_rows(rows)==([],1)
    def project(f):
        return station_rows([('x',i,f(4),[f(i%5)],0) for i in range(WIDTH)])[0]
    assert project(lambda k:k)==project(lambda k:65535-k)


def test_repeated_controls_are_not_repeated_measurements():
    from collections import Counter
    vals=point_keys(46,[100]*91)+point_keys(36,[1]*9)
    assert concentration(Counter(vals))==.09
    assert concentration(Counter()) is None
    assert concentration(Counter(point_keys(103,[0]*3)))==0.


def test_no_hidden_label_information_in_score():
    rows=[dict(label='n',session_dispersion=0,point_concentration=.1)]*40
    s=fit_station(rows,rows)
    x=dict(session_dispersion=.5,point_concentration=.15)
    assert station_score(dict(x,label='n'),s)==station_score(dict(x,label='attack'),s)
    assert station_score(dict(x,point_concentration=None),s) is None


def test_fixed_32_apdu_windows_bind_to_same_features_and_never_cross_gap():
    event=lambda i:dict(kind='I',server=True,time=i*.01,type_id=36,objects=[dict(ioa=i%8)])
    runs=[('g',[event(i) for i in range(31)]),('g',[event(i) for i in range(33)])]
    rows=timing_rows(runs,'sender_shape')
    assert len(rows)==1
    assert attach_concentration(runs,rows)[0]['point_concentration']==.125


def test_insufficient_data_and_single_timestamp_have_no_decision():
    profile=dict(schema='normal-support-v2',width=32,point_cutoff=.3,connection=dict(
        center=[0]*9,scale=[1]*9,reference=[[0]*9]*5,neighbors=5,cutoff=1.),station={})
    x=row(1,'x')
    x['features'][6]=1
    r=screen([x],[],profile)
    assert r['zero_span_excluded']==1 and not r['connection'] and not r['station']


def test_normal_only_checkpoint_is_never_selected_for_other_scenes():
    from iec104_native.shared_scene import create_generator
    fake=SimpleNamespace(scene_conditioned=True,checkpoint=dict(scope='normal_only'))
    with pytest.raises(ValueError,match='normal telemetry'):
        create_generator('flood',model=fake)


def test_training_filter_keeps_normal_station_six_only():
    from iec104_native.scripts.refine_normal_fields import blocks
    layout=(True,(('I',13,0,3,0,1,((100,0,()),)),))
    data=[(str(i),(1,10000,i),[(0,100,[1.],[])]) for i in [1,3,5,6]]
    assert [r[0] for r in blocks([layout],data,{})]==['6']


def test_station_handover_and_mostly_one_time_sessions_are_distinguished():
    spec = dict(center=[0., .2], scale=[.1, .1], cutoff=1.)
    def rows(key):
        return station_rows([('a', i, key(i), [i], None) for i in range(WIDTH)])[0][0]
    handover = rows(lambda i: i // 16)
    assert handover['singleton_share'] == 0
    assert station_score(handover, spec) > 1.
    assert not corroborate_station(handover, spec, 5)
    assert corroborate_station(rows(lambda i: i), spec, 5)
    assert not corroborate_station(dict(handover, singleton_share=.5), spec, 5)


def test_station_requires_low_breadth_together_with_dominant_telemetry():
    spec = dict(center=[0., .2], scale=[.1, .1], cutoff=1.)
    row = dict(session_dispersion=0., singleton_share=0., unique_points=4, point_concentration=.8)
    assert corroborate_station(row, spec, 5)
    assert not corroborate_station(dict(row, unique_points=5), spec, 5)
    assert not corroborate_station(dict(row, point_concentration=.1), spec, 5)
    assert corroborate_station(dict(row, point_concentration=None), spec, 5) is None


def test_station_counts_distinct_measurement_addresses_only():
    observations = [('x', i, 'a', [None, i % 3, None], None) for i in range(WIDTH)]
    rows, _ = station_rows(observations)
    assert rows[0]['unique_points'] == 3
