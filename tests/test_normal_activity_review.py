"""Regression controls for optional normal scheduling and supplementary evidence."""
from collections import Counter
from random import Random
from types import SimpleNamespace

import pytest

from iec104_native.connection_review import connection_votes, fit_connection_review
from iec104_native.normal_support import screen
from iec104_native.sandi_fields.normal_activity import ActivityProfile
from iec104_native.sandi_fields.normal_multiscale import STRIDE, draw_schedule
from iec104_native.sandi_fields.normal_regimes import RegimeState
from iec104_native.sandi_fields.normal_revisit import RevisitProfile
from iec104_native.sandi_fields.planning import Plan
from iec104_native.scripts.review_capture import review_views
from iec104_native.station_review import fit_review, review_station, validate_review


def profile():
    return SimpleNamespace(bands=list(range(5)), moves={},
                           paces=[[0]*n for n in (200,70,35,24,22)],
                           durations={b:{1:2, 3:1} for b in range(5)})


@pytest.mark.parametrize('size', [0,1,6,31,32,33,120,990,2111])
def test_balanced_schedule_has_exact_size_and_local_randomness(size):
    p=profile()
    assert ActivityProfile.fit_stride == STRIDE
    assert RevisitProfile.fit_stride == 64
    assert not RevisitProfile.preserve_composite
    before=draw_schedule(size,p,Random(50))
    new=draw_schedule(size,p,Random(50),balanced=True)
    assert len(new)==size and set(new)<=set(p.bands)
    assert new==draw_schedule(size,p,Random(50),balanced=True)
    assert before==draw_schedule(size,p,Random(50))
    if size>500:
        assert set(new)==set(p.bands)
        assert Counter(new)[0]<Counter(before)[0]


def test_multi_asdu_is_protected_only_in_new_policy():
    one=('I',36,0,3,0,1,((6,0,()),))
    other=('I',34,0,3,0,1,((9,0,()),))
    grouped=(True,(one,other))
    simple=(True,(one,))
    p=SimpleNamespace(layouts={0:grouped,1:simple},hits={0:{6},1:{6}},covered={6},
                      by_band={(4,None,None):{0:50}},bundles={1:5})
    state=SimpleNamespace(profile=p,band=4,prev=None,older=None,rng=Random(42),pending=set())
    plan=Plan(grouped,8,'background')
    p.preserve_composite=True
    assert RegimeState._background_plan(state,plan,False).layout==grouped
    p.preserve_composite=False
    assert RegimeState._background_plan(state,plan,False).layout==simple
    protected=Plan(grouped,1,'interrogation')
    assert RegimeState._background_plan(state,protected,False) is protected


@pytest.mark.parametrize('policy', ['auto','activity_v7','multiscale_v5'])
def test_cli_opt_in_keeps_original_default(policy,monkeypatch,tmp_path):
    import sys
    from iec104_native.scripts import make_scene_pcap as cli
    requests=[]
    def fake(scene,**args):
        requests.append((scene,args['normal_policy']))
        return dict(budgets=[32],endpoints=[],checkpoint={},verified=True)
    monkeypatch.setattr(cli,'generate_full',fake)
    args=['cmd','--scenario','normal','--out',str(tmp_path/'check.pcap')]
    if policy!='auto':
        args+=['--normal-policy',policy]
    monkeypatch.setattr(sys,'argv',args)
    cli.main()
    assert requests==[('normal',policy)]


def normal(v,n=100):
    return [dict(label='NORMAL',point_concentration=v) for _ in range(n)]


def test_calibration_rejects_labels_low_support_and_wrong_reference():
    with pytest.raises(ValueError):
        fit_review({1:normal(.2),2:normal(.5,98)},'baseline')
    data={1:normal(.2),2:normal(.5)}
    m=fit_review(data,'baseline')
    assert m['upper']==.5
    validate_review(m,'baseline')
    with pytest.raises(ValueError):
        validate_review(m,'other')
    data[2][0]['label']='MIXED'
    with pytest.raises(ValueError):
        fit_review(data,'baseline')


def make_profile():
    v3=dict(schema='normal-support-v3',width=32,point_cutoff=.4,breadth_floor=8,
            station=dict(center=[0.,.2],scale=[.1,.1],cutoff=1.),
            connection=dict(center=[0.]*9,scale=[1.]*9,reference=[[0.]*9]*5,
                            neighbors=5,cutoff=1.))
    station=fit_review({1:normal(.2),2:normal(.5)},'x')
    time=dict(schema='connection-review-v1',width=32,profile_sha256='x',
              models=[dict(v3['connection'],cutoff=t) for t in [1.,1.,1.,5.,5.]])
    return v3,station,time


def test_priority_never_suppresses_session_evidence_or_invents_evidence():
    v3,model,_=make_profile()
    r=dict(point_concentration=.5,unique_points=5,session_dispersion=0.,singleton_share=.0)
    low=review_station(r,v3,model)
    assert low['original'] and not low['priority']
    assert review_station(dict(r,point_concentration=.6),v3,model)['priority']
    assert review_station(dict(r,session_dispersion=.9,singleton_share=.6),v3,model)['priority']
    assert review_station(dict(r,point_concentration=None),v3,model)['priority'] is None
    assert not review_station(dict(r,unique_points=20,point_concentration=.8),v3,model)['original']
    with pytest.raises(ValueError):
        review_station(dict(r,point_concentration=float('nan')),v3,model)


def test_normal_folds_disjoint_and_held_out_once():
    data=[dict(group='g'+str(k),features=[i/5.]+[0.]*8) for k in range(10) for i in range(20)]
    m,folds=fit_connection_review(data,'key')
    names=[name for f in folds for name in f['heldout_connections']]
    assert len(m['models'])==5 and len(names)==len(set(names))==10
    assert all(len(s['reference'])==160 for s in m['models'])
    with pytest.raises(ValueError):
        fit_connection_review(data[:80],'key')
    with pytest.raises(ValueError):
        fit_connection_review(data+[dict(data[0],label='ATTACK')],'key')


def test_review_keeps_original_output_and_rejects_missing_span():
    v3,station,time=make_profile()
    rows=[dict(group='a',features=[2.]+[0.]*8,point_concentration=.1),
          dict(group='a',features=[1.]*9,point_concentration=.8)]
    base=screen(rows,[],v3)
    result=review_views(rows,[],v3,station,time,'x','file')
    assert result['zero_span_excluded']==1
    assert result['summary']['station']['priority']['flagged'] is None
    row=result['connection'][0]
    assert row['normal_reference_votes']==3 and row['time_priority']
    assert all(row[k]==v for k,v in base['connection'][0].items())
    assert not row['corroborated']
    with pytest.raises(ValueError):
        connection_votes([rows[1]['features']],time,'x')
    with pytest.raises(ValueError):
        connection_votes([],time,'wrong')
    empty=review_views([],[],v3,station,time,'x','file')
    assert empty['summary']['connection']['time_priority']['status']=='insufficient_evidence'


def test_instruction_disagreement_retained_after_successful_correction():
    from iec104_native.scripts.check_receipt import audit
    known=dict(sessions=1,packets=1000)
    entry=dict(evidence=dict(type='normal',**known),model_query=dict(type='normal',packets=1000,sessions=1000),
               result=dict(task='iec104.normal',params=known))
    q=dict(input_sha256='x',protocol=dict(packet_count=1000,tcp_flows=1))
    r=audit(entry,q,'x')
    assert r['count_status']=='matched' and r['model_state']=='disagreement'
    assert r['discrepancies']['sessions']['resolved']==1
    with pytest.raises(ValueError):
        audit(entry,q,'other')


def test_archived_record_count_is_not_unique_coverage():
    from iec104_native.scripts.check_receipt import audit
    entry=dict(evidence=dict(ports=20),model_query=None,
               result=dict(task='iec104.portscan',params=dict(targets=1,rounds=1)))
    q=dict(sha256='x',packets=20,distinct_destination_ports=12,target_count=1)
    assert audit(entry,q,'x')['count_status']=='mismatch'
    assert audit(entry,dict(q,target_count=3),'x')['count_status']=='insufficient_evidence'
