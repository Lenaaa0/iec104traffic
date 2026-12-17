"""Revisit and calibration controls, using small fictitious observations."""
from collections import Counter
from types import SimpleNamespace
from random import Random
import numpy as np
import pytest

from iec104_native.sandi_fields.normal_revisit import VisitHistory, RevisitLaw, age_bin, RevisitState
from iec104_native.sandi_fields.planning import shape, Plan
from iec104_native.sandi_fields.normal_regimes import RegimeState
from iec104_native.downstream_calibration import ScoreCalibration, evaluate_scores, fit_calibration


def analog(addr,tid=34):
    return ('I',tid,0,3,0,1,((addr,0,(0,0,0,0,0)),))


def test_revisit_two_clocks_and_reset():
    history=VisitHistory()
    key=((True,1,91),)
    assert history.category(key) is None
    history.record((True,(analog(91),analog(8),analog(10))))
    assert (history.apdu, history.ordinal)==(3,3)
    assert history.category(key)==(0,0)
    for i in range(25):
        history.record((False,(('S',),)))
    assert (history.apdu,history.ordinal)==(28,3)
    assert history.category(key)==(0,2)
    assert VisitHistory().category(key) is None


def test_repeated_reports_in_one_apdu_share_the_frame_index():
    frame=analog(7)[:-1]+(((7,0,()),(9,0,())),)
    state=VisitHistory()
    state.record((True,(frame,)))
    assert state.last[(True,1,7)]==(1,1)
    assert state.last[(True,1,9)]==(1,2)


@pytest.mark.parametrize('n,b',[(3,0),(4,1),(5,1),(6,2),(8,2),(9,3),(12,3),(13,4)])
def test_bin_boundaries(n,b):
    assert age_bin(n,(3,5,8,12,20,32))==b


def test_fit_excludes_gap_and_preserves_all_legal_support():
    layouts=[(True,(analog(91),)),(True,(analog(92),)),(True,(analog(13,36),))]
    run=[(2 if i%2 else (i//2)%2,100,[float(i)], [0]) for i in range(32)]
    flows=[('x',(1,10000,6),run+[None]+run)]
    sh=shape(layouts[0])
    law=RevisitLaw(layouts,flows,(True,1,13,13),1000,{sh:Counter({0:40,1:40})})
    assert law.total==32 and sum(law.follow.values())==30
    assert sum(law.observed.values())==pytest.approx(sum(law.expected.values()))
    state=VisitHistory()
    for _ in range(8):state.record(layouts[0])
    weights=law.candidates(1,sh,state)
    assert set(weights)=={0,1} and all(w>0 for w in weights.values())
    assert law.candidates(4,sh,state) is None


def test_shape_and_gap_budget_survive_reselection(monkeypatch):
    l=(True,(analog(91),));r=(True,(analog(92),))
    p=Plan(l,51,'background',True)
    dummy=object.__new__(RevisitState)
    dummy.profile=SimpleNamespace(law=SimpleNamespace(candidates=lambda *a:{1:1,2:50}),layouts={1:l,2:r})
    dummy.usage=Counter();dummy.visits_state=VisitHistory();dummy.band=1;dummy.visit_rng=Random(83)
    monkeypatch.setattr(RegimeState,'_background_plan',lambda s,plan,req:plan)
    result=dummy._background_plan(p,False)
    assert result.neural_gap and result.gap_us==51 and shape(result.layout)==shape(l)
    fixed=Plan(l,27,'interrogation')
    assert dummy._background_plan(fixed,False) is fixed


def calibration_fixture():
    y=np.repeat([0,1],18)
    ids=np.repeat([f'f{i}' for i in range(12)],3)
    scores=np.r_[np.linspace(.01,.15,18),np.linspace(.22,.41,18)]
    return y,scores,ids


def test_calibration_is_monotone_reproducible_and_grouped():
    y,s,g=calibration_fixture()
    c,meta=fit_calibration(y,s,g)
    assert c==fit_calibration(y,s,g)[0] and 0 < c.threshold < 1
    assert np.all(np.diff(c.predict_proba(np.linspace(0,1,201)))>=0)
    assert np.isfinite(c.predict_proba([0.,1.])).all()
    assert all(set(f['validation']).isdisjoint(f['train']) for f in meta['folds'])
    assert sorted(j for f in meta['folds'] for j in f['validation'])==sorted(set(g))
    assert evaluate_scores(y,c.predict_proba(s),g,c.threshold)['macro_f1']>evaluate_scores(y,s,g)['macro_f1']


def test_no_shared_group_or_unsupported_calibration():
    y,s,g=calibration_fixture()
    with pytest.raises(ValueError,match='overlap'):
        fit_calibration(y,s,g,blocked_groups=['f1'])
    with pytest.raises(ValueError,match='exactly one'):
        fit_calibration(y,s,np.array(['same']*len(g)))
    with pytest.raises(ValueError,match='two calibration'):
        fit_calibration(y,s,y)
    with pytest.raises(ValueError):
        fit_calibration(y,np.zeros(len(y))+np.nan,g)


def test_evidence_does_not_grow_within_a_long_flow():
    y=np.array([0,0,1,1]);s=np.array([.01,.02,.01,.9]);g=np.array(list('abcd'))
    a=evaluate_scores(y,s,g)
    b=evaluate_scores(np.r_[y,np.ones(100)],np.r_[s,np.ones(100)*.9],np.concatenate([g,['d']*100]))
    assert a['recall']==pytest.approx(.5)
    assert b['macro_f1']==pytest.approx(a['macro_f1'])
    assert b['brier']==pytest.approx(a['brier'])
    assert b['recall']==pytest.approx(a['recall'])


def test_constant_or_reversed_scores_do_not_invert_classes():
    y,s,g=calibration_fixture()
    c,_=fit_calibration(y,1-s,g)
    assert c.slope==0
    with pytest.raises(ValueError):c.predict_proba([-1.])
    assert isinstance(c,ScoreCalibration)


def test_portable_tree_limits_and_probability():
    from iec104_native.scripts.score_offline import tree_scores
    tree=[[1,-1,-1],[2,-1,-1],[0,-2,-2],[.5,-2,-2],[.5,.1,.9]]
    x=np.zeros((2,9))
    x[1,0]=.6
    np.testing.assert_allclose(tree_scores(tree,x),[.1,.9])
    tree[0][0]=0
    with pytest.raises(ValueError,match='depth'):tree_scores(tree,x)
    with pytest.raises(ValueError):tree_scores(tree,np.array([[np.nan]*9]))


def test_f1_uses_both_classes_even_at_no_positive_predictions():
    v=evaluate_scores([0,0,1,1],[0.,0.,0.,0.],['n1','n1','f1','f2'])
    assert v['macro_f1']==pytest.approx(1/3)
    assert v['recall']==0 and v['precision'] is None and v['flood_f1']==0


def test_single_timestamp_window_does_not_get_a_decision():
    from iec104_native.scripts.score_offline import informative_windows
    flat=dict(features=[0]*6+[1.,0.,0.])
    informative=dict(features=[0]*6+[30/31,0.,0.])
    assert informative_windows([flat,informative])==[informative]
    assert not informative_windows([flat])
