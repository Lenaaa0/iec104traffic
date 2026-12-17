"""Window synthesis and read-only delivery checks on fictitious categorical data."""
from collections import Counter
import numpy as np
import pytest

from iec104_native.offline_descriptors import augment_shapes, check_shape, summarize_windows
from iec104_native.offline_receipt import scan_counts, status


def row(group, size, ac=1, zeros=0):
    return dict(group=group,features=[.1,.2,.3,.5,1.,size,zeros/31,ac, .1 if ac else 0.])


def test_summaries_are_reproducible_group_local_and_novel():
    training=[row(k, .01*i) for k in ('s1','s2','s3') for i in range(1,15)]
    a=augment_shapes(training,16,8,blocked_groups=['test'])
    assert a==augment_shapes(training,16,8,blocked_groups=['test'])
    balance=Counter(v['group'] for v in a)
    assert max(balance.values())-min(balance.values())==1
    assert len({tuple(x['features']) for x in a})==16
    for r in a:
        left,right=[training[i] for i in r['parents']]
        assert r['group']==left['group']==right['group']
        assert all(r['features']!=p['features'] for p in training)
        f=r['fraction']
        np.testing.assert_allclose(r['features'],np.array(left['features'])*(1-f)+np.array(right['features'])*f)


def test_never_mix_groups_or_interpolate_discrete_indicators():
    with pytest.raises(ValueError):
        augment_shapes([row('A',.2),row('B',.8)],3,1,blocked_groups=[])
    with pytest.raises(ValueError):
        augment_shapes([row('A',.2,ac=1),row('A',.8,ac=0)],3,1,blocked_groups=[])
    with pytest.raises(ValueError):
        augment_shapes([row('A',.2),row('A',.8,zeros=1)],3,1,blocked_groups=[])
    with pytest.raises(ValueError,match='held-out'):
        augment_shapes([row('A',.2),row('A',.8)],3,1,blocked_groups=['A'])


@pytest.mark.parametrize('i,x',[(0,-1),(3,.02),(5,np.nan),(6,1),(6,.11),(7,.5),(8,-1.1)])
def test_unusable_windows_are_rejected(i,x):
    v=row('test',.3)['features']
    v[i]=x
    with pytest.raises(ValueError):
        check_shape(v)


def test_observed_windows_do_not_cross_capture_gaps_or_invent_timestamps():
    events=[dict(time=.01*i,server=True,kind='I') for i in range(32)]
    partial=summarize_windows([('a',events[:20]),('a',events[:12])])
    assert not partial['windows'] and partial['zero_span_excluded']==0
    tied=summarize_windows([('a',events[:1]*32)])
    assert not tied['windows'] and tied['zero_span_excluded']==1
    assert len(summarize_windows([('a',events)])['windows'])==1


def counts(data, targets=1, rounds=1, scope='total', explicit=True):
    return scan_counts(data, dict(targets=targets,rounds=rounds,scope=scope,ports=3),
                       {'ports':3} if explicit else {})


def test_record_budget_and_distinct_count_diverge():
    data=[('A',1),('A',2),('A',1)]
    result=counts(data)
    assert result['checks']['record_budget']
    assert result['repeated_within_target']==1
    assert status(result['checks'])=='mismatch'
    assert status(counts(data,explicit=False)['checks'])=='matched'


def test_distinct_counts_use_separate_groups_and_unknown_rounds_are_preserved():
    data=[('A',1),('A',2),('A',3)]
    two=data+[('B',1),('B',2),('B',3)]
    result=counts(two,targets=2,scope='each')
    assert result['distinct_global']==3
    assert result['distinct_per_target']==[3,3]
    assert status(result['checks'])=='matched'
    assert status(counts(two[:-1],targets=2,scope='each')['checks'])=='mismatch'
    assert status(counts(data+data,rounds=2)['checks'])=='insufficient_evidence'
    assert status(counts(data[:2]+[('B',1)],targets=2)['checks'])=='matched'
