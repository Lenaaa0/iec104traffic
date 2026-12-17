import numpy as np
from iec104_native.evaluation.fidelity import (window_rows,discriminator,group_weights,group_permutation,oof,
                                              distribution_report,point_report,copying_report,WeightedStandardScaler)


def runs(prefix='r',n=4):
    layout=(True,(('I',13,0,3,0,1,((100,0,()),)),))
    return [(f'{prefix}{g}',[(layout,1000,[float(i)]) for i in range(64)]) for g in range(n)]


def test_identical_sources_return_chance_and_disjoint_groups():
    real=window_rows(runs('r',3));syn=window_rows(runs('s',3))
    r=discriminator(real,syn,permutations=0,controls=False)
    for m in r['models'].values():
        assert m['score']['auc']==.5
        assert m['score']['accuracy']==.5
        for fold in m['folds']:assert not set(fold['train_groups'])&set(fold['test_groups'])


def test_weights_balance_connections_and_classes_not_rows():
    y=np.array([0]*10+[0]+[1]*2);g=np.array(['a']*10+['b']+['c']*2)
    w=group_weights(y,g)
    assert np.isclose(sum(w[g=='a']),sum(w[g=='b']))
    assert np.isclose(sum(w[y==0]),sum(w[y==1]))


def test_constant_weighted_columns_are_finite():
    x=np.array([[1.,2.],[1.,3.],[1.,4.]])
    t=WeightedStandardScaler().fit(x,sample_weight=np.array([.1,.2,.7])).transform(x)
    assert np.isfinite(t).all()
    assert np.max(np.abs(t[:,0]))<1e-12


def test_identical_distribution_distances_zero_and_point_coverage():
    r=distribution_report(runs('r'),runs('s'),repeats=10)
    assert all(v==0 for v in r['pooled'].values())
    points=point_report(runs('t'),runs('r'),runs('s'))
    assert points['reference_point_coverage']==1
    copying=copying_report(runs('t'),runs('r'),runs('s'))
    assert copying['synthetic']['matches_train_fraction']==1


def test_whole_group_exact_permutation_resolution():
    x=np.array([[0.],[0.1],[1.],[1.1],[1.2]]);y=np.array([1,1,0,0,0]);g=np.array(list('abcde'))
    observed=oof(x,y,g)['score']['auc']
    r=group_permutation(x,y,g,observed,iterations=9,jobs=1)
    assert r['exact'] and r['possible_group_labelings']==10
    assert r['evaluated_labelings']==10
    assert r['p_value']>=.1


def test_canonical_content_is_invariant_to_tcp_coalescing(tmp_path):
    from scapy.all import wrpcap,Raw,TCP
    from iec104_native.scripts.accept_semantic import packets,apdu
    from iec104_native.evaluation.canonical import pcap_runs
    ps=packets([(1,apdu(i,0)) for i in range(32)],False)
    for p in ps:p.time=1700000000
    a=tmp_path/'split.pcap';b=tmp_path/'joined.pcap';wrpcap(str(a),ps)
    joined=ps[0].copy();joined[TCP].remove_payload();joined=joined/Raw(b''.join(bytes(p[TCP].payload) for p in ps));joined.time=1700000000
    wrpcap(str(b),[joined])
    ra,_=pcap_runs(a,'a');rb,_=pcap_runs(b,'b')
    assert window_rows(ra)[0]['features']==window_rows(rb)[0]['features']


def test_invalid_quality_is_not_counted_as_usable_numeric_value():
    from iec104_native.evaluation.canonical import normalize_legacy
    r=normalize_legacy(runs('r'));s=normalize_legacy(runs('s'))
    for _,seq in s:
        for e in seq:
            for obj in e['objects']:obj['quality']=128
    p=point_report(r,r,s)
    assert p['observed_point_coverage']==1
    assert p['reference_point_coverage']==0


def test_time_tag_variants_are_compatible_numeric_channels():
    from iec104_native.evaluation.canonical import normalize_legacy
    real=normalize_legacy(runs('r',1));synthetic=normalize_legacy(runs('s',1))
    for _,seq in synthetic:
        for e in seq:e['type_id']=36
    p=point_report(real,real,synthetic)
    assert p['logical_point_coverage']==1
    assert p['reference_point_coverage']==1
    assert p['observed_point_coverage']==0  # exact TypeID representation differs


def test_matched_budget_coverage_does_not_claim_independent_new_flows():
    from iec104_native.evaluation.fidelity import matched_point_coverage
    r=matched_point_coverage(runs('r'),runs('s',2),repeats=10)
    assert r['real_snippet_coverage_p025_p50_p975']==[1,1,1]
    assert r['synthetic_snippet_coverage_p025_p50_p975']==[1,1,1]
