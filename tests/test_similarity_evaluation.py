"""Leakage and feature-contract checks for the descriptive similarity experiment."""
from iec104_native.scripts.eval_similarity import features, windows, discriminate


def records(ca=1,addr=100):
    return [((True,(('I',13,0,3,0,ca,((addr,0,()),)),)),1000,[float(i)]) for i in range(64)]


def test_feature_identity_invariance():
    assert features(records(1,100))==features(records(999,9000))


def test_first_gap_is_not_a_window_boundary_artifact():
    a=records();b=list(a);b[0]=(a[0][0],999999999,a[0][2])
    assert features(a)==features(b)


def test_windows_nonoverlap_and_connection_identity():
    out=windows([('a',records())]);assert len(out)==2
    assert {r['group'] for r in out}=={'a'}


def test_identical_distributions_and_group_disjointness():
    real=[];syn=[]
    for i in range(3):
        real.extend(windows([(f'real:{i}',records())]))
        syn.extend(windows([(f'synthetic:{i}',records())]))
    r=discriminate(real,syn)
    assert r['summary']['all']['roc_auc']['mean']==.5
    assert r['summary']['all']['accuracy']['mean']==.5
    for fold in r['folds']:assert not set(fold['train_groups'])&set(fold['test_groups'])


def test_single_connection_not_row_split():
    assert discriminate(windows([('r',records())]),windows([('s',records())]))['status']=='insufficient_independent_connections'
