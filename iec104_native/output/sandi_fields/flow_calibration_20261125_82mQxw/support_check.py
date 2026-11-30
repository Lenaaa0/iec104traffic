"""Report optimistic marginal W1 lower bounds for the frozen support, for diagnosis only."""
import numpy as np
from scipy.optimize import linprog
from fit import OUT, SOURCE, SCENE, sha, read, write
from metrics import scene_rows, population

def minimum_error(rows, observed, key):
    hists=[population([r])[key] for r in rows]
    hists=[h for h in hists if h]
    xs=sorted(set(observed).union(*hists))
    def cdf(h):
        return np.cumsum([h.get(x,0.) for x in xs])[:-1]/sum(h.values())
    table=np.array([cdf(h) for h in hists]).T
    target=cdf(observed)
    m,n=table.shape
    rhs=np.r_[target,-target]
    aub=np.vstack([np.c_[table,-np.eye(m)],np.c_[-table,-np.eye(m)]])
    sol=linprog(np.r_[np.zeros(n),np.diff(xs)],A_ub=aub,b_ub=rhs,A_eq=np.r_[np.ones(n),np.zeros(m)][None,:],b_eq=[1.],bounds=(0,None),method='highs')
    assert sol.success
    return float(sol.fun)

if __name__=='__main__':
    lock=read(OUT/'lock.json')
    assert lock['artifacts']['calibration.json']==sha(OUT/'calibration.json')
    train=scene_rows(read(SOURCE/'train.json'),SCENE)
    test=population(scene_rows(read(SOURCE/'test.json'),SCENE))
    limits=read(SOURCE/'validation_limits.json')[SCENE]
    result={k:dict(infimum=minimum_error(train,test[k],k),gate=limits[k]) for k in test}
    write('support_check.json',dict(scope='Post-test diagnostic. Independent mixture per endpoint; favorable relaxation. Only scalar minimum values retained. Does not change fitted model or demonstrate generalization.',results=result))
