import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

OUT=Path(__file__).resolve().parent
BASE=Path(sys.argv[1]).resolve()
PREV=Path(sys.argv[2]).resolve()
sys.path[:0]=[str(PREV),str(BASE)]
from fit import make_models, normalize
from metrics import population, distances, scene_rows

SCENE='lab_flood'
KEYS=('windows','delta')

def read(path):
    return json.loads(path.read_text())

def write(name,data):
    p=OUT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    t.replace(p)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def histograms(rows):
    return [population([row]) for row in rows]

def conditioned_arrays(hists,key,x):
    counts=np.array([[h[key].get(i,0.) for i in x] for h in hists])
    return counts.cumsum(axis=1)[:,:-1],counts.sum(axis=1)

def target_blocks(blocks,length):
    # Work in training ranks retained from the full split. Never bridge a CV holdout gap.
    rows=[r for b in blocks for r in b]
    return [rows[i:i+length] for i in range(len(rows)-length+1)
            if rows[i+length-1]['rank']-rows[i]['rank']==length-1]

def robust_weights(blocks,prior,pweights,limits,cfg):
    rows=[r for b in blocks for r in b]; n=len(rows)
    targets=[population(chunk) for chunk in target_blocks(blocks,cfg['block_length'])]
    assert targets
    prior_hist=histograms(prior)
    empirical=histograms(rows)
    f=cfg['prior_fraction']
    channels=[]
    for key in KEYS:
        x=sorted(set().union(*(h[key] for h in empirical+prior_hist)))
        c,m=conditioned_arrays(empirical,key,x)
        pc,pm=conditioned_arrays(prior_hist,key,x)
        prior_c=pweights@pc
        prior_m=pweights@pm
        for h in targets:
            if not h[key]:continue
            values=[h[key].get(v,0.) for v in x]
            target=np.cumsum(values)[:-1]/sum(values)
            channels.append(((1-f)*(c-m[:,None]*target),f*(prior_c-prior_m*target),
                np.diff(x),(1-f)*m,f*prior_m,limits[key]))
    def risk(w):
        return max(float((np.abs(w@a+b)@dx)/((w@mass+prior_mass)*limit))
                   for a,b,dx,mass,prior_mass,limit in channels)
    # At fixed radius the conditional W1 constraint is linear after introducing absolute-value slacks.
    # Arrange the residuals for every target and endpoint into one sparse LP.
    a=np.vstack([x[0].T for x in channels]); b=np.concatenate([x[1] for x in channels])
    size=len(b); q=len(channels)
    zeros=lambda h,w:csr_matrix((h,w))
    upper=hstack([csr_matrix(a),-eye(size),zeros(size,n)])
    lower=hstack([csr_matrix(-a),-eye(size),zeros(size,n)])
    close_up=hstack([eye(n),zeros(n,size),-eye(n)])
    close_lo=hstack([-eye(n),zeros(n,size),-eye(n)])
    abs_mat=vstack([upper,lower,close_up,close_lo],format='csr')
    u=np.ones(n)/n
    abs_rhs=np.r_[-b,b,u,-u]
    widths=np.concatenate([x[2] for x in channels])
    ix=np.repeat(np.arange(q),[len(x[2]) for x in channels])
    local=csr_matrix((widths,(ix,np.arange(size))),shape=(q,size))
    mass=np.vstack([x[3]*x[5] for x in channels]); pm=np.array([x[4]*x[5] for x in channels])
    eq=hstack([csr_matrix(np.ones((1,n))),zeros(1,size+n)])
    obj=np.r_[np.zeros(n+size),np.ones(n)]
    bounds=[(0,cfg['residual_weight_cap_multiple']/n)]*n+[(0,None)]*(size+n)
    def solve(radius):
        last=hstack([csr_matrix(-radius*mass),local,zeros(q,n)])
        res=linprog(obj,A_ub=vstack([abs_mat,last],format='csr'),b_ub=np.r_[abs_rhs,radius*pm],
                    A_eq=eq,b_eq=[1.],bounds=bounds,method='highs')
        if res.status==2:return None
        if not res.success:raise RuntimeError(res.message)
        return normalize(np.maximum(res.x[:n],0))
    lo=0.;hi=risk(u); result=u
    while hi-lo>cfg['lp_tolerance']:
        mid=(lo+hi)/2
        w=solve(mid)
        if w is None:lo=mid
        else:hi=mid;result=w
    assert risk(result)<=hi+1e-5
    return normalize(np.r_[f*pweights,(1-f)*result]),dict(blocks=len(targets),risks=[risk(u),risk(result)],bracket=[lo,hi])

def fit_set(blocks,prior,pweights,cfg,limits,prev_cfg):
    old,_=make_models(blocks,prior,pweights,prev_cfg,limits)
    alpha=read(PREV/'lock.json')['alpha']
    rows,w0=old[alpha]
    w1,diag=robust_weights(blocks,prior,pweights,limits,cfg)
    return rows,{str(a):normalize((1-a)*w0+a*w1) for a in cfg['candidate_blends']},diag

def fit():
    cfg=read(OUT/'protocol.json'); prev_cfg=read(PREV/'protocol.json')
    prior=read(BASE/'selected.json')
    prior_lock=read(PREV/'lock.json')
    for p,v in prior_lock['source'].items():
        assert digest(BASE/p)==v
    assert read(BASE/'split.json')[SCENE]['sha256']==cfg['independent_capture_inventory']['unpacked_sha256']
    tr=sorted(scene_rows(read(BASE/'train.json'),SCENE),key=lambda r:int(r['stream']))
    for i,r in enumerate(tr):r['rank']=i
    blocks=[[tr[i] for i in ix] for ix in np.array_split(np.arange(len(tr)),5)]
    val=scene_rows(read(BASE/'validation.json'),SCENE)
    limits=read(BASE/'validation_limits.json')[SCENE]
    dev={str(a):[] for a in cfg['candidate_blends']}; diagnostics=[]
    for i,test_block in enumerate(blocks):
        parts=[b for j,b in enumerate(blocks) if i!=j]
        proxy=[r for b in parts for r in b]
        rows,candidates,info=fit_set(parts,proxy,normalize(np.ones(len(proxy))),cfg,limits,prev_cfg)
        diagnostics.append(info)
        for key,w in candidates.items():dev[key].append(distances(population(rows,w),population(test_block)))
    p=normalize(prior['probabilities'][SCENE]); prior_rows=scene_rows(prior['bank'],SCENE)
    rows,candidates,info=fit_set(blocks,prior_rows,p,cfg,limits,prev_cfg)
    clean=[{k:v for k,v in r.items() if k not in ('rank','stream','scene')} for r in rows]
    parent_model=read(PREV/'calibration.json')
    assert clean==parent_model['rows']
    # Keep the deployed parent's exact weights to avoid changes due to solver drift.
    w0=normalize(parent_model['weights'])
    w1=candidates['1']
    candidates={str(a):normalize((1-a)*w0+a*w1) for a in cfg['candidate_blends']}
    validation={key:distances(population(rows,w),population(val)) for key,w in candidates.items()}
    def risk(s):return max(s[k]/limits[k] for k in KEYS)
    def grade(key):return (max(risk(s) for s in dev[key]+[validation[key]]),risk(validation[key]),float(key))
    winner=min(candidates,key=grade)
    write('development.json',dict(oof=dev,validation=validation,selection={k:grade(k) for k in dev},
        winner=winner,fold_details=diagnostics,full_details=info))
    write('model.json',dict(rows=clean,weights=candidates[winner].tolist()))
    draws={str(seed):np.searchsorted(candidates[winner].cumsum(),
            np.random.default_rng(seed).random(128)).clip(0,len(rows)-1).tolist() for seed in range(801,817)}
    write('draws.json',draws)
    write('lock.json',dict(winner=winner,files={k:digest(OUT/k) for k in
        ['protocol.json','stability.py','development.json','model.json','draws.json']},
        previous=digest(PREV/'calibration.json'),base=digest(BASE/'summary.pt')))
    print('selection locked',winner,flush=True)

def score():
    lock=read(OUT/'lock.json')
    for k,v in lock['files'].items():assert digest(OUT/k)==v
    assert lock['previous']==digest(PREV/'calibration.json') and lock['base']==digest(BASE/'summary.pt')
    from evaluate import generate
    model=read(OUT/'model.json'); draws=read(OUT/'draws.json')
    goldrows=read(BASE/'test.json')
    test=population(scene_rows(goldrows,SCENE))
    limits=read(BASE/'validation_limits.json')[SCENE]
    parent=read(PREV/'report.json')
    fixed={r['metric']:r for r in parent['flood']}
    scores=[distances(population([model['rows'][i] for i in ix]),test) for ix in draws.values()]
    exact=distances(population(model['rows'],model['weights']),test)
    rows=[]
    for k in (*KEYS,'n'):
        vals=np.array([s[k] for s in scores]); v=float(np.median(vals)); limit=limits[k]
        rows.append(dict(metric=k,previous=fixed[k]['current'],current=v,exact=exact[k],limit=limit,
            passing_seeds=int(np.sum(vals<=limit)),seeds=len(vals),passed=v<=limit,p10=float(np.quantile(vals,.1)),p90=float(np.quantile(vals,.9))))
    normal=generate('site_normal',read(BASE/'selected.json'),read(BASE/'train.json'))
    normal_ref=population(scene_rows(goldrows,'site_normal'))
    normal_err=[distances(population(byarm['model']),normal_ref) for byarm in normal.values()]
    normal_metrics={k:float(np.median([r[k] for r in normal_err])) for k in exact}
    assert all(abs(v-parent['normal'][k])<1e-9 for k,v in normal_metrics.items())
    write('results.json',dict(winner=lock['winner'],flood=rows,normal=normal_metrics,normal_reproduced=True,
         seed_errors=scores,scope='Same-capture retest of aggregate statistics.'))
    with (OUT/'comparison.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('complete',[(r['metric'],r['current'],r['passed']) for r in rows],flush=True)

if __name__=='__main__':
    {'fit':fit,'score':score}[sys.argv[3]]()
