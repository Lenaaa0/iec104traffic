"""Predeclared supplementary tasks; never replace the original all-feature task.

Both classes use server-to-master I frames. Timing-only removes COT, TypeID,
addresses, payload values, sizes and direction shortcuts. Type-1/single-object
conditioning controls message composition. Shape-only also removes mean rate.
Labels remain capture labels, NOT ground truth of attack effect on a device.
"""
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix
from .fidelity import model,fit,metrics,group_weights,bootstrap_oof,autocorrelation

TASKS=('sender_timing','sender_shape','type1_single_timing','type1_single_shape')


def timing_rows(runs,task,width=32,cap=64):
    if task not in TASKS:raise ValueError(task)
    grouped={}
    for group,seq in runs:
        selected=[e for e in seq if e['server'] and e['kind']=='I' and (task.startswith('sender_') or (e['type_id']==1 and e['object_count']==1))]
        for start in range(0,len(selected)-width+1,width):
            w=selected[start:start+width]
            # Match canonical.py's microsecond resolution before calculating shape.
            # Epoch-sized floats otherwise leak roundoff into normalized timing.
            gaps=np.rint(np.diff([e['time'] for e in w])*1_000_000)/1000
            if not np.isfinite(gaps).all() or np.any(gaps<0):continue
            if task.endswith('shape'):
                mean=gaps.mean();gaps=gaps/mean if mean>0 else gaps
            # Floating subtraction of capture timestamps must not turn a constant
            # interval into an arbitrary correlation of roundoff noise.
            ac=None if np.std(gaps)<=1e-6*max(1,abs(float(np.mean(gaps)))) else autocorrelation(gaps)
            f=[*np.quantile(gaps,[.1,.25,.5,.75,.9]),float(gaps.std()),float(np.mean(gaps==0)),float(ac is not None),ac or 0]
            grouped.setdefault(group,[]).append(dict(group=group,features=f))
    rows=[]
    for group,rs in sorted(grouped.items()):
        rows.extend(rs[i] for i in np.linspace(0,len(rs)-1,min(cap,len(rs)),dtype=int))
    return rows


def balanced_sample(rows,n,rng):
    # Round-robin connections prevents a long flow monopolising the budget.
    if not 0<=n<=len(rows):raise ValueError('Sample exceeds available windows')
    pools={g:[] for g in sorted({r['group'] for r in rows})}
    for r in rows:pools[r['group']].append(r)
    for p in pools.values():rng.shuffle(p)
    result=[]
    while len(result)<n:
        active=[g for g,p in pools.items() if p];rng.shuffle(active)
        for g in active:
            result.append(pools[g].pop())
            if len(result)==n:return result
    return result


def hard_utility_report(rn,rf,tn,tf,sn,sf,seeds=(1128,1129,1130)):
    out={}
    for task in TASKS:
        cohorts=[timing_rows(r,task) for r in (rn,rf,tn,tf,sn,sf)]
        counts=[len(r) for r in cohorts];connections=[len({x['group'] for x in r}) for r in cohorts]
        item=dict(rows=dict(zip(('real_train_normal','real_train_flood','real_test_normal','real_test_flood','synthetic_normal','synthetic_flood'),counts)),connections=connections)
        n=min(counts[0]//2,counts[1]//2,counts[4],counts[5])
        if n<2 or min(counts[2:4])<2 or min(connections)<2:
            item.update(status='not_assessed_insufficient_conditional_support',matched_budget_per_class=n);out[task]=item;continue
        test=cohorts[2]+cohorts[3];y=np.array([0]*counts[2]+[1]*counts[3]);g=np.array([r['group'] for r in test]);x=np.array([r['features'] for r in test]);weights=group_weights(y,g)
        results=[]
        for seed in seeds:
            rng=np.random.default_rng(seed)
            train_n=balanced_sample(cohorts[0],2*n,rng);train_f=balanced_sample(cohorts[1],2*n,rng)
            syn_n=balanced_sample(cohorts[4],n,rng);syn_f=balanced_sample(cohorts[5],n,rng)
            for name,normal,flood in [('TRTR',train_n[:n],train_f[:n]),('TSTR',syn_n,syn_f),('TRTR_double_budget',train_n,train_f),('real_plus_synthetic',train_n[:n]+syn_n,train_f[:n]+syn_f)]:
                rows=normal+flood;yy=np.array([0]*len(normal)+[1]*len(flood));gg=np.array([r['group'] for r in rows]);m=model('rf',seed)
                fit(m,np.array([r['features'] for r in rows]),yy,group_weights(yy,gg));prob=m.predict_proba(x)[:,1]
                results.append(dict(seed=seed,mode=name,**metrics(y,prob,weights),macro_f1=float(f1_score(y,prob>=.5,average='macro',sample_weight=weights)),
                    connection_bootstrap_ci=bootstrap_oof(y,prob,g),confusion_matrix_unweighted=confusion_matrix(y,prob>=.5).tolist(),train_rows_per_class=len(normal)))
        summary={mode:{metric:float(np.mean([r[metric] for r in results if r['mode']==mode])) for metric in ('auc','accuracy','macro_f1')} for mode in ('TRTR','TSTR','TRTR_double_budget','real_plus_synthetic')}
        item.update(status='retrospective_diagnostic',matched_budget_per_class=n,results=results,seed_mean=summary,
                    mixed_minus_equal_budget_auc=summary['real_plus_synthetic']['auc']-summary['TRTR_double_budget']['auc'],
                    warning='One original capture per class; connection bootstrap is conditional on this capture, not cross-site confidence. Few conditional flows can make intervals unreliable.')
        out[task]=item
    return dict(version='hard-utility-v2',width=32,time_resolution='microsecond',seeds=list(seeds),tasks=out,
                label_scope='capture normal/flood labels only; no claim of device impact or per-packet attack ground truth',
                primary_benchmark_unchanged=True,selection='conditions and tasks fixed before inspecting scores; all outcomes, including insufficient support, retained')
