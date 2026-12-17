"""Grouped, multi-axis fidelity analysis. No generator fitting or test-driven tuning."""
from collections import Counter,defaultdict
import hashlib
import itertools
import json
import math
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp,wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,roc_auc_score,f1_score,confusion_matrix
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import StandardScaler
# Frozen v2 feature vocabulary: extending the semantic decoder must not silently
# add classifier columns and change the established primary benchmark.
SPECS = (1,3,9,11,13,30,31,34,35,36,100,103)
from .canonical import normalize_legacy


def js(a,b):
    keys=sorted(set(a)|set(b),key=str)
    if not keys or not sum(a.values()) or not sum(b.values()):return None
    return float(jensenshannon([a.get(k,0) for k in keys],[b.get(k,0) for k in keys],base=2))


def autocorrelation(values):
    v=np.asarray(values,float)
    if len(v)<3 or np.std(v[:-1])==0 or np.std(v[1:])==0:return None
    return float(np.corrcoef(v[:-1],v[1:])[0,1])


def enhanced_features(seq):
    result={};types=Counter();causes=Counter();values=defaultdict(list);delta=defaultdict(list);seen={};points=set()
    counts=[];sizes=[];invalid=0;objects=0;labels=[]
    for e in seq:
        sizes.append(e['bytes']);labels.append('S' if e['kind']=='S' else f"I{e['type_id']}:C{e['cot']}")
        if e['kind']!='I':continue
        tid=e['type_id'];types[tid]+=1;causes[e['cot']]+=1;counts.append(e['object_count'])
        for o in e['objects']:
            objects+=1;invalid+=bool(o['nonfinite'] or o['quality'] is not None and o['quality']&128)
            if tid in (100,103):continue
            key=(e['server'],e['ca'],tid,o['ioa']);points.add(key)
            if o['value'] is not None and not (o['quality'] is not None and o['quality']&128):
                value=float(o['value']);values[tid].append(value)
                if key in seen:delta[tid].append(abs(value-seen[key]))
                seen[key]=value
    total=max(1,sum(types.values()))
    for tid in sorted(SPECS):result[f'type_{tid}_fraction']=types[tid]/total
    result['type_other_fraction']=sum(v for k,v in types.items() if k not in SPECS)/total
    for cause in (1,2,3,5,6,7,8,9,10,20):result[f'cot_{cause}_fraction']=causes[cause]/total
    result['cot_other_fraction']=sum(v for k,v in causes.items() if k not in (1,2,3,5,6,7,8,9,10,20))/total
    result['server_fraction']=sum(e['server'] for e in seq)/len(seq)
    result['s_frame_fraction']=sum(e['kind']=='S' for e in seq)/len(seq)
    result['unknown_content_fraction']=sum(not e['supported'] for e in seq)/len(seq)
    result['invalid_quality_fraction']=invalid/max(1,objects)
    result['unique_points_per_apdu']=len(points)/len(seq)
    for name,x in [('object_count',counts),('apdu_bytes',sizes)]:
        for q,v in zip((10,50,90),np.quantile(x,[.1,.5,.9]) if x else [0,0,0]):result[f'{name}_p{q}']=float(v)
    for tid in sorted(set(SPECS)-{100,103}):
        for name,x in [('value',values[tid]),('delta',delta[tid])]:
            result[f'{name}_{tid}_present']=float(bool(x))
            for q,v in zip((10,50,90),np.quantile(x,[.1,.5,.9]) if x else [0,0,0]):result[f'{name}_{tid}_p{q}']=float(np.sign(v)*np.log1p(abs(v)))
    gaps=np.array([e['gap_us']/1000 for e in seq[1:]],float)
    for q,v in zip((10,50,90),np.quantile(gaps,[.1,.5,.9]) if len(gaps) else [0,0,0]):result[f'timing_gap_ms_p{q}']=float(v)
    result['timing_gap_cv']=float(gaps.std()/gaps.mean()) if len(gaps) and gaps.mean()>0 else 0
    result['timing_zero_fraction']=float(np.mean(gaps==0)) if len(gaps) else 0
    ac=autocorrelation(gaps);result['timing_lag1_defined']=float(ac is not None);result['timing_lag1']=0 if ac is None else ac
    for limit in (1,10,100):result[f'timing_gap_gt_{limit}ms']=float(np.mean(gaps>limit)) if len(gaps) else 0
    transitions=Counter(zip(labels,labels[1:]));n=sum(transitions.values())
    result['transition_entropy']=-sum(v/n*math.log2(v/n) for v in transitions.values()) if n else 0
    result['repeated_message_kind_fraction']=sum(v for (a,b),v in transitions.items() if a==b)/max(1,n)
    return result


def canonical(runs):
    return normalize_legacy(runs) if runs and runs[0][1] and not isinstance(runs[0][1][0],dict) else runs


def window_rows(runs,width=32,cap=64):
    groups=defaultdict(list)
    for group,seq in canonical(runs):
        for i in range(0,len(seq)-width+1,width):groups[group].append(enhanced_features(seq[i:i+width]))
    rows=[]
    for group,values in sorted(groups.items()):
        for i in np.linspace(0,len(values)-1,min(cap,len(values)),dtype=int):rows.append(dict(group=group,window_index=int(i),features=values[i]))
    return rows


def group_weights(y,groups):
    y=np.asarray(y);groups=np.asarray(groups);w=np.zeros(len(y),float)
    for label in np.unique(y):
        gs=np.unique(groups[y==label])
        for g in gs:
            mask=(y==label)&(groups==g);w[mask]=1/(len(gs)*sum(mask))
    return w*len(y)/sum(w)


class WeightedStandardScaler(TransformerMixin,BaseEstimator):
    """Weighted centering followed by squared deviations, avoiding negative variance."""
    def fit(self,x,y=None,sample_weight=None):
        x=np.asarray(x,float);self.mean_=np.average(x,axis=0,weights=sample_weight)
        variance=np.average((x-self.mean_)**2,axis=0,weights=sample_weight)
        self.scale_=np.sqrt(np.maximum(variance,0));self.scale_[np.ptp(x,axis=0)==0]=1
        self.scale_[self.scale_==0]=1
        return self
    def transform(self,x):return (np.asarray(x,float)-self.mean_)/self.scale_


def model(name,seed):
    if name=='rf':return RandomForestClassifier(n_estimators=100,max_depth=5,random_state=seed,n_jobs=1)
    return make_pipeline(WeightedStandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=seed))


def fit(m,x,y,w):
    if hasattr(m,'named_steps'):m.fit(x,y,weightedstandardscaler__sample_weight=w,logisticregression__sample_weight=w)
    else:m.fit(x,y,sample_weight=w)


def metrics(y,prob,weights=None):
    return dict(auc=float(roc_auc_score(y,prob,sample_weight=weights)),
                accuracy=float(accuracy_score(y,prob>=.5,sample_weight=weights)))


def grouped_folds(y,groups,seed):
    gs=np.unique(groups);labels={g:np.unique(y[groups==g]) for g in gs}
    if any(len(v)>1 for v in labels.values()):
        # Paired real/perturbed controls: both versions of one origin stay together.
        if len(gs)<2:return []
        return [(np.flatnonzero(np.isin(groups,gs[tr])),np.flatnonzero(np.isin(groups,gs[te]))) for tr,te in KFold(min(3,len(gs)),shuffle=True,random_state=seed).split(gs)]
    by_label=[np.array([g for g in gs if labels[g][0]==label]) for label in (0,1)]
    k=min(3,*map(len,by_label))
    if k<2:return []
    splits=[list(KFold(k,shuffle=True,random_state=seed).split(v)) for v in by_label]
    out=[]
    for i in range(k):
        train=np.concatenate([v[sp[i][0]] for v,sp in zip(by_label,splits)])
        test=np.concatenate([v[sp[i][1]] for v,sp in zip(by_label,splits)])
        out.append((np.flatnonzero(np.isin(groups,train)),np.flatnonzero(np.isin(groups,test))))
    return out


def oof(x,y,groups,name='rf',seed=1128):
    splits=grouped_folds(y,groups,seed)
    if not splits:return None
    probabilities=np.full(len(y),np.nan);folds=[]
    for tr,te in splits:
        assert not set(groups[tr])&set(groups[te])
        m=model(name,seed);fit(m,x[tr],y[tr],group_weights(y[tr],groups[tr]))
        probabilities[te]=m.predict_proba(x[te])[:,1]
        folds.append(dict(train_groups=sorted(set(groups[tr])),test_groups=sorted(set(groups[te])),
                          train_rows=len(tr),test_rows=len(te),**metrics(y[te],probabilities[te],group_weights(y[te],groups[te]))))
    assert np.isfinite(probabilities).all()
    return dict(score=metrics(y,probabilities,group_weights(y,groups)),folds=folds,probabilities=probabilities)


def bootstrap_oof(y,p,groups,repeats=300,seed=20261208):
    rng=np.random.default_rng(seed);results=[]
    for _ in range(repeats):
        w=np.zeros(len(y))
        for label in (0,1):
            gs=np.unique(groups[y==label]);counts=Counter(rng.choice(gs,len(gs),replace=True))
            for g,count in counts.items():
                mask=(groups==g)&(y==label);w[mask]=count/(len(gs)*sum(mask))
        results.append(metrics(y,p,w))
    return {key:np.quantile([r[key] for r in results],[.025,.975]).tolist() for key in ('auc','accuracy')}


def _permuted_stat(x,groups,positive):
    y=np.isin(groups,list(positive)).astype(int)
    return abs(oof(x,y,groups)['score']['auc']-.5)


def group_permutation(x,y,groups,observed,iterations=99,jobs=4):
    from joblib import Parallel,delayed
    gs=np.unique(groups);positive=tuple(g for g in gs if y[np.flatnonzero(groups==g)[0]]==1)
    total=math.comb(len(gs),len(positive));rng=np.random.default_rng(1128)
    if total<=200:
        assignments=list(itertools.combinations(gs,len(positive)));exact=True
    else:
        chosen=set()
        while len(chosen)<min(iterations,total-1):
            pick=tuple(sorted(rng.choice(gs,len(positive),replace=False)))
            if pick!=positive:chosen.add(pick)
        assignments=sorted(chosen);exact=False
    null=Parallel(n_jobs=jobs)(delayed(_permuted_stat)(x,groups,a) for a in assignments)
    statistic=abs(observed-.5);extreme=sum(v>=statistic-1e-12 for v in null)
    p=extreme/len(null) if exact else (extreme+1)/(len(null)+1)
    return dict(p_value=float(p),bonferroni_two_scenes=min(1.,2*p),exact=exact,possible_group_labelings=total,
                evaluated_labelings=len(null),minimum_p_value=1/len(null) if exact else 1/(len(null)+1),
                statistic='absolute deviation of group-weighted OOF AUC from 0.5',null_statistics=null,
                note='whole connection labels are reassigned; within-group permutation would do nothing for homogeneous group labels')


def discriminator(real,synthetic,permutations=99,controls=True):
    rows=real+synthetic
    if not real or not synthetic:return dict(status='no_windows')
    names=sorted(real[0]['features']);x=np.array([[r['features'][k] for k in names] for r in rows])
    y=np.array([1]*len(real)+[0]*len(synthetic));groups=np.array([r['group'] for r in rows])
    counts=[len(set(groups[y==label])) for label in (0,1)]
    if min(counts)<2:return dict(status='insufficient_independent_connections',real_groups=counts[1],synthetic_groups=counts[0])
    output=dict(status='ok',real_groups=counts[1],synthetic_groups=counts[0],real_rows=len(real),synthetic_rows=len(synthetic),feature_names=names,
                evidence_warning='few independent connections; no population-equivalence claim' if min(counts)<10 else 'retrospective benchmark, not a new blind test',models={})
    for name in ('rf','linear'):
        r=oof(x,y,groups,name);repeats=[oof(x,y,groups,name,s)['score'] for s in (1129,1130)]
        output['models'][name]=dict(score=r['score'],folds=r['folds'],bootstrap95=bootstrap_oof(y,r['probabilities'],groups),
                                   alternate_split_scores=repeats,below_chance_fold_count=sum(f['auc']<.5 for f in r['folds']),
                                   uncertainty_scope='whole-connection resampling of fixed OOF predictions; no retraining uncertainty; degenerate intervals do not establish certainty')
        if name=='rf':output['oof_predictions']=[dict(group=str(g),label=int(v),probability=float(p)) for g,v,p in zip(groups,y,r['probabilities'])]
        if name=='rf' and permutations:output['group_label_test']=group_permutation(x,y,groups,r['score']['auc'],permutations)
    if controls:
        rg=np.array(sorted({r['group'] for r in real}));negative=[]
        if len(rg)>=4:
            for seed in (1128,1129,1130):
                shuffled=np.random.default_rng(seed).permutation(rg);positive=set(shuffled[:len(rg)//2])
                rx=x[:len(real)];ry=np.array([r['group'] in positive for r in real],int);gr=groups[:len(real)]
                negative.append(oof(rx,ry,gr,seed=seed)['score'])
        # Obvious positive control, paired by real origin so copies never cross folds.
        rx=x[:len(real)].copy();perturbed=rx.copy()
        for j,n in enumerate(names):
            if n in ('timing_gap_ms_p10','timing_gap_ms_p50','timing_gap_ms_p90'):perturbed[:,j]+=1_000_000
        positive=oof(np.concatenate([rx,perturbed]),np.array([1]*len(real)+[0]*len(real)),np.tile(groups[:len(real)],2))
        output['controls']=dict(real_vs_real=negative or 'not enough real connections for disjoint two-class train/test',
                                obvious_timing_perturbation=positive['score'] if positive else None,
                                paired_origin_isolation=True)
    return output


def flow_summaries(runs):
    out={}
    for group,seq in canonical(runs):
        d=out.setdefault(group,dict(types=Counter(),objects=Counter(),type_cot=Counter(),type_objects=Counter(),transitions=Counter(),gaps=[],gap_lag1=[]))
        labels=[];gaps=[e['gap_us']/1000 for e in seq[1:]];d['gaps'].extend(gaps)
        ac=autocorrelation(gaps)
        if ac is not None:d['gap_lag1'].append(ac)
        for e in seq:
            label='S' if e['kind']=='S' else f"{e['type_id']}:{e['cot']}";labels.append(label)
            if e['kind']!='I':continue
            d['types'][e['type_id']]+=1;d['objects'][e['object_count']]+=1
            d['type_cot'][label]+=1;d['type_objects'][f"{label}:{e['sq']}:{e['object_count']}"]+=1
        d['transitions'].update(zip(labels,labels[1:]))
    return out


def merge_summaries(rows):
    result={k:Counter() for k in ('types','objects','type_cot','type_objects','transitions')};result['gaps']=[]
    for d in rows:
        for k in result:
            if k=='gaps':result[k].extend(d[k])
            else:result[k].update(d[k])
    return result


def summary_distances(a,b):
    result={f'{k}_js':js(a[k],b[k]) for k in ('types','objects','type_cot','type_objects','transitions')}
    result['gap_ks']=float(ks_2samp(a['gaps'],b['gaps']).statistic) if a['gaps'] and b['gaps'] else None
    result['gap_wasserstein_ms']=float(wasserstein_distance(a['gaps'],b['gaps'])) if a['gaps'] and b['gaps'] else None
    return result


def distribution_report(real,syn,repeats=300):
    r=flow_summaries(real);s=flow_summaries(syn)
    if not r or not s:return dict(status='no_evaluable_sequences')
    a=merge_summaries(r.values());b=merge_summaries(s.values())
    point=summary_distances(a,b);rng=np.random.default_rng(1128);boots=[];rg=list(r);sg=list(s)
    for _ in range(repeats):
        aa=merge_summaries(r[g] for g in rng.choice(rg,len(rg),replace=True));bb=merge_summaries(s[g] for g in rng.choice(sg,len(sg),replace=True))
        boots.append(summary_distances(aa,bb))
    intervals={k:np.quantile([z[k] for z in boots if z[k] is not None],[.025,.975]).tolist() if any(z[k] is not None for z in boots) else None for k in point}
    balanced={}
    for key in ('types','objects','type_cot','type_objects','transitions'):
        def average(ds):
            c=Counter()
            for d in ds.values():
                n=sum(d[key].values())
                if n:c.update({k:v/n/len(ds) for k,v in d[key].items()})
            return c
        balanced[key+'_js']=js(average(r),average(s))
    return dict(pooled=point,flow_balanced=balanced,cluster_bootstrap95=intervals,
                real_connections=len(r),synthetic_connections=len(s),
                gap_quantiles_ms=dict(real=np.quantile(a['gaps'],[.1,.5,.9]).tolist() if a['gaps'] else None,synthetic=np.quantile(b['gaps'],[.1,.5,.9]).tolist() if b['gaps'] else None),
                observed_type_recall=len(set(a['types'])&set(b['types']))/len(a['types']) if a['types'] else None,missing_reference_types=sorted(set(a['types'])-set(b['types'])),
                real_type_counts=dict(a['types']),synthetic_type_counts=dict(b['types']),
                gap_autocorrelation=dict(real=[v for d in r.values() for v in d['gap_lag1']],synthetic=[v for d in s.values() for v in d['gap_lag1']]),
                uncertainty_scope='conditional empirical connection bootstrap, not a population guarantee; limited independent flow counts disclosed')


TYPE_FAMILY={1:1,30:1,3:3,31:3,5:5,32:5,9:9,21:9,34:9,11:11,35:11,13:13,36:13}


def point_series(runs):
    values=defaultdict(list);changes=defaultdict(list);revisit=defaultdict(list)
    for _,seq in canonical(runs):
        previous={};elapsed=0
        for e in seq:
            elapsed+=e['gap_us']/1000
            if e['kind']!='I' or e['type_id'] in (100,103):continue
            for o in e['objects']:
                value=o['value']
                if value is None or o['quality'] is not None and o['quality']&128:continue
                key=f"{int(e['server'])}:{e['ca']}:{TYPE_FAMILY.get(e['type_id'],e['type_id'])}:{o['ioa']}"
                values[key].append(value)
                if key in previous:
                    old,when=previous[key];changes[key].append(abs(value-old));revisit[key].append(elapsed-when)
                previous[key]=(value,elapsed)
    return values,changes,revisit


def point_report(train,real,syn):
    tv,_,_=point_series(train);rv,rd,rt=point_series(real);sv,sd,st=point_series(syn);rows=[]
    for key in sorted(set(rv)&set(sv)):
        scale_values=tv.get(key,[])
        if scale_values:
            q=np.quantile(scale_values,[.25,.75]);scale=float(q[1]-q[0]) or float(np.std(scale_values)) or 1.
        else:scale=None
        rows.append(dict(point=key,real_samples=len(rv[key]),synthetic_samples=len(sv[key]),
                         value_ks=float(ks_2samp(rv[key],sv[key]).statistic),
                         standardized_value_wasserstein=float(wasserstein_distance(rv[key],sv[key])/scale) if scale else None,
                         delta_ks=float(ks_2samp(rd[key],sd[key]).statistic) if rd[key] and sd[key] else None,
                         revisit_ks=float(ks_2samp(rt[key],st[key]).statistic) if rt[key] and st[key] else None,
                         real_flat_fraction=float(np.mean(np.array(rd[key])==0)) if rd[key] else None,
                         synthetic_flat_fraction=float(np.mean(np.array(sd[key])==0)) if sd[key] else None))
    observed=lambda runs:{f"{int(e['server'])}:{e['ca']}:{e['type_id']}:{o['ioa']}" for _,seq in canonical(runs) for e in seq if e['kind']=='I' and e['type_id'] not in (100,103) for o in e['objects']}
    rp,sp=observed(real),observed(syn)
    logical=lambda points:{':'.join([p.split(':')[0],p.split(':')[1],p.split(':')[-1]]) for p in points}
    rlogical,slogical=logical(rp),logical(sp)
    return dict(reference_logical_points=len(rlogical),generated_logical_points=len(slogical),logical_point_coverage=len(rlogical&slogical)/len(rlogical) if rlogical else None,
                reference_observed_points=len(rp),generated_observed_points=len(sp),observed_point_coverage=len(rp&sp)/len(rp) if rp else None,
                reference_points=len(rv),generated_points=len(sv),shared_points=len(set(rv)&set(sv)),
                reference_point_coverage=len(set(rv)&set(sv))/len(rv) if rv else None,
                missing_reference_points=sorted(set(rv)-set(sv)),extra_points=sorted(set(sv)-set(rv)),rows=rows,
                note='logical point presence uses direction/CA/IOA; numeric channels merge time-tagged/untagged compatible type families only; reference_point_coverage requires usable values; invalid-quality/nonfinite values excluded from numeric comparisons; extra/missing observed points are not automatic protocol errors; scale fitted on train only')


def content_hashes(runs,width=32,return_skipped=False):
    counts=Counter();skipped=0
    for _,seq in canonical(runs):
        events=[]
        for e in seq:
            objects=[(o['ioa'],o['quality'],None if o['value'] is None else float(o['value']).hex()) for o in e['objects']]
            events.append((e['server'],e['kind'],e['type_id'],e['cot'],e['sq'],e['oa'],e['ca'],e['object_count'],objects))
        for i in range(0,len(events)-width+1,width):
            if not all(e['supported'] for e in seq[i:i+width]):
                skipped+=1;continue
            digest=hashlib.sha256(json.dumps(events[i:i+width],separators=(',',':')).encode()).hexdigest();counts[digest]+=1
    return (counts,skipped) if return_skipped else counts


def copying_report(train,real,syn):
    th,tu=content_hashes(train,return_skipped=True);rh,ru=content_hashes(real,return_skipped=True);sh,su=content_hashes(syn,return_skipped=True)
    def stats(h):
        n=sum(h.values());return dict(windows=n,unique_windows=len(h),duplicate_fraction=(n-len(h))/n if n else None,
                                    matches_train_fraction=sum(v for k,v in h.items() if k in th)/n if n else None)
    return dict(real_holdout=stats(rh),synthetic=stats(sh),train_windows=sum(th.values()),unassessed_unsupported_windows=dict(train=tu,real_holdout=ru,synthetic=su),
                unit='non-overlapping 32-APDU content windows; transport IDs, absolute time, CP56 flags/time and gaps removed',
                note='repetition can be natural, especially flood; neither zero matches nor feature-DCR proves privacy or absence of memorization')


def utility_report(real_normal_train,real_flood_train,real_normal_test,real_flood_test,syn_normal,syn_flood):
    cohorts=[window_rows(x) for x in [real_normal_train,real_flood_train,real_normal_test,real_flood_test,syn_normal,syn_flood]]
    if not all(cohorts):return dict(status='insufficient_windows',row_counts=list(map(len,cohorts)))
    rn,rf,tn,tf,sn,sf=cohorts;names=sorted(rn[0]['features']);arr=lambda rows:np.array([[r['features'][k] for k in names] for r in rows])
    n=min(len(sn),len(sf),len(rn)//2,len(rf)//2)
    if not n:return dict(status='insufficient_matched_training_budget')
    rng=np.random.default_rng(1128)
    def sample(rows):return [rows[i] for i in rng.choice(len(rows),n,replace=False)]
    rn,rf,sn,sf=map(sample,[rn,rf,sn,sf]);test=tn+tf;ytest=np.array([0]*len(tn)+[1]*len(tf));gtest=np.array([r['group'] for r in test]);xtest=arr(test);wtest=group_weights(ytest,gtest)
    output={}
    double_normal=[cohorts[0][i] for i in rng.choice(len(cohorts[0]),2*n,replace=False)]
    double_flood=[cohorts[1][i] for i in rng.choice(len(cohorts[1]),2*n,replace=False)]
    for label,normal,flood in [('TRTR',rn,rf),('TSTR',sn,sf),('TRTR_double_budget',double_normal,double_flood),('real_plus_synthetic',rn+sn,rf+sf)]:
        rows=normal+flood;y=np.array([0]*len(normal)+[1]*len(flood));groups=np.array([r['group'] for r in rows]);m=model('rf',1128)
        fit(m,arr(rows),y,group_weights(y,groups));prob=m.predict_proba(xtest)[:,1]
        output[label]=dict(**metrics(ytest,prob,wtest),macro_f1=float(f1_score(ytest,prob>=.5,average='macro',sample_weight=wtest)),
                           confusion_matrix=confusion_matrix(ytest,prob>=.5).tolist(),training_rows_per_class=len(normal))
    shortcut=np.array([r['features']['cot_1_fraction']>.5 for r in test],float)
    output['cot1_only_baseline']=dict(**metrics(ytest,shortcut,wtest),macro_f1=float(f1_score(ytest,shortcut,average='macro',sample_weight=wtest)))
    return dict(results=output,matched_budget_per_class=n,test_normal_connections=len(set(r['group'] for r in tn)),test_flood_connections=len(set(r['group'] for r in tf)),
                label_scope='normal/flood capture labels, not independent per-packet attack-effect truth',
                warning='high performance may identify dataset/COT shortcuts; does not establish real attack detection utility')


def distance_to_training(train_rows,real_rows,synthetic_rows):
    from sklearn.neighbors import NearestNeighbors
    if not train_rows or not real_rows or not synthetic_rows:return dict(status='insufficient_windows')
    names=sorted(train_rows[0]['features'])
    array=lambda rows:np.array([[r['features'][n] for n in names] for r in rows])
    ref=array(train_rows);rng=np.random.default_rng(1128)
    if len(ref)>512:ref=ref[rng.choice(len(ref),512,replace=False)]
    scaler=WeightedStandardScaler().fit(ref);search=NearestNeighbors(n_neighbors=1,metric='manhattan').fit(scaler.transform(ref))
    result={}
    for name,rows in [('real_holdout',real_rows),('synthetic',synthetic_rows)]:
        distance=search.kneighbors(scaler.transform(array(rows)))[0].ravel()/len(names)
        result[name]=dict(windows=len(rows),p10_p50_p90=np.quantile(distance,[.1,.5,.9]).tolist(),zero_feature_distances=int(sum(distance<1e-12)))
    result['reference_windows']=len(ref);result['scope']='feature distances to capped training-source windows; not byte-copy or privacy proof'
    return result


def matched_point_coverage(real,syn,repeats=300):
    """Compare equal-length observed-APDU snippets, not all-real vs few-synthetic."""
    # Repeated group names denote separate contiguous runs of the same flow.
    # A sample cannot bridge a capture gap or a reassembly conflict.
    def contiguous(runs):
        return [seq for _,seq in canonical(runs) if seq]
    def points(seq):return {(e['server'],e['ca'],o['ioa']) for e in seq if e['kind']=='I' and e['type_id'] not in (100,103) for o in e['objects']}
    r=contiguous(real);s=contiguous(syn);inventory=set().union(*(points(seq) for seq in r)) if r else set()
    if not inventory or not s:return dict(status='insufficient_data')
    rng=np.random.default_rng(1128);real_rates=[];synthetic_rates=[];budgets=[]
    for _ in range(repeats):
        rp=set();sp=set();n_total=0
        for seq in s:
            eligible=[g for g,v in enumerate(r) if len(v)>=len(seq)]
            if not eligible:eligible=list(range(len(r)))
            rg=rng.choice(eligible);n=min(len(seq),len(r[rg]));ri=int(rng.integers(0,len(r[rg])-n+1));si=int(rng.integers(0,len(seq)-n+1))
            rp.update(points(r[rg][ri:ri+n]));sp.update(points(seq[si:si+n]));n_total+=n
        real_rates.append(len(rp&inventory)/len(inventory));synthetic_rates.append(len(sp&inventory)/len(inventory));budgets.append(n_total)
    return dict(real_snippet_coverage_p025_p50_p975=np.quantile(real_rates,[.025,.5,.975]).tolist(),
                synthetic_snippet_coverage_p025_p50_p975=np.quantile(synthetic_rates,[.025,.5,.975]).tolist(),
                matched_apdu_budget_p10_p50_p90=np.quantile(budgets,[.1,.5,.9]).tolist(),reference_logical_inventory=len(inventory),
                scope='descriptive paired sampling with replacement across contiguous runs, never across gaps; exact address mapping assumed; not population CI')
