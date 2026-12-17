"""REaLTabFormer-inspired grouped real/synthetic discrimination. No generator fitting.

Reference is the existing captured-data cache, not a newly generated baseline.
Use non-overlapping 32-record windows, hold out entire connections/seed captures.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from iec104_native.evaluation.semantic import read_flows, reassemble
from iec104_native.sandi2.codec import parse_segment, FORM

WIDTH=32
TYPES=(1,9,13,30,34,36,100,103)
COTS=(1,3,6,7,10,20)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def qs(x):return np.quantile(x,[.1,.5,.9]).tolist() if len(x) else [0.,0.,0.]


def cache_runs(path, split, flood=False, training_only=False):
    with gzip.open(path,'rb') as f:layouts,groups,stats=pickle.load(f)
    selected=groups[split]
    if flood and training_only:selected=selected[:-2]
    runs=[];counts=Counter();ids=[]
    for ident,endpoint,rows in selected:
        ids.append(ident);seq=[];elapsed=0;last=None
        def finish():
            if seq:runs.append((f'real:{ident}',list(seq)))
        for row in rows:
            counts['input_records']+=1
            if row is None:
                counts['unusable_records']+=1;finish();seq=[];last=None;continue
            code,gap,values,clocks=row;layout=layouts[code];elapsed+=gap
            if not layout[1] or any(f[0]=='U' for f in layout[1]):continue
            if flood and (not layout[0] or not any(f[0]=='I' for f in layout[1])):continue
            seq.append((layout,0 if last is None else elapsed-last,values));last=elapsed;counts['selected_records']+=1
        finish()
    return runs,dict(source=str(path),sha256=sha(path),split=split,training_only=training_only,
                     connection_ids=ids,counts=dict(counts),cache_preparation_stats=stats)


def generated_runs(paths, flood=False):
    runs=[];sources=[]
    for path in paths:
        flows,_,_=read_flows(path,{2404});sources.append(dict(file=str(path),sha256=sha(path)))
        report_path=Path(path).with_suffix('.report.json')
        if report_path.exists():
            report=json.loads(report_path.read_text());sources[-1]['generation_report_sha256']=sha(report_path)
            sources[-1]['checkpoint']=report.get('checkpoint')
        for f in flows:
            messages=[]
            for d in (0,1):
                ms,diags,_=reassemble(f,d)
                if diags:raise ValueError((path,diags))
                messages+=ms
            messages.sort(key=lambda x:(x['ready'],x['direction'],x['offset']))
            # Reconstitute completed TCP payload records; do not split coalesced ASDUs
            # into artificial zero-gap samples when reference kept them together.
            grouped=[]
            for m in messages:
                key=(m['ready'],m['direction'])
                if grouped and grouped[-1][0]==key:grouped[-1][1].extend(m['raw'])
                else:grouped.append([key,bytearray(m['raw'])])
            times={num:ts for segs in f['segments'] for _,_,num,ts in segs}
            seq=[];last=None
            for (ready,d),raw in grouped:
                server=f['endpoints'][d][1]==2404
                ts=round(times[ready]*1e6)
                layout,values,_,_=parse_segment(bytes(raw),server,ts//1000)
                if not layout[1] or any(x[0]=='U' for x in layout[1]):continue
                if flood and (not server or not any(x[0]=='I' for x in layout[1])):continue
                seq.append((layout,0 if last is None else ts-last,values));last=ts
            if seq:runs.append((f'synthetic:{Path(path).stem}:flow{f["id"]}',seq))
    return runs,sources


def features(seq):
    out={};types=Counter();cots=Counter();objects=[];sizes=[];values=defaultdict(list);changes=defaultdict(list)
    previous={};keys=set();transitions=[];iframes=sframes=multi=0
    for layout,gap,vals in seq:
        it=iter(vals);record_types=[];size=0
        multi+=len(layout[1])>1
        for f in layout[1]:
            if f[0]=='S':sframes+=1;size+=6;continue
            if f[0]!='I':continue
            iframes+=1;_,tid,sq,cot,oa,ca,objs=f;cot&=63
            types[tid]+=1;cots[cot]+=1;objects.append(len(objs));record_types.append(tid)
            fmt,quality,timed=FORM[tid]
            import struct
            width=(struct.calcsize('<'+fmt) if fmt else 0)+int(quality)+7*timed
            size+=12+(3 if sq else 3*len(objs))+width*len(objs)
            for addr,_,_ in objs:
                key=(layout[0],ca,tid,addr);keys.add(key)
                if fmt:
                    value=float(next(it));values[tid].append(value)
                    if key in previous:changes[tid].append(abs(value-previous[key]))
                    previous[key]=value
        sizes.append(size);transitions.append(tuple(record_types))
    total=max(1,iframes)
    for t in TYPES:out[f'type_{t}_fraction']=types[t]/total
    out['type_other_fraction']=sum(v for t,v in types.items() if t not in TYPES)/total
    for c in COTS:out[f'cot_{c}_fraction']=cots[c]/total
    out['cot_other_fraction']=sum(v for c,v in cots.items() if c not in COTS)/total
    out['server_fraction']=sum(bool(x[0][0]) for x in seq)/len(seq)
    out['s_frame_fraction']=sframes/max(1,iframes+sframes)
    out['multi_apdu_fraction']=multi/len(seq)
    out['unique_points_per_record']=len(keys)/len(seq)
    out['type_transition_fraction']=sum(a!=b for a,b in zip(transitions,transitions[1:]))/max(1,len(seq)-1)
    for label,x in [('object_count',objects),('payload_bytes',sizes)]:
        for q,v in zip((10,50,90),qs(x)):out[f'{label}_p{q}']=v
    for tid in (1,9,13,30,34,36):
        for label,x in [('value',values[tid]),('delta',changes[tid])]:
            out[f'{label}_{tid}_present']=float(bool(x))
            for q,v in zip((10,50,90),qs(x)):out[f'{label}_{tid}_p{q}']=float(np.sign(v)*np.log1p(abs(v)))
    gaps=np.array([r[1]/1000 for r in seq[1:]])
    for q,v in zip((10,50,90),qs(gaps)):out[f'timing_gap_ms_p{q}']=v
    out['timing_gap_cv']=float(gaps.std()/gaps.mean()) if len(gaps) and gaps.mean() else 0
    out['timing_zero_fraction']=float(np.mean(gaps==0)) if len(gaps) else 0
    return out


def windows(runs, max_per_flow=64):
    candidates=defaultdict(list)
    for group,seq in runs:
        for start in range(0,len(seq)-WIDTH+1,WIDTH):candidates[group].append(features(seq[start:start+WIDTH]))
    result=[]
    for group,rows in candidates.items():
        # Evenly spaced deterministic cap, independent of measured scores.
        take=np.linspace(0,len(rows)-1,min(len(rows),max_per_flow),dtype=int)
        result.extend(dict(group=group,features=rows[i]) for i in take)
    return result


def discriminate(real,synthetic):
    rg=sorted({x['group'] for x in real});sg=sorted({x['group'] for x in synthetic});k=min(3,len(rg),len(sg))
    if k<2:return dict(status='insufficient_independent_connections',real_groups=len(rg),synthetic_groups=len(sg))
    names=sorted(real[0]['features']);rows=real+synthetic
    x=np.array([[r['features'][n] for n in names] for r in rows]);y=np.array([1]*len(real)+[0]*len(synthetic))
    groups=np.array([r['group'] for r in rows]);folds=[];importance=Counter()
    for seed in (1128,1129,1130):
        realfold=KFold(k,shuffle=True,random_state=seed).split(rg)
        synthfold=KFold(k,shuffle=True,random_state=seed).split(sg)
        for fold,((ri,rt),(si,st)) in enumerate(zip(realfold,synthfold)):
            train_groups=[rg[i] for i in ri]+[sg[i] for i in si];test_groups=[rg[i] for i in rt]+[sg[i] for i in st]
            assert not set(train_groups)&set(test_groups)
            rng=np.random.default_rng(seed+fold)
            def balanced(gs):
                indices=[np.flatnonzero(np.isin(groups,gs)&(y==label)) for label in (0,1)]
                n=min(map(len,indices));return np.concatenate([rng.choice(ix,n,replace=False) for ix in indices])
            train=balanced(train_groups);test=balanced(test_groups)
            result=dict(seed=seed,fold=fold,train_groups=train_groups,test_groups=test_groups,
                        train_per_class=len(train)//2,test_per_class=len(test)//2,models={})
            for mode in ('all','content_only','timing_only'):
                chosen=[i for i,n in enumerate(names) if mode=='all' or (n.startswith('timing_')==(mode=='timing_only'))]
                model=RandomForestClassifier(n_estimators=100,max_depth=5,random_state=seed,n_jobs=2)
                model.fit(x[train][:,chosen],y[train]);prob=model.predict_proba(x[test][:,chosen])[:,1]
                auc=float(roc_auc_score(y[test],prob));acc=float(accuracy_score(y[test],prob>=.5))
                result['models'][mode]=dict(accuracy=acc,roc_auc=auc,ld_score=100*(1-(max(.5,auc)*2-1)))
                if mode=='all':importance.update(dict(zip(names,map(float,model.feature_importances_))))
            folds.append(result)
    summary={}
    for mode in ('all','content_only','timing_only'):
        summary[mode]={}
        for m in ('accuracy','roc_auc','ld_score'):
            a=[f['models'][mode][m] for f in folds]
            summary[mode][m]=dict(mean=float(np.mean(a)),std=float(np.std(a)),min=min(a),max=max(a))
    return dict(status='ok',real_groups=len(rg),synthetic_groups=len(sg),real_windows=len(real),synthetic_windows=len(synthetic),
                folds=folds,summary=summary,top_training_importances=[(n,v/len(folds)) for n,v in importance.most_common(10)],
                feature_names=names,notes='fold/seed spread is not an independent confidence interval; LD is not percent-real')


def distribution(runs):
    types=Counter();gaps=[];objs=[];values=defaultdict(list)
    for _,seq in runs:
        gaps.extend(r[1]/1000 for r in seq[1:])
        for layout,_,vals in seq:
            it=iter(vals)
            for f in layout[1]:
                if f[0]!='I':continue
                tid=f[1];types[tid]+=1;objs.append(len(f[-1]))
                if FORM[tid][0]:values[str(tid)].extend(float(next(it)) for _ in f[-1])
    return dict(types=types,gaps=gaps,objects=objs,values=values)


def compare_marginals(real,syn):
    a,b=distribution(real),distribution(syn);universe=sorted(set(a['types'])|set(b['types']))
    p=np.array([a['types'][t] for t in universe],float);q=np.array([b['types'][t] for t in universe],float)
    def summary(d):return dict(type_counts=dict(d['types']),type_fractions={t:n/sum(d['types'].values()) for t,n in d['types'].items()},
                              gap_ms_p10_p50_p90=qs(d['gaps']),objects_p10_p50_p90=qs(d['objects']),
                              value_quantiles={t:qs(v) for t,v in d['values'].items()})
    return dict(real=summary(a),synthetic=summary(b),type_js_distance=float(jensenshannon(p,q,base=2)),
                gap_ks_statistic=float(ks_2samp(a['gaps'],b['gaps']).statistic),
                gap_wasserstein_ms=float(wasserstein_distance(a['gaps'],b['gaps'])))


def dcr(train,real,syn):
    # Fixed reference cap: no quadratic dependence on entire training corpus.
    if not train or not real or not syn:return dict(status='insufficient_windows')
    names=sorted(train[0]['features']);arr=lambda rows:np.array([[r['features'][n] for n in names] for r in rows])
    rng=np.random.default_rng(1128);reference=arr(train)
    if len(reference)>512:reference=reference[rng.choice(len(reference),512,replace=False)]
    scaler=StandardScaler().fit(reference);reference=scaler.transform(reference)
    nearest=NearestNeighbors(n_neighbors=1,metric='manhattan',n_jobs=2).fit(reference)
    result={}
    for name,rows in [('real_holdout',real),('synthetic',syn)]:
        dist=nearest.kneighbors(scaler.transform(arr(rows)))[0].ravel()/len(names)
        result[name]=dict(p10_p50_p90=qs(dist),zero_feature_distance_count=int(np.sum(dist<1e-12)),windows=len(rows))
    result['reference_windows']=len(reference)
    result['scope']='standardized window-feature L1 nearest distance; not byte-copy/privacy proof; not smaller-is-always-better'
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--generated-directory',type=Path,default=Path('reports/shared_scene_integration_2026-12-08'));ap.add_argument('--rate-pcap',type=Path,default=Path('output/e2e_shared_demo_20261208_sEKyL6/flood_1s_3000.pcap'));args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    normal='iec104_native/output/sandi2/sandi2.data.gz';flood='iec104_native/output/sandi_flood/flood.data.gz'
    ref_n,nmeta=cache_runs(normal,2);train_n,ntmeta=cache_runs(normal,0)
    ref_f,fmeta=cache_runs(flood,2,True);train_f,ftmeta=cache_runs(flood,0,True,True)
    folder=args.generated_directory
    syn_n,nsources=generated_runs([folder/f'normal-{s}.pcap' for s in (927,928,929)])
    syn_f,fsources=generated_runs([folder/f'flood-{s}.pcap' for s in (927,928,929)],True)
    rate,rsources=generated_runs([args.rate_pcap],True)
    report=dict(method=dict(window_records=WIDTH,max_windows_per_connection=64,rf_trees=100,rf_max_depth=5,
                            seeds=[1128,1129,1130],group_disjoint=True,balanced_train_test_classes=True,
                            excluded_features=['IP','port','CA/IOA identity','absolute capture/device time','filename'],
                            record_scope='supported decoded payload records; normal I/S, flood server I; no handshake',
                            no_generator_retraining=True),sources=dict(normal_real=nmeta,normal_train=ntmeta,flood_real=fmeta,flood_train=ftmeta,
                                                                      normal_generated=nsources,flood_generated=fsources,rate_generated=rsources),experiments={})
    for name,real,syn,train in [('normal_holdout',ref_n,syn_n,train_n),('flood_temporal_holdout',ref_f,syn_f,train_f),
                                ('flood_training_reference_diagnostic',train_f,syn_f,train_f)]:
        rw,sw=windows(real),windows(syn)
        report['experiments'][name]=dict(discriminator=discriminate(rw,sw),marginals=compare_marginals(real,syn))
        if name!='flood_training_reference_diagnostic':report['experiments'][name]['dcr']=dcr(windows(train),rw,sw)
        (args.out/(name+'_windows.json')).write_text(json.dumps(dict(real=rw,synthetic=sw),ensure_ascii=False)+'\n')
    report['experiments']['flood_3000pps_single_capture']=dict(marginals_vs_holdout=compare_marginals(ref_f,rate),
        marginals_vs_training=compare_marginals(train_f,rate),discriminator='not run: only one independent generated connection; no row-split substitute')
    report['script_sha256']=sha(__file__)
    (args.out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for name,e in report['experiments'].items():
        d=e.get('discriminator',{});print(name,d.get('summary') if isinstance(d,dict) else d,flush=True)

if __name__=='__main__':main()
