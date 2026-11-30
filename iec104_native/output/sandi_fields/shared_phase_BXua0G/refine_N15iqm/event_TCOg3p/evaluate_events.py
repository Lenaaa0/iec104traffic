import bisect,csv,json,math,pickle,random,sys
from collections import Counter
from pathlib import Path
import numpy as np
from reference import FIELDS
from acceptance import norm,mix,tv,metrics,grade,denominators,make_thresholds,compare
from normal_joint import NormalJoint
from flow_model import CountModel

old,phase,base,dest=map(Path,sys.argv[1:])
ref=pickle.loads((dest/'reference.pkl').read_bytes())
orig=pickle.loads((old/'counts.pkl').read_bytes())
spec=pickle.loads((dest/'normal_header.pkl').read_bytes())
selection=json.loads((dest/'flow_selected.json').read_text())
cuts=np.array(spec['cuts'])
limits=make_thresholds(ref)
def save(name,data):(dest/name).write_text(json.dumps(data,indent=2,allow_nan=False))
save('event_protocol.json',dict(fields=FIELDS,event='one ASDU header: preserve all occurrences per frame; decoder field counts agree and nested PDML cross-check',
    full_capture='Equal-flow header distribution TV on ASDU-positive flows, W1 ASDU count over all TCP flows, and equal-flow W1 on integer ASDU counts in full relative one-second windows (zeros included, final partial window excluded).',
    limits=limits,threshold='Native-capture distance limit = same-scene train-versus-validation distance; a descriptive tolerance chosen without test. All three required for full pass. Unavailable candidate output remains unmeasurable.',
    projected='Independent fields are aligned by mandatory ASDU header ordinal for diagnostics only; give the true event count to both arms. No generated timestamps or arrival intensity inferred.',
    conditional_gate='Per-flow joint TV must be no worse on average than the training-only equal-flow joint histogram scored on the same flows. Statistical header comparisons only.',
    normal_joint_selection='Among pooled and strata normal event models choose smallest mean validation joint TV. For adoption as numix improvement also require flow-protocol gates versus parent on same validation streams. Quality intervals derived only from training. Test results are previously exposed flows.',
    candidate_scope='No active transmission, no TypeID, endpoints, payload, quality/status transfer changes or test-derived clock.'))
with np.load(phase/'candidate_probs.npz') as bank:
    tables={}
    for s in ref:
        for f in FIELDS:
            if f=='numix':continue
            arr=bank[s+'_'+f]; c=arr.cumsum(1);c[:,-1]=1;tables[s,f]=(c.tolist(),arr.shape[1])
normal_count=CountModel(base/'selected_fields.npz',selection['offsets'])
with np.load(base/'selected_fields.npz') as bank:
    flood=bank['lab_flood_numix_base']; c=flood.cumsum(1);c[:,-1]=1;tables['lab_flood','numix']=(c.tolist(),flood.shape[1])
    assert len(bank['lab_flood_numix_contexts'])==0 and float(bank['lab_flood_numix_gate'])==0
models={a:NormalJoint(spec,base/'selected_fields.npz',a) for a in ('pooled','strata')}
def field(s,f,n,seed):
    if s=='site_normal' and f=='numix':return normal_count.draw(n,seed)
    rows,w=tables[s,f];rng=random.Random(seed).random;x=256;age=0;vals=[]
    for j in range(n):
        y=bisect.bisect_right(rows[-1 if not age else min(5,age.bit_length()-1)*w+x],rng());vals.append(y)
        age=age+1 if x==y else 1;x=y
    return vals
def independent_oracle(gold):
    marg=[Counter() for _ in FIELDS]
    for t,v in gold.items():
        for j,x in enumerate(t):marg[j][x]+=v
    return max(0.,1-sum(min(p,math.prod(marg[j][x] for j,x in enumerate(t))) for t,p in gold.items()))
train_hist={s:mix(r['header'] for r in splits['train'].values()) for s,splits in ref.items()}
thresholds={}; output=[]
def avg(rows,k):return float(np.mean([r[k] for r in rows]))
def evaluate(s,split,arm):
    parts=ref[s][split]; rows=[]
    for i,real in parts.items():
        n=real['n']
        if not n:continue
        gold=norm(real['header']); count_gold=Counter()
        for t,p in gold.items():count_gold[t[1]]+=p
        trans=orig[s][i,'numix']; rate=sum(m for (x,y),m in trans.items() if x!=256 and x!=y)/(n-1)
        band=('low','middle','high')[sum(rate>cuts)]
        ntv=[];jtv=[];rates=[];novel=[]
        for rep in range(64 if split=='validation' else 32):
            seed=f'event-2026/{split}/{s}/{i}/{rep}'
            if arm=='independent':
                cols=[field(s,f,n,seed+'/'+f) for f in FIELDS]
                h=Counter(zip(*cols)); nums=np.asarray(cols[1])
            else:
                tuples=models[arm].draw(n,seed+'/joint');h=Counter(tuples);nums=np.fromiter((t[1] for t in tuples),int)
            pred=norm(h); nc=Counter()
            for t,p in pred.items():nc[t[1]]+=p
            jtv.append(tv(gold,pred));ntv.append(tv(count_gold,nc))
            rates.append(np.mean(nums[1:]!=nums[:-1]))
            novel.append(sum(p for t,p in pred.items() if t not in train_hist[s]))
        rates=np.array(rates); repeats=len(rates)
        mae=float(np.abs(rates-rate).mean());crps=mae-np.abs(rates[:,None]-rates[None,:]).sum()/(2*repeats*(repeats-1))
        rows.append(dict(scene=s,split=split,arm=arm,stream=i,n=n,band=band,real_switch_rate=rate,sim_switch_rate=float(rates.mean()),
                         switch_mae=mae,crps=float(crps),numix_tv=float(np.mean(ntv)),joint_tv=float(np.mean(jtv)),
                         oracle_independent_tv=independent_oracle(gold),train_reference_tv=tv(train_hist[s],gold),
                         generated_train_unseen=float(np.mean(novel)),real_train_unseen=sum(p for k,p in gold.items() if k not in train_hist[s])))
    return rows
def overview(rows):
    return {k:avg(rows,k) for k in ('joint_tv','train_reference_tv','oracle_independent_tv','generated_train_unseen','real_train_unseen',
            'numix_tv','switch_mae','crps','real_switch_rate','sim_switch_rate')}
settings={}
for s in ref:
    arms=['independent','pooled','strata'] if s=='site_normal' else ['independent']
    vs={a:evaluate(s,'validation',a) for a in arms}
    for r in vs.values():output+=r
    settings[s]={'validation':{a:overview(rows) for a,rows in vs.items()}}
    if s=='site_normal':
        first=vs['independent'];ok=[]
        for a in arms[1:]:
            r=vs[a]; grouped=lambda rows,k:[x for x in rows if x['band']==k]
            if (avg(r,'joint_tv')<avg(first,'joint_tv') and avg(r,'crps')<avg(first,'crps') and
                avg(r,'numix_tv')<=avg(first,'numix_tv')+.01 and
                grouped(r,'high') and avg(grouped(r,'high'),'switch_mae')<avg(grouped(first,'high'),'switch_mae') and
                all(not grouped(r,k) or avg(grouped(r,k),'switch_mae')<=avg(grouped(first,k),'switch_mae')+.02 for k in ('low','middle'))):ok.append(a)
        settings[s]['best_header_candidate']=min(arms[1:],key=lambda a:avg(vs[a],'joint_tv'))
        settings[s]['eligible']=ok
        settings[s]['selected']=min(ok,key=lambda a:avg(vs[a],'joint_tv')) if ok else 'independent'
    else:settings[s]['selected']='independent'
save('event_selection.json',settings)
result={}
for s in ref:
    result[s]={}
    arms=['independent',settings[s]['selected']]
    if s=='site_normal':arms.append(settings[s]['best_header_candidate'])
    for a in dict.fromkeys(arms):
        r=evaluate(s,'test',a);output+=r
        summary=overview(r);summary['active_flows']=len(r)
        summary['conditional_header_gate_met']=summary['joint_tv']<=summary['train_reference_tv']+1e-10
        summary['by_switch_band']={b:{'n':len(v),'mae':avg(v,'switch_mae'),'rate':avg(v,'sim_switch_rate')} if v else {'n':0}
            for b in ('low','middle','high') for v in [[x for x in r if x['band']==b]]}
        result[s][a]=summary
with (dest/'event_by_stream.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
save('event_test.json',result)
coverage={s:{p:denominators(group.values()) for p,group in sp.items()} for s,sp in ref.items()}
save('event_coverage.json',coverage)
# Exercise the scorer with one positive and three controlled negative inputs.
checks={}
for s in ref:
    real=list(ref[s]['test'].values())
    same=grade(ref,limits,s,real)
    assert all(v['status']=='pass' and v['distance']<1e-8 for v in same.values())
    fake=[dict(header=Counter({(-1,-1,-1,-1,-1):1}),n=1000000,windows=Counter({1000000:1}),partial=0)]
    bad=grade(ref,limits,s,fake)
    assert all(v['status']=='fail' for v in bad.values())
    checks[s]={'self':same,'out_of_distribution':bad}
save('scorer_checks.json',checks)
