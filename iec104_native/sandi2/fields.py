"""Learn training-only conditional field distributions and per-point autoregression."""
from collections import defaultdict
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
from .codec import FORM,points

OUT=Path(__file__).resolve().parents[2]/'iec104_native/output/sandi2'
def table(xs):
    return np.quantile(xs,np.linspace(0,1,65),method="nearest").tolist()

def entries(layout,vals,clocks):
    vi=iter(vals);ci=iter(clocks)
    for key in points(layout):
        fmt,_,timed=FORM[key[2]]
        yield key,next(vi) if fmt else None,next(ci) if timed else None

def train():
    layouts,groups,_=pickle.load(gzip.open(OUT/'sandi2.data.gz','rb'))
    with gzip.open(OUT/"layouts.gz","wb") as f:pickle.dump(layouts,f)
    gaps=defaultdict(list);lags=defaultdict(list);values=defaultdict(list)
    pairs=defaultdict(list);intervals=defaultdict(list)
    seen_layouts=defaultdict(set)
    for _,endpoint,rows in groups[0]:
        memory={};t=0
        for idx,r in enumerate(rows):
            if r is None:
                memory.clear()
                continue
            code,gap,vs,cs=r;t+=gap
            seen_layouts[endpoint[-1]].add(code)
            gaps[code].append(gap)
            for key,v,lag in entries(layouts[code],vs,cs):
                if lag is not None:lags[key].append(lag)
                if v is None:continue
                values[key].append(v)
                if key in memory:
                    old,then=memory[key]
                    pairs[key].append((old,v))
                    intervals[key].append(t-then)
                memory[key]=(v,t)
    fit={}
    for key,x in values.items():
        q=table(x);m=float(np.mean(x));p=np.array(pairs[key])
        if len(p)>3:
            u=p[:,0]-m; y=p[:,1]-m
            slope=float(np.clip(np.dot(u,y)/(np.dot(u,u)+1e-8),0,1))
            noise=table(y-slope*u)
        else:slope=0.;noise=[z-m for z in q]
        fit[key]=(q,m,slope,noise,max(1e-6,float(np.std(x))))
    model=dict(seen_layouts=dict(seen_layouts),gaps={k:table(v) for k,v in gaps.items()},values=fit,
               lags={k:table(v) for k,v in lags.items()},
               revisit={k:float(np.median(v)) for k,v in intervals.items()},
               # Endpoint identities are anonymized prior to capture encoding.
               endpoints=[ep for _,ep,_ in groups[0]])
    with gzip.open(OUT/'fields.gz','wb') as f:pickle.dump(model,f)
    test=defaultdict(list); revisit=defaultdict(list)
    for _,_,rows in groups[2]:
        memory={};t=0
        for i,r in enumerate(rows):
            if r is None:
                memory.clear()
                continue
            code,gap,vs,cs=r;t+=gap
            for key,v,_ in entries(layouts[code],vs,cs):
                if key not in fit or v is None:continue
                q,m,slope,noise,scale=fit[key]
                prev=memory.get(key)
                if prev and 4<i-prev[0]<=64 and key[2] in (34,36):
                    test['short'].append(abs(m-v)/scale)
                    test['long'].append(abs(m+slope*(prev[1]-m)-v)/scale)
                    if key in model["revisit"] and prev[3] is not None:
                        target=t-prev[2];prior=model["revisit"][key]
                        revisit["train_median_ms"].append(abs(prior-target)/1000)
                        revisit["last_interval_ms"].append(abs(prev[3]-target)/1000)
                memory[key]=i,v,t,(t-prev[2] if prev else None)
    report={k:float(np.mean(v)) for k,v in {**test,**revisit}.items()}
    report.update(value_observations=len(test['long']),revisit_observations=len(revisit['last_interval_ms']))
    (OUT/'point_memory.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':train()
