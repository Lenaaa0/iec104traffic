from collections import Counter, defaultdict
import numpy as np
from scipy.stats import wasserstein_distance

def population(rows, weights=None):
    weights=np.ones(len(rows)) if weights is None else np.asarray(weights)
    dist={k:Counter() for k in ('n','windows','delta')}
    for r,p in zip(rows,weights,strict=True):
        dist['n'][r['n']]+=p
        if r['delta'] is not None: dist['delta'][r['delta']]+=p
        if r['w']:
            for value,count in r['hist']:
                dist['windows'][value]+=p*count/r['w']
    return dist

def distances(a,b):
    result={}
    for k,x in a.items():
        y=b[k]
        result[k]=float(wasserstein_distance(list(x),list(y),list(x.values()),list(y.values()))) if x and y else None
    return result

def scene_rows(rows,s):
    return [r for r in rows if r['scene']==s]

def prototype_bank(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['scene'],min(r['w'],2),r['n']>0].append(r)
    bank=[]; counts=[]
    for key,g in sorted(groups.items()):
        g.sort(key=lambda r:(r['n'],r['duration']))
        # Use finer groups where the training set is small.
        blocks=np.array_split(np.arange(len(g)),max(1,int(np.ceil(len(g)/(8 if len(g)>48 else 3)))))
        for ix in blocks:
            batch=[g[i] for i in ix]
            features=np.array([[np.log1p(r[f] or 0) for f in ('n','duration','mean','p90','delta','empty')] for r in batch])
            center=np.median(features,axis=0)
            scaled=(features-center)/(1+np.median(np.abs(features-center),axis=0))
            r=batch[np.argmin(np.abs(scaled).sum(axis=1))]
            bank.append({k:v for k,v in r.items() if k!='stream'})
            counts.append(len(batch))
    return bank,counts
