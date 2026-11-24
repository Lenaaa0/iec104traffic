"""Interpolate ChatGLM2 with training continuation counts; learn weight on validation."""
from collections import Counter,defaultdict
import gzip
import json
import pickle
import random
import numpy as np
import torch
from .learn import OUT, Backbone, head, tensor, runs
DEPTHS=(2,4,8,16,32)

def distribution(history,table):
    for d in reversed(DEPTHS):
        if len(history)>=d:
            row=table.get(tuple(history[-d:]))
            if row is not None:return row
    return None

def fit():
    layouts,groups,_=pickle.load(gzip.open(OUT/'sandi2.data.gz','rb'))
    ck=torch.load(OUT/'expanded.pt',weights_only=False);codes=ck['codes']
    ranks={n:i for i,n in enumerate(codes) if i}
    rs=[runs(g,ranks,layouts,True) for g in groups]
    table={}
    for depth in DEPTHS:
        counts=defaultdict(Counter)
        for run in rs[0]:
            for i in range(depth,len(run)):
                counts[tuple(run[i-depth:i])][run[i]]+=1
        for k,v in counts.items():
            n=sum(v.values())
            if n>=4:table[k]=(dict(v),n)
    bb=Backbone();net=head(len(codes));net.load_state_dict(ck['weights']);net.eval()
    scores={};weights=[0,.25,.5,.75,.9]
    for split,group in zip(('validation','test'),rs[1:]):
        pool=[(r[i-64:i],r[i]) for r in group for i in range(64,len(r)) if r[i]]
        random.Random(819).shuffle(pool);pool=pool[:4096]
        results=Counter()
        for i in range(0,len(pool),32):
            batch=pool[i:i+32];xx,yy=zip(*batch)
            with torch.no_grad():
                probs=net(bb.features(tensor(xx))[:,-1]).softmax(-1)
                base=probs[torch.arange(len(batch)),tensor(yy)].tolist()
            for x,y,p in zip(xx,yy,base):
                v=distribution(x,table)
                for w in weights:
                    prob=p if v is None else p*(1-w)+w*v[0].get(y,0)/v[1]
                    results[w]-=np.log(max(prob,1e-30))
        scores[split]={w:v/len(pool) for w,v in results.items()}
    weight=min(scores['validation'],key=scores['validation'].get)
    with gzip.open(OUT/'continuation.gz','wb') as f:pickle.dump((table,weight),f,protocol=4)
    (OUT/'continuation.json').write_text(json.dumps(dict(weight=weight,nll=scores),indent=2))
    print(weight,scores)
if __name__=='__main__':fit()
