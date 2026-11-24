"""Calibrate one scalar on validation windows to predict returns to recently seen points."""
import gzip
import json
import pickle
import random
from collections import Counter,defaultdict
import numpy as np
import torch
from .codec import points
from .learn import OUT,Backbone,head,tensor

def index_points(codes,layouts):
    keys=[frozenset(k for k in points(layouts[c]) if k[2] in (34,36)) if i else frozenset()
          for i,c in enumerate(codes)]
    reverse=defaultdict(list)
    for i,ks in enumerate(keys):
        for k in ks:reverse[k].append(i)
    return keys,{k:np.array(v) for k,v in reverse.items()}

def recency_bonus(history,keys,reverse):
    bonus=np.zeros(len(keys),dtype=np.float32)
    seen=set()
    for age,idx in enumerate(reversed(history[-64:]),1):
        for k in keys[idx]-seen:
            ci=reverse[k]
            bonus[ci]=np.maximum(bonus[ci],1/(1+age/16))
            seen.add(k)
    return bonus

def fit():
    layouts,groups,_=pickle.load(gzip.open(OUT/'sandi2.data.gz','rb'))
    ck=torch.load(OUT/'expanded.pt',weights_only=False)
    codes=ck['codes'];ranks={c:k for k,c in enumerate(codes) if k}
    keys,rev=index_points(codes,layouts)
    bb=Backbone(); readout=head(len(codes)).eval();readout.load_state_dict(ck['weights'])
    metrics={}
    singles={}
    for split,group in zip(('validation','test'),groups[1:]):
        options=[]
        for _,_,rows in group:
            run=[]
            for r in rows:
                if r is None:run=[];continue
                nxt=ranks.get(r[0],0)
                if len(run)>=64 and nxt:options.append((run[-64:],nxt))
                run.append(nxt)
        random.Random(819).shuffle(options)
        options=options[:4096]
        vals=Counter()
        for j in range(0,len(options),32):
            inp,target=zip(*options[j:j+32])
            with torch.no_grad():
                base=readout(bb.features(tensor(inp))[:,-1])
                bias=torch.from_numpy(np.stack([recency_bonus(x,keys,rev) for x in inp])).cuda()
                for a in (0.,.5,1.,2.,3.,4.):
                    z=base+a*bias
                    vals[a]+=torch.nn.functional.cross_entropy(z,tensor(target),reduction='sum').item()
        metrics[split]={a:v/len(options) for a,v in vals.items()}
        singles[split]=len(options)
    coef=min(metrics['validation'],key=metrics['validation'].get)
    report=dict(coefficient=coef,nll=metrics,n=singles)
    (OUT/'recency.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':fit()
