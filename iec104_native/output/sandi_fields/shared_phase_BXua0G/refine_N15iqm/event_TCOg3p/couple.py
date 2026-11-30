"""Normal-only coupling of four anonymized ASDU header fields to a sampled numix trace."""
import bisect
import random
from collections import Counter,defaultdict
import numpy as np

class ConditionalHeaders:
    def __init__(self,training):
        hist=Counter()
        for flow in training.values():
            if flow['n']:
                for tpl,n in flow['header'].items():hist[tpl]+=n/flow['n']
        groups=defaultdict(Counter)
        for tpl,v in hist.items():groups[tpl[1]][tpl]=v
        self.kernels={}
        for key,counts in [(None,hist),*groups.items()]:
            values=list(counts);p=np.array([counts[v] for v in values])
            c=(p/p.sum()).cumsum();c[-1]=1
            self.kernels[key]=(values,c.tolist())
    def draw(self,nums,seed):
        rng=random.Random(seed).random;out=[]
        for n in nums:
            values,c=self.kernels.get(int(n),self.kernels[None]);tpl=values[bisect.bisect_right(c,rng())]
            out.append((tpl[0],int(n),tpl[2],tpl[3],tpl[4]))
        return out
