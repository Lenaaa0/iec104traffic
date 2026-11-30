"""Offline single-field, flow-level random effects; base is the preceding shared PEFT."""
import bisect
import random
from collections import Counter
import numpy as np

class CountModel:
    def __init__(self,path,offsets=(0.,)):
        with np.load(path,allow_pickle=False) as bank:
            key='site_normal_numix'
            self.base=bank[key+'_base']; keys=bank[key+'_contexts']; overrides=bank[key+'_rows']
        self.width=self.base.shape[1]
        self.offsets=list(map(float,offsets)); self.tables=[]
        for shift in self.offsets:
            def convert(p,x):
                row=p.copy()
                if x!=256 and shift!=0:
                    row[x]*=np.exp(-shift)
                    row/=row.sum()
                c=row.cumsum(); c[-1]=1.
                return c.tolist()
            rows=[convert(row,256 if i==len(self.base)-1 else i%self.width) for i,row in enumerate(self.base)]
            special={tuple(k):convert(row,int(k[1])) for k,row in zip(keys,overrides)}
            self.tables.append((rows,special))

    def draw(self,n,seed):
        mode=random.Random(seed+'/flow-propensity').randrange(len(self.tables)) if len(self.tables)>1 else 0
        rows,special=self.tables[mode]; r=random.Random(seed).random
        u=x=256; age=0; seq=[]
        for i in range(n):
            b=min(5,age.bit_length()-1) if age else 6
            c=special.get((u,x,b),rows[-1 if x==256 else b*self.width+x])
            y=bisect.bisect_right(c,r())
            age=age+1 if y==x else 1
            u,x=x,y; seq.append(y)
        return np.asarray(seq)
