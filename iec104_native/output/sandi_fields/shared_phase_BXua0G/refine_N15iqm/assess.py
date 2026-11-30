"""Select on validation only, then perform paired autonomous rollouts on previously used test flows."""
import bisect,csv,hashlib,json,math,pickle,random,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

old,phase,dest=map(Path,sys.argv[1:])
scenes=('site_normal','lab_flood'); fields=('numix','siq')
metrics=('field_tv','switch_mae','run_tv','first_nll','within_nll')
manifest=json.loads((old/'manifest.json').read_text())
pairs=pickle.loads((dest/'pairs.pkl').read_bytes())
truth=pickle.loads((phase/'history.pkl').read_bytes())
components=pickle.loads((dest/'components.pkl').read_bytes())
baseline=np.load(phase/'candidate_probs.npz')
def save(name,obj): (dest/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def qds_stability(scene):
    series=[c for (i,f),(c,r) in truth[scene].items() if f=='qds' and manifest[scene]['stream_split'][i]=='train' and sum(c.values())>1]
    return (0.5+sum(len({y for x,b,y in c})==1 for c in series))/(1+len(series))

class Kernel:
    def __init__(self,s,f,arm):
        self.component=components[s,f]
        fallback={'parent':None,'support':'support','transfer':'transfer','quality_transfer':'transfer',
                  'counts':'transfer','lora':'transfer'}[arm]
        self.prob=baseline[s+'_'+f] if fallback is None else self.component[fallback]
        self.special=self.component.get({'counts':'observed','lora':'lora'}.get(arm),{})
        self.gate=qds_stability(s) if arm=='quality_transfer' else 0.
        self.width=self.prob.shape[-1]
        cdf=np.cumsum(self.prob,1);cdf[:,-1]=1
        self.cdf=cdf.tolist();self.overrides={}
        for key,row in self.special.items():
            a=row.cumsum();a[-1]=1.;self.overrides[key]=a.tolist()
    def index(self,x,b):return -1 if x==256 else b*self.width+x
    def probability(self,u,x,b):
        return self.special.get((u,x,b),self.prob[self.index(x,b)])
    def draw(self,n,seed):
        r=random.Random(seed).random
        u=x=256;age=0;vals=[];changes=0
        constant=(random.Random(seed+'/flow').random()<self.gate) if self.gate else False
        for k in range(n):
            b=min(5,age.bit_length()-1) if age else 6
            row=self.overrides.get((u,x,b),self.cdf[self.index(x,b)])
            y=bisect.bisect_right(row,r())
            if constant and age: y=x
            age=age+1 if x==y else 1
            if k and x!=y:changes+=1
            vals.append(y);u,x=x,y
        return vals,changes

def score(kernel,ctr,runs,seed,reps):
    actual=np.zeros(kernel.width); within_ll=0; changes=0
    for (u,x,b,y),m in ctr.items():
        p=kernel.probability(u,x,b)[y]
        if x==256:first_nll=-math.log(p)
        else:within_ll+=m*math.log(p);changes+=m*(x!=y)
        actual[y]+=m
    n=int(actual.sum())
    if kernel.gate:
        within_ll=float(np.logaddexp(math.log1p(-kernel.gate)+within_ll,math.log(kernel.gate) if changes==0 else -np.inf))
    target=np.array([runs[i] for i in range(6)]); assert changes+1==target.sum()
    v=[]
    for i in range(reps):
        seq,c=kernel.draw(n,seed+'/'+str(i))
        arr=np.asarray(seq)
        counts=np.bincount(arr,minlength=kernel.width)
        boundaries=np.flatnonzero(np.diff(arr))+1
        lens=np.diff(np.r_[0,boundaries,n])
        bins=np.bincount(np.minimum(5,np.floor(np.log2(lens)).astype(int)),minlength=6)
        v.append([np.abs(counts-actual).sum()/(2*n),abs(c-changes)/max(1,n-1),.5*np.abs(bins/bins.sum()-target/target.sum()).sum()])
    return dict(zip(metrics,[*np.mean(v,axis=0),first_nll,-within_ll/(n-1)]))

def evaluate(s,f,split,arm):
    kernel=Kernel(s,f,arm); rows=[]
    for (i,field),ctr in pairs[s].items():
        if f!=field or manifest[s]['stream_split'][i]!=split:continue
        _,runs=truth[s][i,f]
        prefix=('phase-32/' if split=='test' else 'val-64/')+f'{s}/{i}/{f}'
        rows.append(dict(scene=s,field=f,stream=i,split=split,arm=arm,n=sum(ctr.values()),
                         **score(kernel,ctr,runs,prefix,32 if split=='test' else 64)))
    return rows

def mean(rows):return {m:float(np.mean([r[m] for r in rows])) for m in metrics}
save('protocol.json',dict(selection='For each scene/field choose on validation only. Minimize sum of field TV, switch-rate MAE, run-length TV. Require field TV and switch MAE each within 0.005 of parent, first NLL within 0.10, within NLL within 0.03. Parent is eligible. Ties retain earlier simpler arm.',
    fitting='Freeze original backbone. Shared rank-8 output LoRA with penultimate-value gating, initialized with training-only vocabulary smoothing and second-order observed counts. No Flood SIQ targets in training.',
    quality_transfer='Unobserved field hypothesis only: probability of flow-wide persistence estimated from training QDS trajectories with a Beta(0.5,0.5) prior; destination/start distribution learned from source SIQ.',
    validation_draws=64,test_draws=32,selection_seed='val-64',test_seed='phase-32',typeid_used=False))
selection={}; rows=[]; validation={}
for s in scenes:
    for f in fields:
        key=s+'/'+f
        arms=['parent','support','counts','lora'] if components[s,f].get('observed') else ['parent','support','transfer','quality_transfer']
        val={}
        for a in arms:
            r=evaluate(s,f,'validation',a); rows+=r; val[a]=mean(r)
        parent=val['parent']
        eligible=[a for a in arms if all(val[a][k]<=parent[k]+band for k,band in [('field_tv',.005),('switch_mae',.005),('first_nll',.10),('within_nll',.03)])]
        selection[key]=min(eligible,key=lambda a:sum(val[a][k] for k in metrics[:3]))
        validation[key]=val
save('selection.json',dict(policy=selection,validation=validation))
summary={}
for s in scenes:
    for f in fields:
        key=s+'/'+f; summary[key]={}
        for a in dict.fromkeys(['parent',selection[key]]):
            r=evaluate(s,f,'test',a);rows+=r;summary[key][a]=mean(r)
with (dest/'by_flow.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('test.json',summary)
# Package only selected contexts and fallback probabilities, usable as a field-only model.
model={}
for s in scenes:
    for f in fields:
        a=selection[s+'/'+f]; kernel=Kernel(s,f,a); key=s+'_'+f
        model[key+'_base']=kernel.prob
        keys=list(kernel.special)
        model[key+'_contexts']=np.array(keys,dtype=int).reshape(-1,3)
        model[key+'_rows']=np.stack([kernel.special[x] for x in keys]) if keys else np.empty((0,kernel.width))
        model[key+'_gate']=np.array(kernel.gate)
np.savez_compressed(dest/'selected_fields.npz',**model)
print(json.dumps(selection),flush=True)
