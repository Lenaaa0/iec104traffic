"""Train-only physical-state priors, separate from the neural token cache.

Strong same-record relations and recent-step transitions are empirical priors,
not a device process model or IEC compliance rules.
"""
from collections import Counter,defaultdict
import math
import numpy as np
from .context import physical_key
from .events import FLOAT_SCALE,usable
from .planning import optimization_rows
from ..sandi2.fields import entries


def bucket(dt):
    return sum(dt>limit for limit in (5000,20000,100000,1000000))


def sign(value):return None if value is None else int(value>0)-int(value<0)


class PointDynamics:
    def __init__(self,layouts,flows):
        self.absolute=defaultdict(Counter);self.steps=defaultdict(Counter);self.conditional=defaultdict(Counter)
        self.by_sign=defaultdict(Counter);self.transitions=defaultdict(list);self.max_dt=defaultdict(int);pairs=defaultdict(list);self.usage=Counter()
        for _,_,raw in flows:
            previous={};time=0;seen=0
            for row in raw:
                if row is None or not usable(layouts[row[0]]):previous.clear();continue
                time+=row[1];layout=layouts[row[0]]
                objects=iter(entries(layout,row[2],row[3]));values={}
                for frame in layout[1]:
                    if frame[0]!='I':continue
                    batch={}
                    for _,q,_ in frame[-1]:
                        key,value,_=next(objects)
                        if key[2] not in (9,13,34,36) or value is None or q&128:continue
                        pk=physical_key(key);scale=FLOAT_SCALE if pk[2]==13 else 1;n=round(value*scale)
                        self.absolute[pk][n]+=1;batch[pk]=n
                    keys=sorted(batch)
                    for i,a in enumerate(keys):
                        for b in keys[i+1:]:
                            if a[2]==b[2]:pairs[a,b].append((batch[a],batch[b]))
                    values.update(batch)
                for key,value in values.items():
                    if key in previous:
                        old,when,last_step=previous[key];dt=max(0,time-when);step=value-old
                        self.steps[key][step]+=1;self.conditional[key,bucket(dt),sign(last_step)][step]+=1
                        self.by_sign[key,sign(last_step)][step]+=1;self.transitions[key].append((dt,last_step,step));self.max_dt[key]=max(self.max_dt[key],dt)
                    else:step=None
                    previous[key]=(value,time,step)
                seen+=1
        self.step_bins={};self.by_step=defaultdict(Counter);self.by_dt_step=defaultdict(Counter)
        for key,rows in self.transitions.items():
            magnitudes=[abs(old) for _,old,_ in rows if old is not None]
            bounds=np.unique(np.quantile(magnitudes,[.5,.75,.9,.95,.99])).tolist() if magnitudes else []
            self.step_bins[key]=bounds
            for dt,old,new in rows:
                if old is None:continue
                b=int(np.searchsorted(bounds,abs(old),side='right'))
                self.by_step[key,sign(old),b][new]+=1
                self.by_dt_step[key,bucket(dt),sign(old),b][new]+=1
        self.transitions.clear()
        self.absolute=dict(self.absolute);self.relations=defaultdict(list)
        for (a,b),samples in pairs.items():
            if len(samples)<100:continue
            x=np.asarray(samples,float)
            if not np.std(x[:,0]) or not np.std(x[:,1]):continue
            corr=float(np.corrcoef(x.T)[0,1])
            if abs(corr)<.99:continue
            for source,target,xx,yy in [(a,b,x[:,0],x[:,1]),(b,a,x[:,1],x[:,0])]:
                slope=float(np.dot(xx-xx.mean(),yy-yy.mean())/np.dot(xx-xx.mean(),xx-xx.mean()))
                intercept=float(yy.mean()-slope*xx.mean());residual=yy-(slope*xx+intercept)
                self.relations[target].append(dict(source=source,slope=slope,intercept=intercept,lo=float(residual.min())-1,hi=float(residual.max())+1,n=len(samples),corr=corr))

    def weights(self,key,context,base,current=None,gap_us=0):
        pk=physical_key(key)
        if pk not in self.absolute:return base
        state=getattr(context,'physical',{}).get(pk) if context is not None else None
        weights=base
        if state is not None and self.steps.get(pk):
            _,when,value,last_step=state;scale=FLOAT_SCALE if pk[2]==13 else 1
            center=round(value*scale);dt=max(0,context.transactions.time_us+gap_us-when)
            if dt<=self.max_dt[pk]:
                last=sign(round(last_step*scale)) if last_step is not None else None
                b=int(np.searchsorted(self.step_bins.get(pk,[]),abs(round(last_step*scale)),side='right')) if last_step is not None else -1
                counts=self.by_dt_step.get((pk,bucket(dt),last,b),{})
                if sum(counts.values())<32:counts=self.by_step.get((pk,last,b),{})
                if sum(counts.values())<32:counts=self.conditional.get((pk,bucket(dt),last),{})
                if sum(counts.values())<32:counts=self.by_sign.get((pk,last),{})
                if sum(counts.values())<32:counts=self.steps[pk]
                lo=min(self.absolute[pk]);hi=max(self.absolute[pk])
                candidate={center+d:n for d,n in counts.items() if lo<=center+d<=hi}
                if candidate:weights=candidate;self.usage['physical_step_conditioning']+=1
        relations=[r for r in self.relations.get(pk,[]) if current and r['source'] in current]
        if relations:
            # Highest-support predictor is stable; do not intersect noisy bands
            # from many correlated predictors into an unjustifiably empty range.
            r=max(relations,key=lambda r:r['n']);prediction=r['slope']*current[r['source']]+r['intercept']
            lo=math.floor(prediction+r['lo']);hi=math.ceil(prediction+r['hi'])
            filtered={v:n for v,n in weights.items() if lo<=v<=hi} if weights else {}
            if not filtered:
                filtered={v:n for v,n in self.absolute[pk].items() if lo<=v<=hi}
                self.usage['joint_absolute_reanchor']+=bool(filtered)
            if filtered:weights=filtered;self.usage['joint_value_conditioning']+=1
            else:self.usage['unresolved_joint_support']+=1
        return weights

    def metadata(self):
        return dict(points=len(self.absolute),directed_relations=sum(map(len,self.relations.values())),
                    min_relation_samples=100,min_abs_correlation=.99,min_transition_samples=32,step_conditioning='elapsed time, previous step sign and training magnitude quantile',
                    state='persists independently of neural context; value tokens still use visible codec anchors',usage=dict(self.usage))
