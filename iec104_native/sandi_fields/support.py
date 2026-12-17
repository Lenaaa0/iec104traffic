"""Optimization-split numerical and timing support for neural field decoding.

These are empirical generation domains, not universal protocol/physical rules.
No test captures, evaluation features or classifier predictions are read.
"""
from collections import defaultdict,Counter
from .planning import optimization_rows
from .events import FLOAT_SCALE,MAX_GAP
from ..sandi2.codec import FORM
from ..sandi2.fields import entries


class FieldSupport:
    def __init__(self,layouts,flows,scene):
        self.absolute=defaultdict(Counter);self.steps=defaultdict(Counter);self.quality=defaultdict(Counter)
        self.gaps=defaultdict(list);self.iat=[];self.excluded_unrepresentable=0
        self.streams=[]
        for sid,_,raw in flows:
            selected=optimization_rows(layouts,raw,scene);limit=len(selected)
            if not any(any(f[0]=='I' for f in layouts[r[0]][1]) for r in selected):continue
            self.streams.append(str(sid));previous={};lastdir=None;last_i=None;t=0;seen=0
            for row in raw:
                from .events import usable
                if row is None or not usable(layouts[row[0]]):
                    previous.clear();lastdir=None;last_i=None;continue
                if seen>=limit:break
                layout=layouts[row[0]];d=layout[0];gap=int(row[1]);t+=gap
                if lastdir is not None:self.gaps[lastdir,d].append(gap)
                lastdir=d
                if d and any(f[0]=='I' for f in layout[1]):
                    if last_i is not None:self.iat.append(t-last_i)
                    last_i=t
                qualities=[o[1] for f in layout[1] if f[0]=='I' for o in f[-1]]
                updates={}
                for (key,value,_),q in zip(entries(layout,row[2],row[3]),qualities):
                    tid=key[2]
                    if tid in (100,103):continue
                    self.quality[key][q]+=1
                    if value is None or FORM[tid][1] and q&128:previous.pop(key,None);continue
                    scale=FLOAT_SCALE if FORM[tid][0]=='f' else 1;n=round(value*scale)
                    bound=0xffffff if FORM[tid][0]=='f' else 32768 if FORM[tid][0]=='h' else 255
                    if not -bound<=n<=bound:
                        self.excluded_unrepresentable+=1;continue
                    self.absolute[key][n]+=1
                    if key in previous and seen-previous[key][0]<=32:self.steps[key][n-previous[key][1]]+=1
                    updates[key]=(seen,n)
                previous.update(updates)
                seen+=1
        self.absolute_counts={k:dict(v) for k,v in self.absolute.items()}
        self.step_counts={k:dict(v) for k,v in self.steps.items()}
        self.quality_counts={k:dict(v) for k,v in self.quality.items()}
        self.absolute={k:tuple(sorted(v)) for k,v in self.absolute.items()}
        self.steps={k:tuple(sorted(v)) for k,v in self.steps.items()}
        self.quality={k:tuple(sorted(v)) for k,v in self.quality.items()}
        self.gap_bounds={k:(max(0,min(v)),min(MAX_GAP,max(v))) for k,v in self.gaps.items()}
        self.iat_min=max(0,min(self.iat)) if self.iat else 0
        from .dynamics import PointDynamics
        self.dynamics=PointDynamics(layouts,flows) if scene==0 else None

    def candidates(self,key,context):
        values=self.absolute.get(key)
        if not values:return None
        if FORM[key[2]][0]=='B':return values
        scale=FLOAT_SCALE if FORM[key[2]][0]=='f' else 1
        anchor=round(context.anchor(key)*scale) if context else 0
        has_anchor=context is not None and context.has_anchor(key)
        if has_anchor and self.steps.get(key):
            result=tuple(anchor+d for d in self.steps[key] if values[0]<=anchor+d<=values[-1])
            if result:return result
        return values

    def weights(self,key,context,current=None,gap_us=0):
        base=self._weights(key,context)
        return self.dynamics.weights(key,context,base,current,gap_us) if self.dynamics and key[2] in (9,13,34,36) else base

    def _weights(self,key,context):
        candidates=self.candidates(key,context)
        if candidates is None:return None
        scale=FLOAT_SCALE if FORM[key[2]][0]=='f' else 1
        anchor=round(context.anchor(key)*scale) if context else 0
        if FORM[key[2]][0] != 'B' and context is not None and context.has_anchor(key) and self.steps.get(key):
            counts={anchor+d:n for d,n in self.step_counts[key].items() if anchor+d in candidates}
            if counts:return counts
        return {v:self.absolute_counts[key][v] for v in candidates}

    def gap_range(self,context,direction=None):
        prev=getattr(context,'last_direction',None)
        if prev is None:return None
        candidates=[v for (a,b),v in self.gap_bounds.items() if a==prev and (direction is None or b==direction)]
        if not candidates:return None
        lo=min(x[0] for x in candidates);hi=max(x[1] for x in candidates)
        last_i=getattr(context,'last_server_i_time',None)
        if direction and last_i is not None:
            lo=max(lo,self.iat_min-(context.transactions.time_us-last_i))
        return max(0,lo),max(lo,hi)

    def metadata(self):
        return dict(training_streams=self.streams,numeric_points=len(self.absolute),step_points=len(self.steps),excluded_unrepresentable=self.excluded_unrepresentable,
                    gap_bounds={str(k):v for k,v in self.gap_bounds.items()},minimum_server_record_iat_us=self.iat_min,
                    dynamics=self.dynamics.metadata() if self.dynamics else None,neural_prior_mix=0.5,scope='training support, not a universal physical bound; equal neural/per-point conditional empirical probabilities')
