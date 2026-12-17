"""Normal-only activity model. Fits statistics, never source event sequences."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import sqrt
from random import Random

import numpy as np

from .events import FLOAT_SCALE
from .context import physical_key
from .normal_process import NormalProcess, ProcessState, _background, _kind, _runs, _samples
from .planning import Plan, weighted


WINDOW = 64
MIN_SUPPORT = 16
BANDS = (1.5, 3, 10, 50)


def activity(steps, scale):
    if len(steps) < 2:
        return None
    travel = sum(map(abs, steps)) / (len(steps) * scale)
    return sum(travel > edge for edge in BANDS)


def _interrogations(layouts, rows):
    """Count only complete, contiguous GI response shapes. 0 denotes a client S."""
    pending = None
    for idx, *_ in rows:
        server, frames = layouts[idx]
        if any(f[0]=='I' and f[1]==100 and f[3]==6 for f in frames):
            pending = []
        if pending is None:
            continue
        n = sum(f[0]=='I' and f[3]==20 for f in frames)
        if n:
            pending.append(n)
        elif not server and frames == (('S',),) and pending and pending[-1]:
            pending.append(0)
        if any(f[0]=='I' and f[1]==100 and f[3]==10 for f in frames):
            if pending and pending[-1]==0:
                pending.pop()
            if pending:
                yield tuple(pending)
            pending = None


def repack_gi(plans, shapes, rng):
    """Only consume adjacent free slots. No dropped polls or partial transactions."""
    output = list(plans)
    i = 0
    while i < len(plans):
        if plans[i].role!='interrogation':
            i += 1
            continue
        begin = i
        while i<len(plans) and plans[i].role=='interrogation':
            i += 1
        batch = plans[begin:i]
        if len(batch)<4:
            continue
        data = [f for p in batch[2:-1] for f in p.layout[1]]
        if not data or any(f[0]!='I' or f[3]!=20 for f in data):
            continue
        free = i
        while free<len(plans) and plans[free].role=='background':
            free += 1
        options = {sizes:n for sizes,n in shapes.items()
                   if sum(sizes)==len(data) and len(batch)-3<=len(sizes)<=free-begin-3}
        if not options:
            continue
        sizes = weighted(options,rng)
        replacement, offset = batch[:2], 0
        for n in sizes:
            layout = (True,tuple(data[offset:offset+n])) if n else (False,(('S',),))
            replacement.append(Plan(layout,batch[2].gap_us,'interrogation',neural_gap=True))
            offset += n
        replacement.append(batch[-1])
        output[begin:begin+len(replacement)] = replacement
    return output


@dataclass(frozen=True)
class Pace:
    speed: float
    turn_probability: float
    spread: float


class RegimeProfile(NormalProcess):
    """Summaries computed independently within contiguous training runs."""
    fit_stride = WINDOW
    preserve_composite = False
    def __init__(self, layouts, flows, dynamics, boundaries):
        super().__init__(layouts,flows,dynamics,boundaries)
        if not self.ready:
            return
        self.paces = defaultdict(list)
        self.by_band = defaultdict(Counter)
        self.gi_shapes = Counter()
        observed_counts = set()
        has_client_s = False
        for run in _runs(layouts,flows):
            self.gi_shapes.update(_interrogations(layouts,run))
            for start in range(0,len(run),self.fit_stride):
                block = run[start:start+self.fit_stride]
                steps, previous = [], None
                for idx, _, values, clocks in block:
                    layout=layouts[idx]
                    if layout[0]:
                        observed_counts.add(len(layout[1]))
                    elif layout[1]==(('S',),):
                        has_client_s=True
                    for batch in _samples(layout,values,clocks):
                        if self.driver not in batch:
                            continue
                        level=batch[self.driver]
                        if previous is not None and level is not None:
                            steps.append(level-previous)
                        previous=level
                band=activity(steps,self.bounds.unit)
                if band is None:
                    continue
                nonzero=np.asarray([d for d in steps if d],float)
                if len(nonzero)<2:
                    continue
                magnitude=np.abs(nonzero)
                pace=Pace(float(magnitude.mean()),float(np.mean(nonzero[:-1]*nonzero[1:]<0)),
                          float(np.std(magnitude)/magnitude.mean()))
                self.paces[band].append(pace)
                older=prev=None
                for idx,*_ in block:
                    layout=layouts[idx]
                    if _background(layout):
                        for key in dict.fromkeys(((band,older,prev),(band,None,prev),(band,None,None))):
                            self.by_band[key][idx]+=1
                    older,prev=prev,_kind(layout)
        self.bands = sorted(k for k,v in self.paces.items()
                            if len(v)>=MIN_SUPPORT and self.by_band[k,None,None])
        self.gi_shapes = Counter({s:n for s,n in self.gi_shapes.items()
                                  if all(k in observed_counts if k else has_client_s for k in s)})
        # Only use simple, duplicate-free reports to coordinate a simultaneous
        # update. Composite packets remain in the ordinary background pool.
        self.bundles=Counter({k:n for k,n in self.bundles.items()
                              if len(self.layouts[k][1][0][-1])==len(self.hits[k])})
        self.covered=frozenset().union(*(self.hits[i] for i in self.bundles))
        self.gradients={}
        for key,(x,y) in self.curves.items():
            if abs(np.corrcoef(x,y)[0,1])>.995:
                self.gradients[key]=float(np.polyfit(x,y,1)[0])
        self.ready = len(self.bands)>=3

    def session(self,seed):
        if not self.ready:
            raise ValueError('Insufficient normal training regimes')
        return RegimeState(self,seed)


class RegimeState(ProcessState):
    def __init__(self,profile,seed):
        super().__init__(profile,seed)
        self.pace_rng=Random(seed ^ 0x50414345)
        self.direction=self.pace_rng.choice((-1,1))
        self.velocity=0.
        self.band=None
        self.index=0
        self.schedule=[]
        self.visits=Counter()
        self.last_level={}

    def schedule_session(self,plans):
        # Stratify across a finite budget with square-root frequency smoothing.
        # Keep the selection independent of values, model draws and file names.
        rng=self.pace_rng
        n=(len(plans)+WINDOW-1)//WINDOW
        weights=[sqrt(len(self.profile.paces[b])) for b in self.profile.bands]
        cdf=np.cumsum(weights)/sum(weights)
        phase=rng.random()
        self.schedule=[self.profile.bands[min(len(cdf)-1,int(np.searchsorted(cdf,(i+phase)/n)))]
                       for i in range(n)]
        rng.shuffle(self.schedule)
        return repack_gi(plans,self.profile.gi_shapes,Random(rng.getrandbits(64)))

    def prepare(self,plan,require_business=False):
        if self.index%WINDOW==0:
            band=self.schedule[self.index//WINDOW]
            # An outstanding co-report is a within-phase sampling aid. A slow
            # phase might not visit that point for hundreds of records.
            if self.pending and self.band!=band:
                self.pending=frozenset()
                self.usage['expired_group_boundaries']+=1
            self.band=band
            self.pace=self.pace_rng.choice(self.profile.paces[band])
            if self.index==0 or self.pace_rng.random()<self.pace.turn_probability:
                self.direction=self.pace_rng.choice((-1,1))
            self.velocity=self.pace.speed
            # Start a sustained interval towards the interior if the expected
            # travel would immediately hit the observed range boundary.
            forecast=self.level+8*self.direction*self.velocity
            if not self.profile.bounds.low<=forecast<=self.profile.bounds.high:
                self.direction*=-1
            self.visits[band]+=1
        self.index+=1
        return super().prepare(plan,require_business)

    def _background_plan(self,plan,require_business):
        if plan.role!='background':
            return plan
        p=self.profile
        for key in ((self.band,self.older,self.prev),(self.band,None,self.prev),(self.band,None,None)):
            counts=p.by_band.get(key,{})
            if sum(counts.values())>=MIN_SUPPORT:
                break
        if require_business:
            counts={i:n for i,n in counts.items() if any(f[0]=='I' for f in p.layouts[i][1])}
            if not counts:
                counts={i:n for i,n in p.by_band[self.band,None,None].items()
                        if any(f[0]=='I' for f in p.layouts[i][1])}
        if not counts:
            return plan
        idx=weighted(counts,self.rng)
        if (self.band>=3 and p.hits[idx] and p.bundles
                and not (p.preserve_composite and len(p.layouts[idx][1]) > 1)):
            # Prefer well-supported partial groups to a rare maximal super-set.
            need=self.pending or p.covered
            choices={i:n*len(p.hits[i]) for i,n in p.bundles.items() if p.hits[i]<=need}
            if choices:
                idx=weighted(choices,self.rng)
        return Plan(p.layouts[idx],plan.gap_us,'background',neural_gap=True)

    def _observe(self,keys):
        if not keys:
            return
        if self.pending:
            self.pending=self.pending-keys
            return
        if self.band>=3:
            self._move()
            self.pending=self.profile.covered-keys
        elif self.profile.driver in keys:
            self._move()

    def _move(self):
        rng=self.pace_rng
        b=self.profile.bounds
        # Observed reversals include one-tick measurement oscillations.
        # Only a sustained change of direction should reverse the latent level.
        # Use P(reverse then hold), leaving measurement noise to the sampler.
        turn=self.pace.turn_probability
        turn=turn*(1-turn)
        if self.band>=2:
            turn=min(turn,.025)
        if rng.random()<turn:
            self.direction*=-1
        persistence=(.35,.65,.8,.85,.9)[self.band]
        noise=rng.gauss(0,min(.35,self.pace.spread)*sqrt(1-persistence**2))
        self.velocity=max(b.unit,persistence*self.velocity+(1-persistence+noise)*self.pace.speed)
        step=max(b.unit,min(self.velocity,self.pace.speed*2.25))
        if not b.low<=self.level+self.direction*step<=b.high:
            self.direction*=-1
        value=b.nearest(self.level+self.direction*step)
        self.last_step=value-self.level
        self.level=value

    def numeric_prior(self,key,context,cot):
        pk=physical_key(key)
        if pk not in self.targets:
            return super().numeric_prior(key,context,cot)
        last=context.physical.get(pk)
        previous_level=self.last_level.get(pk)
        self.last_level[pk]=self.level
        if not last or cot!=3 or previous_level is None:
            return super().numeric_prior(key,context,cot)
        previous=round(last[2]*FLOAT_SCALE)
        target=self.targets[pk]
        level=self.profile.levels[pk]
        if pk in self.profile.gradients:
            # Interpolate absolute levels, but preserve local continuity across
            # sparse visits by advancing from the previous emitted observation.
            expected=(self.level-previous_level)*self.profile.gradients[pk]
            predicted=previous+expected
            correction=min(.2*abs(expected),abs(target-predicted)*.1)
            target=level.nearest(predicted+correction*(1 if target>predicted else -1))
        delta=target-previous
        if pk==self.profile.driver and self.last_step:
            # Use a causal increment when the emitted value is a tick off
            # the latent level. Correct larger deviations gradually.
            adjustment=delta-self.last_step
            limit=max(0,abs(self.last_step)//3)
            target=level.nearest(previous+self.last_step+max(-limit,min(limit,adjustment)))
            delta=target-previous
        if not delta or (pk not in self.profile.gradients and pk!=self.profile.driver
                         and abs(delta)<.6*self.profile.typical[pk]):
            return super().numeric_prior(key,context,cot)
        self.usage['conditioned_values']+=1
        self.usage['directed_increments']+=1
        radius=max(level.unit,round(.10*abs(delta)/level.unit)*level.unit)
        if pk==self.profile.driver and abs(delta)==level.unit:
            # Do not add an extra quantisation tick to a one-tick update.
            return {target:1}
        return {target+i*radius:w for i,w in ((-1,1),(0,10),(1,1))
                if level.low<=target+i*radius<=level.high and (target+i*radius-previous)*delta>0}

    def metadata(self):
        m=super().metadata()
        for k in ('train_excursions','mean_period_records','change_threshold'):
            m.pop(k,None)
        m.update(model='normal-regimes-v4',window_records=WINDOW,visits=dict(self.visits),
                 training_blocks={k:len(v) for k,v in self.profile.paces.items()},
                 regime_sampling='stratified square-root training frequency',
                 interrogation_shapes=len(self.profile.gi_shapes))
        return m
