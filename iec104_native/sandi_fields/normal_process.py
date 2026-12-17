"""Training-only operating state for the normal telemetry generator.

The latent level and its recent increments persist across token-cache resets.
Only summary counts, single-record structures and curve parameters are used.
There are no saved trajectories, point-name rules, or evaluation inputs.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import reduce
from math import cos, gcd, pi
from random import Random

import numpy as np

from ..sandi2.fields import entries
from .context import physical_key
from .events import FLOAT_SCALE, MAX_GAP, usable
from .gap_codec import gap_bin
from .planning import Plan, weighted


def initial_status(layouts, flows):
    """A repeated, high-support binary transition observed at connection start.

    Count each connection once. Do not treat an isolated point or an update
    following a capture break as a startup convention.
    """
    votes = Counter()
    total = 0
    for _, _, rows in flows:
        prefix = []
        seen = 0
        for row in rows:
            if row is None:
                break
            layout = layouts[row[0]]
            if not usable(layout):
                if seen:
                    break
                continue
            seen += 1
            values = iter(entries(layout, row[2], row[3]))
            for frame in layout[1]:
                if frame[0] != 'I':
                    continue
                for obj in frame[-1]:
                    key, value, _ = next(values)
                    if layout[0] and frame[1] == 1 and frame[3] == 3 and value in (0, 1):
                        prefix.append((frame[4], key[1], obj[0], int(value)))
            if seen == 8:
                break
        if seen:
            total += 1
        if (len(prefix) >= 2 and prefix[0][:3] == prefix[1][:3]
                and prefix[0][3] != prefix[1][3]):
            votes[prefix[0], prefix[1][3]] += 1
    if not votes:
        return None
    ((oa, ca, ioa, start), end), n = votes.most_common(1)[0]
    if n < 32 or n < .8*total:
        return None
    frame = ('I', 1, 0, 3, oa, ca, ((ioa, 0, ()),))
    eligible = {row[0] for _,_,rows in flows for row in rows if row is not None and usable(layouts[row[0]])}
    if not any(layouts[i][0] and len(layouts[i][1])==3 for i in eligible):
        return None
    if not any(layouts[i][0] and any(f[:6]==frame[:6] and len(f[-1])==1 and f[-1][0][0]==ioa
                                     for f in layouts[i][1]) for i in eligible):
        return None
    return frame, (start, end), n, total


def _kind(layout):
    server, frames = layout
    return int(server), tuple(0 if f[0]=='S' else f[1] for f in frames)


def _background(layout):
    return all(f[0]=='S' or (f[1] not in (100,103) and f[3]!=20) for f in layout[1])


def _samples(layout, values, clocks):
    it = iter(entries(layout,values,clocks))
    for frame in layout[1]:
        if frame[0] != 'I':
            continue
        batch = {}
        for _,q,_ in frame[-1]:
            key,value,_ = next(it)
            if key[2] in (13,36):
                batch[physical_key(key)] = None if q&128 or value is None or not np.isfinite(value) else round(value*FLOAT_SCALE)
        yield batch


def _runs(layouts, flows):
    for _,_,rows in flows:
        run = []
        for row in rows:
            if row is None or not usable(layouts[row[0]]):
                if run:
                    yield run
                run = []
            else:
                run.append(row)
        if run:
            yield run


def _segments(values, threshold):
    """Fit summaries of consecutive large increments, with no stored prefixes."""
    diffs = np.diff(values)
    i = 0
    while i < len(diffs):
        if abs(diffs[i]) < threshold:
            i += 1
            continue
        start = i
        while i<len(diffs) and abs(diffs[i]) >= threshold and diffs[i]*diffs[start] > 0:
            i += 1
        if i-start >= 3:
            yield values[start], values[i], i-start


def _step_bin(step):
    return (int(step>0)-int(step<0),abs(int(step)).bit_length())


@dataclass(frozen=True)
class Level:
    low: int
    high: int
    unit: int

    def nearest(self, value):
        value = self.low + round((value-self.low)/self.unit)*self.unit
        return max(self.low,min(self.high,value))


class NormalProcess:
    """One profile per station, fitted only on its optimization connections."""
    def __init__(self, layouts, flows, dynamics, boundaries):
        self.ready = False
        self.boundaries = boundaries
        points = {k:v for k,v in dynamics.absolute.items()
                  if k[0] and k[2]==13 and len(v)>8 and sum(v.values())>=256}
        if not points or not boundaries:
            return
        self.driver = max(points,key=lambda k:sum(points[k].values()))
        self.levels = {}
        for k,counts in points.items():
            low, high = min(counts),max(counts)
            unit = reduce(gcd,(v-low for v in counts))
            self.levels[k] = Level(low,high,max(1,unit))
        self.steps = defaultdict(Counter)
        self.motion = []
        self.starts = []
        self.background = defaultdict(Counter)
        self.timing = defaultdict(Counter)
        self.bounds = self.levels[self.driver]
        pairs = defaultdict(list)
        records, paths = [], []
        increments = []
        for rows in _runs(layouts,flows):
            path, chunk = [], []
            for idx,gap,values,clocks in rows:
                layout = layouts[idx]
                changes = []
                for batch in _samples(layout,values,clocks):
                    if self.driver not in batch:
                        continue
                    value = batch[self.driver]
                    if value is None:
                        if path:
                            paths.append(path)
                        path = []
                        continue
                    if path:
                        changes.append(abs(value-path[-1]))
                        increments.append(changes[-1])
                    for k,y in batch.items():
                        if k in points and k!=self.driver and y is not None:
                            pairs[k].append((value,y))
                    path.append(value)
                chunk.append((idx,min(MAX_GAP,max(0,int(gap))),max(changes,default=0)))
            if path:
                paths.append(path)
            records.append(chunk)
        if len(increments)<512 or not any(increments):
            return
        self.threshold = max(2*self.bounds.unit,int(np.quantile(increments,.95)))
        self.curves = {}
        for key,rows in pairs.items():
            if len(rows)<128:
                continue
            x,y = np.asarray(rows,float).T
            if not np.ptp(x) or not np.ptp(y) or abs(np.corrcoef(x,y)[0,1])<.95:
                continue
            # Robust, locally interpolated conditional medians handle nonlinearity.
            knots = []
            for indices in np.array_split(np.argsort(x),min(48,len(rows)//12)):
                xx,yy = np.median(x[indices]),np.median(y[indices])
                if not knots or xx>knots[-1][0]:
                    knots.append((xx,yy))
            if len(knots)>=6:
                self.curves[key]=np.asarray(knots).T
        if not self.curves:
            return
        for path in paths:
            self.starts.append(path[0])
            self.motion.extend(_segments(path,self.threshold))
            previous = 0
            for a,b in zip(path,path[1:]):
                step = b-a
                if abs(step)<self.threshold:
                    level = self.level_bin(a)
                    for key in ((level,_step_bin(previous)),(level,None),(None,_step_bin(previous)),(None,None)):
                        self.steps[key][step]+=1
                previous = step
        if len(self.motion)<12 or not self.steps[None,None]:
            return
        self.period = sum(map(len,records))/len(self.motion)
        self.step_support = {}
        self.typical = {}
        for k in (self.driver,*self.curves):
            counts=dynamics.steps[k]
            nonzero=[abs(d) for d,n in counts.items() if d for _ in range(n)]
            self.typical[k]=max(self.levels[k].unit,int(np.median(nonzero)) if nonzero else 0)
            self.step_support[k]={d:n for d,n in counts.items() if d and abs(d)<=4*self.typical[k]}
        # Count each transition inside a continuous capture run only.
        for chunk in records:
            prev = older = None
            for start in range(0,len(chunk),32):
                block = chunk[start:start+32]
                active = sum(change>=self.threshold for _,_,change in block)>=2
                for idx,gap,_ in block:
                    layout = layouts[idx]
                    kind = _kind(layout)
                    if _background(layout):
                        for key in ((active,older,prev),(active,None,prev),(active,None,None)):
                            self.background[key][idx]+=1
                    for key in ((prev,kind),(None,kind)):
                        self.timing[key][gap]+=1
                    older,prev = prev,kind
        self.layouts = {idx:layouts[idx] for counts in self.background.values() for idx in counts}
        self.group = frozenset({self.driver,*self.curves})
        self.startup = initial_status(layouts, flows)
        self.hits = {idx:self.channels(layout) for idx,layout in self.layouts.items()}
        # Distinct point groups reported during a fast update need not arrive
        # in the same packet. Learn which combinations can actually be sent.
        self.bundles = Counter({i:n for i,n in self.background[True,None,None].items()
                                if self.hits[i] and len(self.layouts[i][1])==1})
        self.covered = frozenset().union(*(self.hits[i] for i in self.bundles))
        self.ready = all(self.background.get((mode,None,None)) for mode in (False,True))
        self.gap_tables = {}
        for key,counter in self.timing.items():
            hist = defaultdict(list)
            for gap,n in sorted(counter.items()):
                hist[gap_bin(gap,boundaries)].extend([gap]*n)
            self.gap_tables[key] = (sum(counter.values()),dict(hist))

    def level_bin(self,value):
        return min(23,max(0,(value-self.bounds.low)*24//(self.bounds.high-self.bounds.low)))

    def channels(self,layout):
        return self.group.intersection((layout[0],f[5],13,o[0]) for f in layout[1]
                                       if f[0]=='I' and f[1] in (13,36) for o in f[-1])

    def session(self,seed):
        if not self.ready:
            raise ValueError('Not enough training support for a trajectory')
        return ProcessState(self,seed)


class ProcessState:
    """Per-connection state. Neural sampling still determines emitted fields."""
    def __init__(self,profile,seed):
        self.profile=profile
        self.rng=Random(seed)
        # Random residual phase avoids a compulsory change at the start of
        # each short session. Later intervals jitter around training exposure.
        self.next_change=self.rng.random()*profile.period
        self.startup=profile.startup
        self.status_values=deque()
        if self.startup and Random(seed ^ 0x53544154).random() >= self.startup[2]/self.startup[3]:
            self.startup=None
        self.level=self.rng.choice(profile.starts)
        self.last_step=0
        self.ramp=deque()
        self.pending=frozenset()
        self.older=self.prev=None
        self.targets={}
        self.usage=Counter()

    def _begin_ramp(self):
        p,rng=self.profile,self.rng
        local=sorted(p.motion,key=lambda row:abs(row[0]-self.level))[:12]
        a,b,n=rng.choice(local)
        amplitude=(b-a)*rng.uniform(.85,1.15)
        finish=p.bounds.nearest(self.level+amplitude)
        if abs(finish-self.level)<abs(amplitude)*.5:
            finish=p.bounds.nearest(self.level-amplitude)
        n=max(3,round(n*rng.uniform(.85,1.15)))
        for j in range(1,n+1):
            f=(1-cos(pi*j/n))/2
            self.ramp.append(p.bounds.nearest(self.level+(finish-self.level)*f))
        self.usage['excursions']+=1

    def _move(self):
        p=self.profile
        if self.ramp:
            value=self.ramp.popleft()
            self.usage['active_updates']+=1
        else:
            b=p.level_bin(self.level)
            trend=_step_bin(self.last_step)
            for k in ((b,trend),(b,None),(None,trend),(None,None)):
                support=p.steps.get(k,{})
                if sum(support.values())>=24:
                    break
            valid={d:n for d,n in support.items() if p.bounds.low<=self.level+d<=p.bounds.high}
            value=self.level+(weighted(valid,self.rng) if valid else 0)
        self.last_step=value-self.level
        self.level=value

    def _background_plan(self,plan,require_business):
        p=self.profile
        if plan.role=='background':
            if not self.ramp and not self.pending and self.next_change<=0:
                self._begin_ramp()
                self.next_change+=self.rng.uniform(.65,1.35)*p.period
            mode=bool(self.ramp or self.pending)
            for key in ((mode,self.older,self.prev),(mode,None,self.prev),(mode,None,None)):
                counts=p.background.get(key,{})
                if sum(counts.values())>=24:
                    break
            if require_business:
                counts={k:n for k,n in counts.items() if any(f[0]=='I' for f in p.layouts[k][1])}
            if counts:
                idx=weighted(counts,self.rng)
                if mode and p.hits[idx] and p.bundles:
                    outstanding=self.pending or p.covered
                    best=max(len(p.hits[k]&outstanding) for k in p.bundles)
                    eligible={k:n for k,n in p.bundles.items() if len(p.hits[k]&outstanding)==best}
                    idx=weighted(eligible,self.rng)
                layout=p.layouts[idx]
                plan=Plan(layout,plan.gap_us,'background',neural_gap=True)
        return plan

    def _observe(self,keys):
        p=self.profile
        if keys and not self.pending and self.ramp:
            self._move()
            self.pending=p.covered
        elif not self.pending and p.driver in keys:
            self._move()
        self.pending=self.pending-keys

    def prepare(self,plan,require_business=False):
        p=self.profile
        self.next_change-=1
        if self.startup and plan.role=='interrogation' and plan.layout[0]:
            frame, values, _, _ = self.startup
            current=plan.layout[1]
            if len(current)==1 and current[0][:2]==('I',100) and current[0][3]==7:
                plan=Plan((True,(*current,frame,frame)),plan.gap_us,plan.role)
                self.status_values.extend(values)
                self.usage['initial_status_transitions']+=1
            self.startup=None
        elif plan.role!='interrogation':
            self.startup=None
        plan=self._background_plan(plan,require_business)
        kind=_kind(plan.layout)
        if plan.neural_gap:
            for key in ((self.prev,kind),(None,kind)):
                n,hist=p.gap_tables.get(key,(0,None))
                if n>=24:
                    plan.gap_histogram=hist
                    self.usage['conditional_timing']+=1
                    break
        self.older,self.prev=self.prev,kind
        self.targets={}
        if not plan.layout[0]:
            return plan
        keys=p.channels(plan.layout)
        self._observe(keys)
        if p.driver in keys:
            self.targets[p.driver]=self.level
        for k in keys & p.curves.keys():
            x,y=p.curves[k]
            self.targets[k]=p.levels[k].nearest(np.interp(self.level,x,y))
        return plan

    def numeric_prior(self,key,context,cot):
        if self.status_values and key[2]==1 and cot==3:
            return {self.status_values.popleft():1}
        pk=physical_key(key)
        if pk not in self.targets:
            return None
        self.usage['conditioned_values']+=1
        level=self.profile.levels[pk]
        target=self.targets[pk]
        last=context.physical.get(pk)
        previous=round(last[2]*FLOAT_SCALE) if last else None
        # Spontaneous reports are change-driven. Allow an unchanged sampled
        # value in response to a poll. Avoid excessive flat spans from rounding.
        if previous is not None and cot==3 and pk!=self.profile.driver:
            scale=self.profile.typical[pk]
            if abs(target-previous)<=4*scale:
                moves=self.profile.step_support[pk]
                choices={previous+d:n/(1+((previous+d-target)/scale)**2)**2
                         for d,n in moves.items() if level.low<=previous+d<=level.high}
                if choices:
                    self.usage['local_change_prior']+=1
                    return choices
        return {target+i*level.unit:w for i,w in [(-1,1),(0,8),(1,1)]
                if level.low<=target+i*level.unit<=level.high and
                (cot!=3 or target+i*level.unit!=previous)}

    def metadata(self):
        p=self.profile
        return dict(model='normal-trajectory-v3',driver=list(p.driver),peers=[list(k) for k in sorted(p.curves)],
                    initial_status_support=list(p.startup[2:]) if p.startup else None,
                    train_excursions=len(p.motion),mean_period_records=p.period,
                    empirical_weight=dict(trajectory_values=.85,conditional_gap=.85,other_weighted_fields=.5),
                    scope='training-only station prior, not a physical simulation or measured device state',
                    change_threshold=p.threshold/FLOAT_SCALE,**self.usage)
