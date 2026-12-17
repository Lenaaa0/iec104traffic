"""Train-only traffic scheduling; never reads evaluation captures.

A shared neural model still generates measurement/status fields. This explicit
statistical layer schedules transactions, joint ASDU shapes and conditional
inter-arrival times. It does not replay payloads or measured values.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
import random

from .events import usable,MAX_GAP
from ..sandi2.codec import FORM


def weighted(counter,rng):
    keys=list(counter)
    if not keys:raise ValueError('empty training distribution')
    return rng.choices(keys,weights=[counter[k] for k in keys],k=1)[0]


def shape(layout):
    d,frames=layout
    return d,tuple(('S',) if f[0]=='S' else ('I',f[1],f[2],f[3],f[4],f[5],len(f[-1])) for f in frames)


def optimization_rows(layouts,rows,scene):
    blocks=[];block=[]
    for row in rows:
        if row is None or not usable(layouts[row[0]]):
            if block:blocks.append(block);block=[]
            continue
        block.append(row)
        if len(block)==8:blocks.append(block);block=[]
    if block:blocks.append(block)
    if scene and len(blocks)>1:blocks=blocks[:max(1,int(len(blocks)*.8))]
    return [r for b in blocks for r in b]


@dataclass
class Plan:
    layout:tuple
    gap_us:int
    role:str
    neural_gap:bool=False


class Profile:
    def __init__(self,layouts,flows,scene):
        self.scene=scene;self.shapes=Counter();self.background=Counter();self.points=defaultdict(Counter);self.gaps=defaultdict(list)
        self.counts=defaultdict(Counter);self.periods=defaultdict(list);self.regimes=[];self.training_stream_ids=[]
        for sid,ep,raw_rows in flows:
            rows=optimization_rows(layouts,raw_rows,scene)
            if not any(any(f[0]=='I' for f in layouts[r[0]][1]) for r in rows):continue
            self.training_stream_ids.append(str(sid));last={};regime=dict(stream_id=str(sid),shapes=Counter(),transitions=defaultdict(Counter),gaps=defaultdict(list),types=set(),points=defaultdict(Counter),sender_shapes=Counter(),sender_gaps=[])
            prev=None;since_sender=0;sender_seen=False
            for i,row in enumerate(rows):
                layout=layouts[row[0]];s=shape(layout);gap=max(0,min(MAX_GAP,int(row[1])));d=layout[0]
                self.shapes[s]+=1;self.gaps[s].append(gap);regime['shapes'][s]+=1
                regime['transitions'][prev][s]+=1;regime['gaps'][prev,s].append(gap);prev=s
                since_sender+=gap
                if d and any(f[0]=='I' for f in layout[1]):
                    regime['sender_shapes'][s]+=1
                    if sender_seen:regime['sender_gaps'].append(since_sender)
                    sender_seen=True;since_sender=0
                background=True
                for f in layout[1]:
                    if f[0]!='I':continue
                    _,tid,sq,cot,oa,ca,objects=f;header=(d,tid,cot,oa,ca,sq)
                    self.counts[header][len(objects)]+=1;regime['types'].add(tid)
                    for addr,_,_ in objects:self.points[header][addr]+=1;regime['points'][header][addr]+=1
                    if tid in (100,103) or cot==20:background=False
                    if not d and tid in (100,103) and cot==6:
                        if tid in last:self.periods[tid].append(i-last[tid])
                        last[tid]=i
                if background:self.background[s]+=1
            self.regimes.append(regime)
        if not self.shapes:raise ValueError('No supported training business for scheduler')

    def materialize(self,s,rng,point_pool=None):
        d,fs=s;frames=[];pool=point_pool or self.points
        for f in fs:
            if f[0]=='S':frames.append(f);continue
            _,tid,sq,cot,oa,ca,n=f;header=(d,tid,cot,oa,ca,sq);points=pool[header]
            if tid in (100,103):addresses=[0]
            elif sq:
                starts={a:w for a,w in points.items() if all(a+j in points for j in range(n))}
                start=weighted(starts,rng);addresses=list(range(start,start+n))
            else:
                # Preserve unique objects within an ASDU; empirical marginal
                # weights determine point choice, not lexicographic byte bias.
                available=dict(points);addresses=[]
                for _ in range(n):
                    if not available:available=dict(points)
                    address=weighted(available,rng);addresses.append(address);available.pop(address)
            timed=bool(FORM[tid][2]);frames.append(('I',tid,sq,cot,oa,ca,tuple((a,0,(0,0,0,0,0) if timed else ()) for a in addresses)))
        return d,tuple(frames)

    def gap(self,layout,rng):
        s=shape(layout);pool=self.gaps.get(s)
        if not pool:
            pool=[g for key,gs in self.gaps.items() if key[0]==s[0] for g in gs]
        return int(rng.choice(pool))

    def transaction(self,tid,rng):
        candidates=[]
        for d,t,c,oa,ca,sq in self.points:
            if not d and t==tid and c==6 and (True,t,7,oa,ca,0) in self.points:
                if tid!=100 or (True,t,10,oa,ca,0) in self.points:candidates.append((oa,ca))
        if not candidates:return []
        oa,ca=rng.choice(candidates)
        def command(d,c):return self.materialize((d,(('I',tid,0,c,oa,ca,1),)),rng)
        layouts=[command(False,6),command(True,7)]
        if tid==100:
            frames=[]
            # GI enumerates the training-bound station point table. Build
            # fresh groups from addresses/counts; no values or packet replay.
            for header,points in sorted(self.points.items()):
                d,t,c,o,a,sq=header
                if not d or c!=20 or a!=ca or o!=oa:continue
                remaining=set(points);counts=self.counts[header]
                while remaining:
                    options=[]
                    for n in counts:
                        if sq:
                            starts=[v for v in points if all(v+j in points for j in range(n)) and any(v+j in remaining for j in range(n))]
                            if starts:options.append((n,starts))
                        elif n<=len(points):options.append((n,None))
                    if not options:raise ValueError('GI point table cannot be partitioned using training shapes')
                    fitting=[x for x in options if x[0]<=len(remaining)] or options
                    n,starts=max(fitting,key=lambda x:x[0])
                    if sq:
                        start=max(starts,key=lambda v:sum(v+j in remaining for j in range(n)));addresses=list(range(start,start+n))
                    else:
                        addresses=sorted(remaining)[:n]
                        addresses+=sorted(set(points)-set(addresses))[:n-len(addresses)]
                    remaining.difference_update(addresses);timed=bool(FORM[t][2])
                    frames.append(('I',t,sq,c,o,a,tuple((v,0,(0,0,0,0,0) if timed else ()) for v in addresses)))
            if not frames:return []
            sizes=sorted({len(fs) for d,fs in self.shapes if d})
            while frames:
                n=max((v for v in sizes if v<=len(frames)),default=1)
                layouts.append((True,tuple(frames[:n])));frames=frames[n:]
            layouts.append(command(True,10))
        return [Plan(l,self.gap(l,rng),'interrogation' if tid==100 else 'clock_sync') for l in layouts]

    def plans(self,length,seed,server_only=False,flood_type=None):
        rng=random.Random(seed);out=[]
        if self.scene:
            regimes=[r for r in self.regimes if flood_type is None or r['types']=={flood_type}]
            if not regimes:raise ValueError('Requested flood type has no supported training connection')
            # One source mode per synthetic connection, equal connection weight.
            # The optional type is explicit, never inferred from test data.
            r=rng.choice(regimes);prev=None
            for i in range(length):
                if server_only:
                    s=weighted(r['sender_shapes'],rng);gap=rng.choice(r['sender_gaps'] or [0])
                else:
                    choices=r['transitions'].get(prev) or r['shapes']
                    if i==length-1 and not any(any(f[0]=='I' for f in p.layout[1]) for p in out):
                        choices={s:w for s,w in r['shapes'].items() if any(f[0]=='I' for f in s[1])}
                    s=weighted(choices,rng)
                    gap=rng.choice(r['gaps'].get((prev,s)) or self.gaps[s]);prev=s
                out.append(Plan(self.materialize(s,rng,r['points']),min(MAX_GAP,int(gap)),'flood',neural_gap=True))
            return out,dict(mode='train_connection_mode_neural_timing',timing_source='shared scene model',training_stream=r['stream_id'],types=sorted(r['types']),flood_type=flood_type)
        if not self.background:raise ValueError('No normal background shapes')
        # A new session interrogates its station, but does not manufacture an
        # extra clock request at every start. Sample the residual waiting time
        # of a training renewal process (length-biased interval + uniform phase).
        clock_periods=[max(1,int(v)) for v in self.periods.get(103,[])]
        interval=rng.choices(clock_periods,weights=clock_periods,k=1)[0] if clock_periods else None
        next_due={100:0,103:rng.randrange(interval) if interval else length+1}
        while len(out)<length:
            i=len(out);pending=False
            for tid in (100,103):
                if i<next_due[tid]:continue
                batch=self.transaction(tid,rng)
                periods=self.periods.get(tid,[])
                next_due[tid]=i+max(len(batch)+1,int(rng.choice(periods))) if periods else length+1
                if batch and len(batch)<=length-i:
                    out.extend(batch);pending=True;break
            if pending:continue
            choices=self.background
            if i==length-1 and not any(any(f[0]=='I' for f in p.layout[1]) for p in out):
                choices={s:w for s,w in self.background.items() if any(f[0]=='I' for f in s[1])}
            s=weighted(choices,rng);layout=self.materialize(s,rng)
            out.append(Plan(layout,self.gap(layout,rng),'background'))
        return out,dict(mode='train_transaction_schedule_neural_background',training_streams=self.training_stream_ids,bootstrap_interrogation=True,clock_initial_phase='training stationary renewal')
