"""Compare decoded held-out and generated captures at comparable continuity horizons."""
from collections import defaultdict, Counter
from pathlib import Path
import argparse, json, gzip, pickle
import numpy as np
from scapy.all import IP,TCP,PcapReader
from .codec import parse_segment, points,FORM

def measurements(groups):
    gaps=[];intervals=[];changes=[];multis=0;types=Counter();n=0
    for rows in groups:
        last={};time=0
        for layout,gap,vals in rows:
            time+=gap
            gaps.append(gap);n+=1
            multis+=len(layout[1])>1
            types.update(f[1] for f in layout[1] if f[0]=='I')
            values=iter(vals)
            for key in points(layout):
                if not FORM[key[2]][0]:continue
                x=next(values)
                if key[2] not in (34,36):continue
                if key in last:
                    t,v=last[key];intervals.append((time-t)/1000);changes.append(abs(x-v))
                last[key]=(time,x)
    def quant(a):return np.quantile(a,[.1,.5,.9]).tolist() if a else []
    return dict(records=n,multi=int(multis),types=types,delta_us=quant(gaps),revisit_ms=quant(intervals),
                changes=quant(changes),revisits=len(intervals))

def run(data_path,capture,out):
    layouts,groups,_=pickle.load(gzip.open(data_path,'rb'))
    reference=[]
    for _,_,rows in groups[2]:
        current=[]
        for row in rows:
            if row is None:
                if current:reference.append(current)
                current=[]
            else:
                code,gap,vs,cs=row
                current.append((layouts[code],gap,vs))
        if current:reference.append(current)
    wires=defaultdict(list)
    with PcapReader(str(capture)) as src:
        for p in src:
            tcp=p[TCP]
            key=tuple(sorted(((p[IP].src,tcp.sport),(p[IP].dst,tcp.dport))))
            wires[key].append(p)
    decoded=[]
    for packets in wires.values():
        rows=[];prev=packets[4].time
        for p in packets[5:-3]:
            tcp=p[TCP]
            layout,values,_,_=parse_segment(bytes(tcp.payload),tcp.sport==2404,int(p.time*1000))
            dt=round((p.time-prev)*1000000);prev=p.time
            rows.append((layout,dt,values))
        decoded.append(rows)
    # Identical 64-packet windows, nonoverlapping, excluding sparse and broken fragments.
    def windows(seqs):return [r[i:i+64] for r in seqs for i in range(0,len(r)-63,64)]
    report={'holdout':measurements(reference),'free':measurements(decoded),
            'holdout_64':measurements(windows(reference)),'free_64':measurements(windows(decoded))}
    out.write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','capture','out']:p.add_argument(k,type=Path)
    a=p.parse_args();run(a.data,a.capture,a.out)
