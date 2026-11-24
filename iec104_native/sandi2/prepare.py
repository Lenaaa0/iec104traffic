"""Keep time and stream splits identical for every experiment; learn only on train."""
import argparse
import gzip
import json
import pickle
import struct
from collections import Counter,defaultdict
from pathlib import Path
from .codec import parse_segment,serialize,SegmentBuffer

def build(tsv,out):
    spans={}
    with tsv.open() as f:
        for line in f:
            ts,s,_=line.split("\t",2)
            t=float(ts)
            if s not in spans:spans[s]=[t,t]
            spans[s][1]=t
    start=min(a for a,b in spans.values())
    end=max(b for a,b in spans.values())
    def period(t):return 0 if t<start+.7*(end-start) else 1 if t<start+.85*(end-start) else 2
    streams=defaultdict(list); layouts={}; seq={}; stats=Counter(); heads={}; last={};buffers=defaultdict(SegmentBuffer); fragments=[]
    with tsv.open() as f:
        for line in f:
            ts,s,src,sp,dst,dp,sq,hexdata=line.rstrip("\n").split("\t")
            t=round(float(ts)*1000000)
            server=sp=="2404"
            if not server and dp!="2404":continue
            data=bytes.fromhex(hexdata);key=(s,server)
            broken=key in seq and seq[key]!=int(sq)
            seq[key]=(int(sq)+len(data))%(2**32)
            gap=t-last.get(s,t);last[s]=t
            heads[s]=(int((dst if server else src).split(".")[-1]),int(dp if server else sp),int((src if server else dst).split(".")[-1]))
            try:
                complete=buffers[key].feed(int(sq),data)
                if complete is None:
                    stats['partial_tcp_records']+=1
                    continue
                data,cuts=complete
                if len(cuts)>1:
                    fragments.append(dict(stream=s,server=server,end_time_us=t,segment_sizes=cuts))
                pattern,values,clocks,controls=parse_segment(data,server,t//1000)
                if serialize(pattern,values,clocks,controls,t//1000,True)!=data:raise ValueError("roundtrip")
            except (ValueError,struct.error,KeyError,IndexError,OverflowError):
                streams[s].append(None);stats['undecoded']+=1;continue
            stats['roundtrip']+=1
            if not data:stats['pure_tcp']+=1
            if len(controls)>1:stats['multiple_apdu']+=1
            if broken:streams[s].append(None)
            idx=layouts.setdefault(pattern,len(layouts))
            streams[s].append((idx,gap,values,clocks))
    groups=[[],[],[]]
    for s,rows in streams.items():
        a,b=spans[s]
        if period(a)==period(b):groups[period(a)].append((s,heads[s],rows))
    with gzip.open(out,"wb",compresslevel=2) as f:
        pickle.dump((list(layouts),groups,dict(stats)),f,protocol=4)
    out.with_name("segment-cuts.json").write_text(json.dumps(fragments))
    print(len(layouts),dict(stats),[len(g) for g in groups],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tsv",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();build(a.tsv,a.out)
