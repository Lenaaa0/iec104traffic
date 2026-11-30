import csv
import itertools
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from common import *

sys.path[:0]=[str(JOINT),str(EVENT)]
from prepare_fields import WIRESHARK,sources
from reference import clock_ns,NAMES

def decode(path):
    env=dict(os.environ)
    env['LD_LIBRARY_PATH']=str(WIRESHARK/'lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    cmd=[str(WIRESHARK/'bin/tshark'),'-nr',str(path),'-T','fields','-E','occurrence=a']
    for f in ['frame.time_relative','tcp.stream',*NAMES]:
        cmd.extend(['-e',f])
    starts={}; lasts={}; bins=defaultdict(Counter); totals=Counter()
    with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,text=True) as proc:
        for t,i,*cols in csv.reader(proc.stdout,delimiter='\t'):
            if not i: continue
            ns=clock_ns(t)
            starts.setdefault(i,ns)
            assert ns>=lasts.get(i,ns)
            lasts[i]=ns
            counts=[len(field.split(',')) if field else 0 for field in cols]
            assert len(set(counts))==1
            if counts[0]:
                bins[i][(ns-starts[i])//10**9]+=counts[0]
                totals[i]+=counts[0]
        if proc.wait(): raise RuntimeError('TShark failed')
    rows={}
    for i,start in starts.items():
        dur=lasts[i]-start
        w=dur//10**9
        series=np.array([bins[i][k] for k in range(w)],dtype=np.int64)
        tail=bins[i][w]
        assert series.sum()+tail==totals[i]
        rows[i]=dict(n=totals[i],duration=dur/1e9,w=w,tail=tail,
            hist=sorted((int(x),v) for x,v in Counter(series).items()),
            mean=float(series.mean()) if w else None,
            p50=float(np.percentile(series,50)) if w else None,p90=float(np.percentile(series,90)) if w else None,
            empty=float(np.mean(series==0)) if w else None,
            delta=float(np.abs(np.diff(series)).mean()) if w>1 else None)
    return rows

def main():
    cfg=protocol()
    assert cfg['parent']==read(PHASE/'checkpoint.json')['sha256']
    save('protocol.json',cfg)
    shutil.copyfile(JOINT/'manifest.json',OUT/'split.json')
    ref=pickle.loads((EVENT/'reference.pkl').read_bytes())
    manifest=read(OUT/'split.json')
    parts={k:[] for k in ('train','validation','test','excluded')}
    counts={}
    with tempfile.TemporaryDirectory() as temp:
        for s,path,origin in itertools.islice(sources(Path(temp)),2):
            assert origin==manifest[s]['origin'] and sha(path)==manifest[s]['sha256']
            rows=decode(path)
            assert set(rows)==set(manifest[s]['stream_split'])
            for i,r in rows.items():
                part=manifest[s]['stream_split'][i] or 'excluded'
                old=ref[s][part][i]
                assert (r['n'],r['tail'],dict(r['hist']))==(old['n'],old['partial'],dict(old['windows']))
                parts[part].append(dict(scene=s,stream=i,**r))
            counts[s]={}
            for k,allrows in parts.items():
                rr=[r for r in allrows if r['scene']==s]
                counts[s][k]=dict(flows=len(rr),positive=sum(r['n']>0 for r in rr),events=sum(r['n'] for r in rr),windows=sum(r['w'] for r in rr),tail=sum(r['tail'] for r in rr),adjacent_pairs=sum(max(0,r['w']-1) for r in rr),measurable_delta=sum(r['w']>=2 for r in rr))
    for k,rows in parts.items(): save(k+'.json',rows)
    save('capture_audit.json',counts)
    print('capture counts and all prior per-flow histograms verified',counts,flush=True)

if __name__=='__main__': main()
