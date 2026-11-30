"""Paired held-out assessment of start, transition and independent field rollouts."""
import argparse
import bisect
import csv
import hashlib
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def rollout(cdf, first, width, n, seed):
    rng=random.Random(seed)
    h=np.zeros(width,dtype=int)
    runs=np.zeros(6,dtype=int)
    prev=bisect.bisect_right(first,rng.random())
    h[prev]+=1
    age=1
    for _ in range(1,n):
        bucket=min(5,age.bit_length()-1)
        value=bisect.bisect_right(cdf[bucket][prev],rng.random())
        if value==prev:
            age+=1
        else:
            runs[bucket]+=1
            age=1
        h[value]+=1
        prev=value
    runs[min(5,age.bit_length()-1)]+=1
    return h,runs


def score(p, cells, real_runs, seed):
    width=p.shape[1]
    cdf=p.cumsum(1)
    cdf[:,-1]=1.
    first=cdf[-1].tolist()
    transitions=cdf[:-1].reshape(-1,width,width).tolist()
    if len(transitions)==1: transitions=transitions*6
    history=p[:-1].reshape(-1,width,width)
    counts=np.zeros(width,dtype=int)
    within_loss=change_loss=brier=0.
    changes=n_first=0
    for (x,b,y),m in cells.items():
        counts[y]+=m
        if x==256:
            first_loss=-math.log(p[-1,y]); acc=float(np.argmax(p[-1])==y); n_first+=m
        else:
            row=history[b if len(history)>1 else 0,x]
            cost=-math.log(row[y])
            within_loss+=m*cost
            brier+=m*((1-row[x])-int(x!=y))**2
            if x!=y: changes+=m; change_loss+=m*cost
    assert n_first==1
    n=int(counts.sum())
    runs=np.array([real_runs[i] for i in range(6)])
    assert runs.sum()==changes+1
    sims=[]
    for i in range(32):
        h,r=rollout(transitions,first,width,n,seed+"/"+str(i))
        sims.append((abs(int(r.sum())-1-changes)/max(1,n-1),
                     np.abs(r/r.sum()-runs/runs.sum()).sum()/2,
                     np.abs(h/n-counts/n).sum()/2))
    rate,tv,field_tv=np.mean(sims,axis=0)
    return dict(first_nll=first_loss,first_accuracy=acc,within_nll=within_loss/(n-1) if n>1 else None,
                switch_brier=brier/(n-1) if n>1 else None,changed_event_nll=change_loss/changes if changes else None,
                switch_rate_mae=rate if n>1 else None,run_length_tv=tv,field_tv=field_tv)


def main():
    parser=argparse.ArgumentParser()
    for name in ("previous","kernels","out"): parser.add_argument(name,type=Path)
    args=parser.parse_args()
    manifest=json.loads((args.previous/"manifest.json").read_text())
    with (args.out/"history.pkl").open("rb") as fp: history=pickle.load(fp)
    support={(r["scene"],r["field"]) for r in json.loads((args.out/"train_support.json").read_text())}
    results=[]
    with np.load(args.kernels) as base, np.load(args.out/"candidate_probs.npz") as trained:
        for scene,flows in history.items():
            for (stream,field),(cells,runs) in flows.items():
                if manifest[scene]["stream_split"][stream]!="test": continue
                assert field!="typeid"
                key=scene+"_"+field
                seed=f"phase-32/{scene}/{stream}/{field}"
                for arm,model in [("parent",base),("phase",trained)]:
                    results.append(dict(scene=scene,stream=stream,field=field,arm=arm,trained=(scene,field) in support,
                        n=sum(cells.values()),switches=sum(runs.values())-1,**score(model[key],cells,runs,seed)))
    with (args.out/"heldout_by_flow_field.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    summary={}
    for scene in history:
        summary[scene]={}
        for arm in ("parent","phase"):
            subset=[r for r in results if r["scene"]==scene and r["arm"]==arm and r["trained"]]
            agg={}
            for metric in list(results[0])[7:]:
                byfield=defaultdict(list)
                for row in subset:
                    if row[metric] is not None: byfield[row["field"]].append(row[metric])
                agg[metric]=float(np.mean([np.mean(v) for v in byfield.values()])) if byfield else None
            summary[scene][arm]=agg
    save=dict(checkpoint=hashlib.sha256((args.out/"phase.pt").read_bytes()).hexdigest(),macro=summary)
    (args.out/"heldout_summary.json").write_text(json.dumps(save,indent=2,allow_nan=False)+"\n")


if __name__=="__main__": main()
