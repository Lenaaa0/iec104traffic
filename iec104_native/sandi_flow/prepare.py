"""Build split-disjoint, contiguous normal flow windows from the TShark TSV."""
import argparse
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from .schema import HEADER_PROMPT, HISTORY, WIDTH, compact, decode, prompt, valid_header

def prepare(tsv,out):
    spans={}
    with tsv.open() as rows:
        for line in rows:
            t,s,*_ = line.split("\t",2)
            t=float(t)
            if s not in spans:
                spans[s]=[t,t]
            spans[s][1]=t
    start=min(a for a,b in spans.values())
    end=max(b for a,b in spans.values())
    def period(t):
        f=(t-start)/(end-start)
        return "train" if f<.70 else "validation" if f<.85 else "test"
    splits={s:period(a) for s,(a,b) in spans.items() if period(a)==period(b)}
    rng=random.Random(927)
    headers=defaultdict(dict)
    samples=defaultdict(list)
    seen=Counter()
    coverage=Counter()
    last={}
    next_seq={}
    windows=defaultdict(lambda:deque(maxlen=HISTORY+WIDTH))
    serial=Counter()
    sizes=dict(train=1800,validation=120,test=120)
    with tsv.open() as rows:
        for line in rows:
            t,s,src,sp,dst,dp,seq,raw=line.rstrip("\n").split("\t")
            split=splits.get(s)
            if not split:continue
            server=sp=="2404"
            ep=[int((dst if server else src).split(".")[-1]),int(dp if server else sp),
                int((src if server else dst).split(".")[-1])]
            if not valid_header(ep) or (not server and dp!="2404"):continue
            headers[split][s]=ep
            t=float(t)
            gap=round(1000*(t-last.get(s,t)))
            last[s]=t
            data=bytes.fromhex(raw)
            key=(s,server)
            if key in next_seq and next_seq[key]!=int(seq):
                windows[s].clear()
            if data:next_seq[key]=(int(seq)+len(data)) % (2**32)
            row=decode(data,gap,server)
            coverage[split,'all']+=1
            if row is None:
                windows[s].clear()
                continue
            coverage[split,'supported']+=1
            win=windows[s]
            win.append(row)
            serial[s]+=1
            if len(win)<WIDTH or serial[s]%WIDTH:continue
            history=list(win)[:-WIDTH]
            if rng.random()<.12:history=[]
            sample=dict(instruction=prompt(ep,history),output=compact(list(win)[-WIDTH:]),
                        header=ep,history=history,stream=s,time=t)
            seen[split]+=1
            store=samples[split]
            if len(store)<sizes[split]:store.append(sample)
            else:
                idx=rng.randrange(seen[split])
                if idx<sizes[split]:store[idx]=sample
    out.mkdir(parents=True,exist_ok=True)
    for split,items in samples.items():
        eps=list(headers[split].values())
        for i in range(max(1,len(items)//8)):
            items.append(dict(instruction=HEADER_PROMPT,output=compact(rng.choice(eps))))
        rng.shuffle(items)
        (out/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in items))
    summary=dict(streams=dict(Counter(splits.values())),omitted_crossing=len(spans)-len(splits),
                 candidate_windows=dict(seen),records={f'{s}_{k}':n for (s,k),n in coverage.items()},
                 examples={s:len(v) for s,v in samples.items()})
    (out/'manifest.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tsv",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    prepare(a.tsv,a.out)
