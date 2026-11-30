"""Generate independent, offline IEC-104 field traces from an exported checkpoint."""
import bisect
import csv
import hashlib
import json
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

run, previous, out = map(Path,sys.argv[1:])
seed = 20261125
sha = hashlib.sha256((run/"phase.pt").read_bytes()).hexdigest()
checkpoint = json.loads((run/"checkpoint.json").read_text())
assert sha == checkpoint["sha256"] and checkpoint["epoch"] == 20
manifest = json.loads((previous/"manifest.json").read_text())
support = {(r["scene"],r["field"]) for r in json.loads((run/"train_support.json").read_text())}
names = {"direction":"传输方向","causetx":"传送原因","sq":"顺序标志","numix":"信息对象数","nega":"否定标志",
         "test":"测试标志","siq":"单点信息与质量","qds":"质量描述","float":"浮点读数分箱","normval":"归一化读数分箱"}
with (run/"history.pkl").open("rb") as f: history = pickle.load(f)
info = dict(sha256=sha,epoch=20,seed=seed,selection="lower median test stream by number of direction observations",
            scenes={}, exported_kernel_sha256=hashlib.sha256((run/"candidate_probs.npz").read_bytes()).hexdigest())
with np.load(run/"candidate_probs.npz") as bank:
    for scene, stem in [("site_normal","normal"),("lab_flood","flood")]:
        flows = history[scene]
        eligible = [(sum(counts.values()),int(s)) for (s,f),(counts,_) in flows.items()
                    if f=="direction" and manifest[scene]["stream_split"][s]=="test"]
        eligible.sort()
        size, stream = eligible[(len(eligible)-1)//2]
        scene_info = {"stream":stream,"fields":{}}
        with (out/(stem+".csv")).open("w",encoding="utf-8-sig",newline="") as fp:
            w=csv.writer(fp)
            w.writerow(["场景","字段","字段含义","字段内序号","生成值","值的口径","该场景训练集有此字段"])
            for field, label in names.items():
                if (str(stream),field) not in flows: continue
                cells, real_runs=flows[str(stream),field]
                n=sum(cells.values())
                p=bank[scene+"_"+field]
                width=p.shape[1]
                assert p.shape[0]==6*width+1 and np.allclose(p.sum(axis=1),1)
                cdf=p.cumsum(1); cdf[:,-1]=1
                cdf=cdf.tolist()
                rng=random.Random(f"{seed}/{scene}/{field}")
                value=bisect.bisect_right(cdf[-1],rng.random())
                sample=[value]; age=1
                for _ in range(n-1):
                    row=min(5,age.bit_length()-1)*width+value
                    nxt=bisect.bisect_right(cdf[row],rng.random())
                    age=age+1 if nxt==value else 1
                    sample.append(nxt); value=nxt
                unit="0 至服务端 / 1 自服务端" if field=="direction" else (
                    "有符号对数分箱编号，32 为零" if field in ("float","normval") else "解码字段值")
                trained=(scene,field) in support
                w.writerows([stem,field,label,i,v,unit,"有" if trained else "无"] for i,v in enumerate(sample,1))
                actual=Counter()
                for (x,b,y),m in cells.items():actual[y]+=m
                gen=Counter(sample)
                switches=sum(x!=y for x,y in zip(sample,sample[1:]))
                scene_info["fields"][field]=dict(n=n,trained=trained,generated_hist=gen,actual_hist=actual,
                    generated_switches=switches,actual_switches=sum(real_runs.values())-1,
                    sample_tv=sum(abs(gen[k]-actual[k]) for k in gen.keys()|actual.keys())/(2*n))
        info["scenes"][scene]=scene_info
(out/"examples.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
