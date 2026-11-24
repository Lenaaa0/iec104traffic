"""Fit and evaluate readout heads on frozen causal ChatGLM2 event representations."""
import argparse
import gzip
import json
import pickle
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from iec104_generation.trafficllm_backend import ChatGLM2Backend
from .codec import normal_v1

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"iec104_native/output/sandi2"
WIDTH=256

class Backbone:
    def __init__(self):
        backend=ChatGLM2Backend(str(ROOT/'models/chatglm2/chatglm2-6b'),pre_seq_len=None,dtype='float16')
        backend._load()
        self.net=backend._model.transformer.eval()
    @torch.inference_mode()
    def features(self, ids):
        # Each observed packet layout receives one stable, distinct input embedding.
        # z=0 is start/unknown. Only training layouts receive a positive code.
        h=self.net(input_ids=ids+3000,use_cache=False,return_dict=True).last_hidden_state
        return F.layer_norm(h.transpose(0,1)[:,:,:WIDTH].float(),(WIDTH,))

def head(n):
    return nn.Sequential(nn.Linear(WIDTH,256),nn.GELU(),nn.Linear(256,n)).cuda()

def runs(group, ranks, layouts, expanded):
    result=[]
    for stream,ep,rows in group:
        current=[]
        for row in rows:
            if row is None or (not expanded and not normal_v1(layouts[row[0]])):
                if current:result.append(current)
                current=[]
            else:
                current.append(ranks.get(row[0],0))
        if current:result.append(current)
    return result

def chunks(rs,k):
    data=[]
    for run in rs:
        for i in range(0,len(run),k):
            y=run[i:i+k]
            if y:data.append(([run[i-1] if i else 0]+y[:-1]+[0]*(k-len(y)),y+[-100]*(k-len(y))))
    return data

def tensor(x):
    return torch.tensor(x,dtype=torch.long,device='cuda')

def features(bb,data):
    xs=[]; ys=[]
    for i in range(0,len(data),32):
        x,y=zip(*data[i:i+32])
        labels=tensor(y).flatten()
        keep=labels>0
        xs.append(bb.features(tensor(x)).reshape(-1,WIDTH)[keep].half())
        ys.append(labels[keep])
    return torch.cat(xs),torch.cat(ys)

def train(bb,layouts,groups,stage,k,expanded):
    rng=random.Random(819)
    counts=Counter(row[0] for _,_,rows in groups[0] for row in rows if row is not None and
                   (expanded or normal_v1(layouts[row[0]])))
    codes=[None]+[key for key,_ in counts.most_common()]
    ranks={key:i for i,key in enumerate(codes) if i}
    rs=[runs(g,ranks,layouts,expanded) for g in groups]
    data=chunks(rs[0],k);rng.shuffle(data)
    X,Y=features(bb,data[:max(1,98304//k)])
    vd=chunks(rs[1],k);rng.shuffle(vd)
    vx,vy=features(bb,vd[:max(1,6144//k)])
    model=head(len(codes))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=float('inf')
    for ep in range(16):
        for idx in torch.randperm(len(Y),device="cuda").split(512):
            logits=model(X[idx].float())
            loss=F.cross_entropy(logits,Y[idx])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=F.cross_entropy(model(vx.float()),vy).item()
        if val<best:
            best=val
            torch.save(dict(weights=model.state_dict(),codes=codes,context=k,expanded=expanded),
                       OUT/(stage+'.pt'))
    checkpoint=torch.load(OUT/(stage+'.pt'),weights_only=False)
    model.load_state_dict(checkpoint['weights'])
    # Evaluate identical target positions, with equal unknown handling and no target in inputs.
    bundle=[(run,i) for run in rs[2] for i in range(64,len(run))]
    rng.shuffle(bundle); bundle=bundle[:1536]
    final={}
    for mode in (['ordered'] if k==4 else ['ordered','last4','shuffle']):
        ctx=4 if mode=='last4' else k
        inputs=[]; targets=[]; skipped=0
        for run,i in bundle:
            row=run[i-ctx:i]
            if mode=='shuffle':row=rng.sample(row[:-1],len(row)-1)+row[-1:]
            if run[i]==0:skipped+=1;continue
            inputs.append(row);targets.append(run[i])
        scores=[];correct=0
        with torch.no_grad():
            for pos in range(0,len(targets),32):
                feat=bb.features(tensor(inputs[pos:pos+32]))[:,-1]
                logits=model(feat)
                tgt=tensor(targets[pos:pos+32])
                scores.extend(F.cross_entropy(logits,tgt,reduction='none').tolist())
                correct+=(logits.argmax(-1)==tgt).sum().item()
        final[mode]=dict(layout_nll=np.mean(scores),layout_acc=correct/len(scores),
                         tested=len(scores),unknown=skipped)
    report=dict(stage=stage,training_targets=len(Y),context=k,vocabulary=len(codes)-1,
                best_validation_nll=best,test=final)
    (OUT/(stage+'.json')).write_text(json.dumps(report,indent=2))
    print(report,flush=True)

def main():
    torch.manual_seed(819)
    layouts,groups,_=pickle.load(gzip.open(OUT/'sandi2.data.gz','rb'))
    bb=Backbone()
    for stage,k,expanded in [('diversity',4,False),('history',64,False),('expanded',64,True)]:
        train(bb,layouts,groups,stage,k,expanded)
if __name__=='__main__':
    main()
