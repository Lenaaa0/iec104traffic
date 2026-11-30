"""Train an output LoRA against real fields from both scenes, with one extra field-history observation."""
import hashlib,json,math,pickle,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

old,phase,dest=map(Path,sys.argv[1:])
sys.path[:0]=[str(phase),str(old)]
from train_phase import PhaseModel, SCHEMA, SCENES, CHUNK, START
from joint_fields import INIT,load
expected="993aaa9aa0f5846c2c2af3f5ec3b5550f4fe7ad14fd8befd79ffb41e962f7daa"
assert hashlib.sha256((phase/'phase.pt').read_bytes()).hexdigest()==expected
manifest=json.loads((old/'manifest.json').read_text())
pairs=pickle.loads((dest/'pairs.pkl').read_bytes())
source=np.load(phase/'candidate_probs.npz')
torch.manual_seed(1937)
core=PhaseModel(load(INIT))
parent=torch.load(phase/'phase.pt',map_location='cpu',weights_only=True)
core.load_state_dict(parent['weights'],strict=False); core.requires_grad_(False); core.eval()
runs={}
vocab=defaultdict(set)
train=defaultdict(lambda:defaultdict(Counter))
firsts=defaultdict(Counter)
for s,groups in pairs.items():
    for (i,f),ctr in groups.items():
        if manifest[s]['stream_split'][i]!='train':continue
        for (u,x,b,y),m in ctr.items():
            vocab[f].add(y)
            if x==START:firsts[s,f][y]+=m
        total=sum(ctr.values())-1
        for (u,x,b,y),m in ctr.items():
            phase_id='first' if x==START else 'within'
            train[s,f,phase_id][u,x,b][y]+=m if x==START else m/total
for s,f in [(s,f) for s in SCENES for f in ('siq','numix')]:
    width=SCHEMA[f][1]
    p=source[s+'_'+f]
    # Keep a small full-domain probability; vocab is fitted only on training captures.
    cols=sorted(vocab[f]); limited=np.zeros_like(p); limited[:,cols]=p[:,cols]
    limited/=limited.sum(1,keepdims=True)
    support=.995*limited+.005*p
    transfer=support.copy()
    if (s,f,'first') not in train:
        # Learn start from other-scene first observations of this same field.
        # Retain the target scene's stay probability; redistribute only the switch destinations.
        starts=sum((c for (ss,ff),c in firsts.items() if ff==f),Counter())
        counts=np.array([starts.get(z,0) for z in range(width)],float)
        transfer[-1]=.98*counts/counts.sum()+.02*support[-1]
        tmp=support[:-1].reshape(6,width,width)
        t=transfer[:-1].reshape(6,width,width)
        for b in range(6):
            for x in cols:
                stay=p[b*width+x,x]
                row=tmp[b,x].copy();row[x]=0;row/=row.sum()
                t[b,x]=row*(1-stay);t[b,x,x]=stay
    runs[s,f]=dict(support=support,transfer=transfer)
# Structured shrinkage for observed second-order contexts. Target weights are flow-balanced.
for (s,f,ph),d in train.items():
    obj=runs[s,f]
    if 'observed' not in obj:obj['observed']={}
    width=SCHEMA[f][1]
    counts=Counter()
    for (i,ff),c in pairs[s].items():
        if f==ff and manifest[s]['stream_split'][i]=='train':counts.update(c)
    for (u,x,b),obs in d.items():
        p=obj['transfer'][-1 if x==START else b*width+x].copy()
        total=sum(obs.values())
        q=np.array([obs.get(y,0)/total for y in range(width)])
        n=sum(counts[u,x,b,y] for y in obs)
        # Raw count controls the evidence strength, while the estimate gives flows equal phase weight.
        mix=n/(n+16.)
        obj['observed'][u,x,b]=(1-mix)*p+mix*q
# Cache real hidden activations once; repeated passes update LoRA only.
records={}
with torch.inference_mode():
    for (s,f,ph),d in train.items():
        ctx=list(d); rows=list(dict.fromkeys((x,b) for u,x,b in ctx))
        bank={}
        for j in range(0,len(rows),CHUNK):
            rb=rows[j:j+CHUNK]
            tok=torch.tensor([[256,257+SCENES.index(s),SCHEMA[f][0],x] for x,b in rb],device='cuda')
            age=torch.tensor([b for x,b in rb],device='cuda')
            e=core.core.input(tok); e=torch.cat([e[:,:-1],e[:,-1:]+core.history(age)[:,None]],dim=1)
            o=core.core.backbone(input_ids=tok,inputs_embeds=e.transpose(0,1).contiguous().bfloat16(),use_cache=False,return_dict=True)
            h=o.last_hidden_state[-1].float()
            for key,v in zip(rb,h):bank[key]=v.cpu()
        prior=np.stack([runs[s,f]['observed'][key] for key in ctx])
        target=np.array([[c.get(y,0) for y in range(SCHEMA[f][1])] for c in d.values()],dtype=np.float32)
        target/=target.sum()
        records[s,f,ph]=(ctx,torch.stack([bank[x,b] for u,x,b in ctx]).cuda(),torch.tensor([u for u,x,b in ctx],device='cuda'),
                            torch.tensor(np.log(prior),device='cuda',dtype=torch.float32),torch.tensor(target,device='cuda'))
del core
# Clone cached arrays outside inference_mode so autograd can save LoRA inputs.
records={k:(v[0],*(a.clone() for a in v[1:])) for k,v in records.items()}
class Head(nn.Module):
    def __init__(self,hidden):
        super().__init__();self.A=nn.Linear(hidden,8,bias=False);self.B=nn.Linear(8,256,bias=False)
        self.context=nn.Embedding(257,8); nn.init.zeros_(self.context.weight);nn.init.zeros_(self.B.weight)
    def forward(self,h,u,prior):
        latent=self.A(h)*(1+self.context(u).tanh())
        return (prior+self.B(latent)[:,:prior.shape[1]]).log_softmax(-1)
net=Head(next(iter(records.values()))[1].shape[1]).cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.001)
history=[];audit=[]
for step in range(80):
    opt.zero_grad(set_to_none=True)
    group_losses=defaultdict(list)
    for (s,f,ph),(ctx,h,u,p,y) in records.items():
        lp=net(h,u,p); loss=-(lp*y).sum()
        group_losses[s].append(loss)
    objectives=[torch.stack(group_losses[s]).mean() for s in SCENES]
    if step==0:
        for s,v in zip(SCENES,objectives):
            g=torch.autograd.grad(v,net.B.weight,retain_graph=True)[0].norm().item()
            assert g>0;audit.append(dict(scene=s,shared_output_lora_B_gradient=g))
    loss=torch.stack(objectives).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
    if step in (0,39,79):history.append([step+1,float(loss.detach())])
with torch.no_grad():
    for (s,f,ph),(contexts,h,u,prior,target) in records.items():
        obj=runs[s,f]; obj.setdefault('lora',{})
        lp=net(h,u,prior).double().softmax(-1).cpu().numpy()
        for k,row in zip(contexts,lp):obj['lora'][k]=row
torch.save(dict(base_sha256=expected,rank=8,weights=net.cpu().state_dict(),vocab={k:sorted(v) for k,v in vocab.items()}),dest/'target_lora.pt')
with (dest/'components.pkl').open('wb') as fp:pickle.dump(runs,fp)
(dest/'fit.json').write_text(json.dumps(dict(base_sha256=expected,steps=80,loss=history,gradient_audit=audit,
    independent_flows={str(k):sum(v.values()) for k,v in firsts.items()},vocab={k:sorted(v) for k,v in vocab.items()}),indent=2))
