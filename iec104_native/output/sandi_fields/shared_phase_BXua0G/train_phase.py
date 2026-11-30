"""Joint PEFT with separate, flow-balanced start and continuation objectives."""
import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

SCENES = ("site_normal", "lab_flood")
# Keep field identifiers of the parent checkpoint. No TypeID inputs or targets.
SCHEMA = {"direction":(200,2), "causetx":(202,64), "sq":(203,2), "numix":(204,128),
          "nega":(205,2), "test":(206,2), "siq":(207,256), "qds":(208,256),
          "float":(209,65), "normval":(210,65)}
START = 256
START_AGE = 6
BASE_SHA = "3158f989bdd17878f57790566abcd5741268942c3d8a4b79e53d010ddeb48c7c"
CHUNK = 48
EPOCHS = 20
SEED = 4013


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PhaseModel(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.history = nn.Embedding(7,core.input.embedding_dim,device="cuda")
        nn.init.zeros_(self.history.weight)
        self.stay_bias = nn.Parameter(torch.zeros(len(SCHEMA),6,device="cuda"))

    def forward(self, scene, field, contexts):
        field_id, width = SCHEMA[field]
        tokens = torch.tensor([[START,257+SCENES.index(scene),field_id,x] for x,b in contexts],device="cuda")
        ages = torch.tensor([b for x,b in contexts],device="cuda")
        emb = self.core.input(tokens)
        last = emb[:,-1:] + self.history(ages).unsqueeze(1)
        embeds = torch.cat([emb[:,:-1],last],dim=1).transpose(0,1).contiguous().bfloat16()
        out = self.core.backbone(input_ids=tokens,inputs_embeds=embeds,use_cache=False,return_dict=True)
        logits = self.core.output(out.last_hidden_state[-1].float())[:,:width]
        rows = torch.arange(len(contexts),device="cuda")
        stay = self.stay_bias[list(SCHEMA).index(field),ages.clamp(max=5)] * (ages!=START_AGE)
        offset = torch.zeros_like(logits)
        offset[rows,tokens[:,-1].clamp(max=width-1)] = stay
        return (logits + offset).log_softmax(-1)


def weighted_tables(data, manifest, split):
    targets = defaultdict(lambda:defaultdict(Counter))
    support = defaultdict(Counter)
    for scene in SCENES:
        for (stream,field),(cells,_) in data[scene].items():
            if manifest[scene]["stream_split"][stream] != split: continue
            assert field in SCHEMA
            sizes = Counter()
            for (x,b,y),n in cells.items(): sizes["first" if x==START else "within"] += n
            assert sizes["first"] == 1
            for phase,n in sizes.items():
                support[scene,field,phase].update(flows=1,values=n)
            for (x,b,y),n in cells.items():
                phase = "first" if x==START else "within"
                targets[scene,field,phase][x,b][y] += n/sizes[phase]
    result = {}
    for k,ctx in targets.items():
        scene,field,phase=k
        matrix = np.zeros((len(ctx),SCHEMA[field][1]),dtype=np.float32)
        for i,row in enumerate(ctx.values()):
            for y,v in row.items(): matrix[i,y]=v/support[k]["flows"]
        assert abs(matrix.sum()-1)<1e-5
        result[k] = (list(ctx), torch.tensor(matrix,device="cuda"))
    return result,support


def loss(model, key, table, scale=None):
    scene,field,phase=key
    contexts, targets = table
    total=torch.zeros((),device="cuda")
    for i in range(0,len(contexts),CHUNK):
        lp=model(scene,field,contexts[i:i+CHUNK])
        part=-(lp*targets[i:i+CHUNK]).sum()
        if scale is not None: (part*scale).backward()
        total+=part.detach()
    return float(total)


@torch.inference_mode()
def validate(model, valid, train):
    model.eval()
    groups=defaultdict(list)
    for k,table in valid.items():
        if k in train: groups[k[0]+"/"+k[2]].append(loss(model,k,table))
    return {k:float(np.mean(vals)) for k,vals in groups.items()}


def audit(model, train):
    name, probe=next((k,p) for k,p in reversed(list(model.named_parameters())) if "lora_B" in k)
    audit_rows=[]
    model.eval()
    for scene in SCENES:
        for phase in ("first","within"):
            model.zero_grad(set_to_none=True)
            k=(scene,"direction",phase)
            l=loss(model,k,train[k],1.)
            norm=probe.grad.detach().float().norm().item()
            assert math.isfinite(norm) and norm>0
            audit_rows.append(dict(scene=scene,field="direction",phase=phase,parameter=name,nll=l,gradient_l2=norm))
    model.zero_grad(set_to_none=True)
    return audit_rows


def weights(model):
    return {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}


def export(model, dest, active):
    model.eval()
    bank={}
    with torch.inference_mode():
        for scene, field in sorted(active):
            width=SCHEMA[field][1]
            contexts=[(x,b) for b in range(6) for x in range(width)]+[(START,START_AGE)]
            parts=[model(scene,field,contexts[i:i+CHUNK]).cpu().double().numpy()
                   for i in range(0,len(contexts),CHUNK)]
            arr=np.exp(np.concatenate(parts)); arr/=arr.sum(1,keepdims=True)
            bank[scene+"_"+field]=arr
    np.savez_compressed(dest,**bank)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("previous",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    previous,dest=args.previous,args.out
    sys.path.insert(0,str(previous))
    from joint_fields import load, INIT, log_probs
    parent=previous/"joint.pt"
    assert digest(parent)==BASE_SHA
    options=dict(parent=BASE_SHA,epochs=EPOCHS,seed=SEED,lr=0.000035,fields=SCHEMA,
        phase_weight=.5,within_history="previous observed field value and current run-length bins 1,2-3,4-7,8-15,16-31,32+",
        objective="Field step sums per-scene/per-phase CE with equal weights. Flows equally weighted within a scene, field and phase.",
        selection="Minimize worst relative validation NLL across scene x phase among epochs 1,2,...,20. Reference epoch 0. Validation and primary test include fields with train support in that scene; other cases reported separately.",
        acceptance="Report first and within NLL separately; require both lower per scene for phase prediction improvement. For autonomous change evaluation require mean absolute switch-rate error and binned run-length TV both lower per scene. Compare common flows, lengths and random seeds; 32 draws per field-flow.",
        manifest_sha256=digest(previous/"manifest.json"),history_sha256=digest(dest/"history.pkl"))
    save(dest/"protocol.json",options)
    manifest=json.loads((previous/"manifest.json").read_text())
    with (dest/"history.pkl").open("rb") as fp: data=pickle.load(fp)
    train,support=weighted_tables(data,manifest,"train")
    valid,_=weighted_tables(data,manifest,"validation")
    save(dest/"train_support.json",[dict(scene=s,field=f,phase=p,**c) for (s,f,p),c in support.items()])
    torch.manual_seed(SEED)
    core=load(INIT)
    parent_state=torch.load(parent,map_location="cpu",weights_only=True)["field_chain_weights"]
    core.load_state_dict(parent_state,strict=False)
    model=PhaseModel(core)
    model.eval()
    # Check identical logits at initialization for both phases and all train fields.
    with torch.inference_mode():
        for scene,field,phase in train:
            ctx=[(START,START_AGE)] if phase=="first" else [(0,0),(1,4)]
            reference=log_probs(core,scene,field,[x for x,b in ctx])
            assert torch.allclose(model(scene,field,ctx),reference,rtol=1e-5,atol=1e-5)
    baseline=validate(model,valid,train)
    save(dest/"gradient_audit.json",audit(model,train))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=options["lr"])
    log=[dict(epoch=0,validation=baseline,score=1.)]
    best=float("inf"); rng=random.Random(SEED)
    for epoch in range(1,EPOCHS+1):
        model.train()
        fields=list(SCHEMA); rng.shuffle(fields)
        for f in fields:
            keys=[k for k in train if k[1]==f]
            optimizer.zero_grad(set_to_none=True)
            for k in keys: loss(model,k,train[k],1/len(keys))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1,error_if_nonfinite=True)
            optimizer.step()
        val=validate(model,valid,train)
        score=max(val[k]/baseline[k] for k in val)
        log.append(dict(epoch=epoch,validation=val,score=score))
        save(dest/"validation.json",log)
        if score<best:
            best=score
            tmp=dest/"phase.pt.partial"
            torch.save(dict(weights=weights(model),epoch=epoch,score=score,parent=BASE_SHA,fields=SCHEMA),tmp)
            tmp.replace(dest/"phase.pt")
        print(epoch,score,val,flush=True)
    checkpoint=torch.load(dest/"phase.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(checkpoint["weights"],strict=False)
    delta={}
    for name,w in checkpoint["weights"].items():
        if "lora_" in name:
            delta[name]=(w.float()-parent_state[name.removeprefix("core.")].float()).norm().item()
    assert all(n>0 for n in delta.values())
    save(dest/"checkpoint.json",dict(epoch=checkpoint["epoch"],sha256=digest(dest/"phase.pt"),parent=BASE_SHA,
         validation_worst_ratio=best,lora_difference_l2=delta))
    # All supported labels regardless of which fields exist in test.
    export(model,dest/"candidate_probs.npz",[(s,f) for s in SCENES for f in SCHEMA])
    print("fit and export complete",flush=True)


if __name__=="__main__": main()
