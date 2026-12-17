"""Fit a normal-only scene adapter from the frozen parent, with a sealed test split."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import random
import time

import torch
from iec104_native.shared_scene import DEFAULT_ADAPTER
from iec104_native.sandi_fields.model import load
from iec104_native.sandi_fields.refine_scene import evaluate, loss_terms
from iec104_native.sandi_fields.training_windows import training_windows
from iec104_native.evaluation.semantic import file_sha256 as sha


def blocks(layouts, flows, profiles):
    out = []
    for flow in flows:
        if flow[1][-1] != 6:
            continue
        for i,w in enumerate(training_windows(layouts,[flow],0,max_records=8,gap_profiles=profiles)):
            if len(w)>10:
                out.append((str(flow[0]),i,w))
    return out


def update_count(old, now):
    result = {}
    for k, old_value in old.items():
        family = 'lora' if '.lora_' in k else 'embedding' if k.startswith('input.') else 'projection'
        result[family] = result.get(family,0) + int((old_value!=now[k]).sum())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=360)
    parser.add_argument('--seed',type=int,default=48210)
    args=parser.parse_args()
    out=args.out.resolve()
    if out.exists() or out==DEFAULT_ADAPTER.resolve() or args.steps<1:
        parser.error('Choose a new output path and a positive step count')
    out.parent.mkdir(parents=True,exist_ok=True)
    parent=sha(DEFAULT_ADAPTER)
    base=torch.load(DEFAULT_ADAPTER,map_location='cpu',weights_only=True)
    catalog=base['catalogs']['normal']
    path=Path(catalog['path'])
    assert sha(path)==catalog['sha256'] and base['representation']=='delta'
    training_seed=args.seed
    rng=random.Random(training_seed)
    torch.manual_seed(training_seed)
    with gzip.open(path,'rb') as f:
        layouts,groups,_=pickle.load(f)
    ids=[{str(s) for s,ep,_ in g if ep[-1]==6} for g in groups]
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
    train=blocks(layouts,groups[0],base['gap_profiles'])
    validation=blocks(layouts,groups[1],base['gap_profiles'])
    # Disjoint validation connections, including both quiet and varying sessions.
    by_connection=sorted({s for s,_,w in validation},key=int)
    selection=set(by_connection[::2])
    def subset(use):
        rows=[]
        for s in by_connection:
            if (s in selection)==use:
                pool=[w for x,i,w in validation if x==s]
                rows.extend(rng.sample(pool,min(14,len(pool))))
        return rows
    dev,check=subset(True),subset(False)
    model=load(DEFAULT_ADAPTER,require_scene=True)
    assert model.checkpoint['sha256']==parent
    model.backbone.encoder.gradient_checkpointing=True
    params=[p for p in model.parameters() if p.requires_grad]
    names=[k for k,p in model.named_parameters() if p.requires_grad]
    assert set(names)==set(base['weights']) and all('.lora_' in k or k.startswith(('input.','output.')) for k in names)
    report=dict(parent_sha256=parent,scope='normal station 6 only, optimizer never sees validation or test rows',
        seed=args.seed,steps=args.steps,lr=3e-5,train_connections=len(ids[0]),train_windows=len(train),
        dev_streams=sorted(selection),audit_streams=sorted(set(by_connection)-selection),
        dev_windows=len(dev),audit_windows=len(check),trainable_count=sum(p.numel() for p in params),
        trainable_names=names,training_script=sha(__file__),catalog_sha256=sha(path),trace=[])
    dev0=evaluate(model,dev)
    audit0=evaluate(model,check)
    report.update(baseline_dev=dev0,baseline_audit=audit0)
    print('baseline',dev0,audit0,'windows',len(train),len(dev),len(check),flush=True)
    optimizer=torch.optim.AdamW(params,lr=3e-5,weight_decay=.01)
    best=dev0
    start=time.monotonic()
    for step in range(1,args.steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _,_,window=rng.choice(train)
        for loss in loss_terms(model,window):
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        if step%60==0 or step==args.steps:
            score=evaluate(model,dev)
            report['trace'].append(dict(step=step,nll=score,seconds=round(time.monotonic()-start,2)))
            if score<best:
                best=score
                weights=model.weights()
                # The model architecture is unchanged. This is a separate normal-only checkpoint.
                state={k:base[k] for k in ('scene_conditioned','representation','gap_profiles','gap_encoding','catalogs','sampling_policy')}
                state.update(weights=weights,scope='normal_only',step=step,validation=score,init_sha256=parent,
                             seed=training_seed,training_script_sha256=sha(__file__))
                pending=out.with_suffix('.pending')
                torch.save(state,pending)
                pending.replace(out)
            print('selection',report['trace'][-1],flush=True)
    report['selected']=out.is_file()
    if out.is_file():
        saved=torch.load(out,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['weights'],strict=False)
        audit=evaluate(model,check)
        report.update(selected_step=saved['step'],dev_nll=best,audit_nll=audit,
                      changed_parameters=update_count(base['weights'],saved['weights']),
                      candidate_sha256=sha(out),audit_improved=audit<audit0)
    assert sha(DEFAULT_ADAPTER)==parent and sha(path)==catalog['sha256']
    out.with_suffix('.training.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('done',report.get('dev_nll'),report.get('audit_nll'),report.get('changed_parameters'),flush=True)


if __name__=='__main__':
    main()
