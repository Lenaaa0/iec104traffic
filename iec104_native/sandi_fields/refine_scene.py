"""Conservative mixed-scene refinement; keep original temporal tests untouched.

New flood training adds only the old validation's supported Type1 connection(s).
The old shared trainer's last two train flows remain validation. Never consumes
original flood test, or normal validation/test, as optimization examples.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import io
from pathlib import Path
import pickle
import random
import time
import torch
from torch.nn.functional import cross_entropy
from .events import runs
from .model import load
from .training_windows import training_windows
from .gap_codec import build_profiles


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_flood(source,dest):
    layouts,groups,stats=pickle.load(gzip.open(source,'rb'))
    extra=[row for row in groups[1] if any(r is not None and any(f[0]=='I' and f[1]==1 for f in layouts[r[0]][1]) for r in row[2])]
    train=groups[0][:-2]+extra;val=groups[0][-2:];test=groups[2]
    assert not ({r[0] for r in train}&{r[0] for r in val+test})
    dest.parent.mkdir(parents=True,exist_ok=True)
    buffer=io.BytesIO()
    with gzip.GzipFile(filename=str(dest),fileobj=buffer,mode='wb',mtime=0) as f:
        pickle.dump((layouts,[train,val,test],stats),f,protocol=4)
    payload=buffer.getvalue()
    if dest.exists() and dest.read_bytes()!=payload:
        raise ValueError('Catalog path already contains a different dataset; choose a new --catalog path')
    if not dest.exists():
        pending=dest.with_suffix('.pending');pending.write_bytes(payload);pending.replace(dest)
    info=dict(source=str(source),source_sha256=sha(source),catalog=str(dest),catalog_sha256=sha(dest),
              train_ids=[r[0] for r in train],validation_ids=[r[0] for r in val],test_ids=[r[0] for r in test],
              promoted_validation_ids=[r[0] for r in extra],note='previous validation reused as training; original temporal test untouched')
    dest.with_suffix('.split.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def loss_terms(model,tokens,chunk=192):
    # Keep long multi-object records. Bound GPU memory by scoring target chunks,
    # each with causal preceding context, rather than dropping long examples.
    total=len(tokens)-1
    for start in range(1,len(tokens),chunk):
        end=min(len(tokens),start+chunk);left=max(0,start-(512-chunk))
        if left<=2:left=0
        prefix=tokens[:2] if left else []
        x=torch.tensor([prefix+tokens[left:end-1]],device='cuda')
        y=torch.tensor(tokens[start:end],device='cuda')
        logits,_=model(x)
        begin=len(prefix)+start-left-1
        yield cross_entropy(logits[0,begin:begin+len(y)],y)*(len(y)/total)


@torch.inference_mode()
def evaluate(model,samples,chunk=192):
    model.eval();total=0;n=0
    for row in samples:
        total+=sum(cost.item() for cost in loss_terms(model,row,chunk=chunk))*(len(row)-1);n+=len(row)-1
    return total/n


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--init',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--normal',type=Path,default=Path('iec104_native/output/sandi2/sandi2.data.gz'))
    ap.add_argument('--flood',type=Path,default=Path('iec104_native/output/sandi_flood/flood.data.gz'))
    ap.add_argument('--catalog',type=Path,default=Path('iec104_native/output/sandi_flood/flood_shared_v2.data.gz'))
    ap.add_argument('--steps',type=int,default=200);ap.add_argument('--lr',type=float,default=5e-5)
    ap.add_argument('--seed',type=int,default=1208);ap.add_argument('--tokens',type=int,default=192,help='target chunk length, 1..510; long records are retained')
    args=ap.parse_args()
    if not 1<=args.tokens<=510:ap.error('--tokens must be in 1..510')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    info=prepare_flood(args.flood,args.catalog);rng=random.Random(args.seed);torch.manual_seed(args.seed)
    train=[];validation=[];sample_counts=[];validation_window_ids=[];gap_profiles={}
    for scene,path in enumerate((args.normal,args.catalog)):
        layouts,groups,_=pickle.load(gzip.open(path,'rb'))
        gap_profiles.update(build_profiles(layouts,groups[0],scene,max_records=8,holdout_tail=scene==1))
        # Sample connections first, then windows: one long flow must not dominate scene learning.
        pools=[];excluded_no_i=[];long_records=0;heldout=[];heldout_ids=[]
        for row in groups[0]:
            if not any(r is not None and any(f[0]=='I' for f in layouts[r[0]][1]) for r in row[2]):
                excluded_no_i.append(row[0]);continue
            pool=[w for w in training_windows(layouts,[row],scene,max_records=8,gap_profiles=gap_profiles) if len(w)>10]
            long_records+=sum(len(w)>args.tokens+2 for w in pool)
            if pool:
                if scene==1 and len(pool)>1:
                    cut=max(1,int(len(pool)*.8))
                    heldout.extend(pool[cut:]);heldout_ids.append(dict(stream=row[0],train_windows=cut,validation_window_range=[cut,len(pool)]))
                    pool=pool[:cut]
                pools.append(pool)
        val=[w for w in training_windows(layouts,groups[1],scene,max_records=8,gap_profiles=gap_profiles) if 10<len(w)]
        if scene==1:
            val=heldout
        validation.append(rng.sample(val,min(48,len(val))));train.append(pools)
        validation_window_ids.append(heldout_ids)
        sample_counts.append(dict(scene=scene,train_connections=len(pools),excluded_no_i=excluded_no_i,long_records_retained=long_records,train_windows=sum(map(len,pools)),validation_windows=len(validation[-1])))
    model=load(args.init,require_scene=True)
    model.backbone.encoder.gradient_checkpointing=True
    baseline=[evaluate(model,v,chunk=args.tokens) for v in validation]
    print('baseline',baseline,'counts',sample_counts,flush=True)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=args.lr)
    trace=[];best=sum(baseline)/2;selected=False;start=time.monotonic()
    for step in range(1,args.steps+1):
        model.train();opt.zero_grad(set_to_none=True);costs=[]
        for pools in train:
            row=rng.choice(rng.choices(pools,weights=[len(p) for p in pools],k=1)[0]);value=0.
            for cost in loss_terms(model,row,chunk=args.tokens):
                if not torch.isfinite(cost):raise FloatingPointError('nonfinite loss')
                (cost/2).backward();value+=cost.item()
            costs.append(value)
        torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
        if step%10==0:print('step',step,'loss',costs,'seconds',round(time.monotonic()-start,1),flush=True)
        if step%25==0 or step==args.steps:
            scores=[evaluate(model,v,chunk=args.tokens) for v in validation];average=sum(scores)/2
            accepted=average<best and scores[0]<=baseline[0]*1.05
            trace.append(dict(step=step,normal_nll=scores[0],flood_nll=scores[1],selected=accepted))
            print('validation',trace[-1],flush=True)
            if accepted:
                best=average;selected=True
                state=dict(weights=model.weights(),step=step,validation=average,seed=args.seed,representation='delta',scene_conditioned=True,
                           init=str(args.init),init_sha256=sha(args.init),refinement=info,validation_by_scene=scores,training_script_sha256=sha(__file__),
                           window_encoding="self_contained_numeric_history_v1",gap_profiles=gap_profiles,gap_encoding="training_quantile_128",
                           sampling_policy={"normal":{"temperature":1.,"gap_temperature":1.},"flood":{"temperature":1.,"gap_temperature":1.}},
                           validation_window_ids=validation_window_ids,
                           catalogs={'normal':{'path':str(args.normal),'sha256':sha(args.normal)},
                                     'flood':{'path':str(args.catalog),'sha256':sha(args.catalog)}})
                pending=args.out.with_suffix('.pending');torch.save(state,pending);pending.replace(args.out)
            args.out.with_suffix('.training.json').write_text(json.dumps(dict(baseline=baseline,samples=sample_counts,split=info,validation_window_ids=validation_window_ids,validation_scope='normal: original disjoint flows; flood: nonoverlapping tail windows of training flows, original temporal tests excluded',trace=trace,selected=selected),indent=2)+'\n')
    if not selected:raise RuntimeError('No candidate passed frozen validation gates; original scene.pt untouched')
    print('candidate',str(args.out),sha(args.out),flush=True)

if __name__=='__main__':main()
