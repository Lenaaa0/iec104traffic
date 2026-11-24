"""Paired held-out teacher-forced negative log likelihood and free generation."""
import json
from collections import Counter
import random
from pathlib import Path

import torch
from iec104_generation.trafficllm_backend import ChatGLM2Backend
from .schema import compact, prompt, valid
from .generate import ROOT, OUT

@torch.inference_mode()
def score(backend, question, answer):
    model,tok=backend._model,backend._tokenizer
    context=model.build_inputs(tok,question,history=[])["input_ids"]
    target=tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]
    labels=torch.tensor(target,device=context.device)[None,:]
    ids=torch.cat([context,labels],dim=1)
    logits=model(input_ids=ids,use_cache=False).logits[0,context.shape[1]-1:-1].float()
    return torch.nn.functional.cross_entropy(logits,labels[0],reduction="sum").item(),len(target)

def main():
    b=ChatGLM2Backend(str(ROOT/"models/chatglm2/chatglm2-6b"),str(OUT/"unified_prefix"),
                      dtype="float16",max_new_tokens=200)
    b._load()
    records=[json.loads(s) for s in (OUT/"data/test.jsonl").read_text().splitlines()]
    records=[r for r in records if len(r.get("history",[]))==4 and len(set(map(compact,r["history"])))>1]
    rng=random.Random(927)
    rng.shuffle(records)
    stats=Counter()
    details=[]
    for r in records[:48]:
        history=r["history"]
        shuffled=history.copy()
        while shuffled==history:rng.shuffle(shuffled)
        scores={}
        for k,h in [("ordered",history),("shuffled",shuffled),("empty",[])]:
            loss,n=score(b,prompt(r["header"],h),r["output"])
            stats[k]+=loss
            scores[k]=loss/n
        stats["tokens"]+=n
        details.append(dict(stream=r["stream"],scores=scores))
    for r in records[:12]:
        raw=b.generate(r["instruction"])
        try:
            block=json.loads(raw)
            ok=isinstance(block,list) and len(block)==2 and all(valid(row) for row in block)
        except ValueError:
            ok=False
        stats["valid"]+=int(ok)
        if ok:
            target=json.loads(r["output"])
            stats["frame_match"]+=sum(x[2]==y[2] for x,y in zip(block,target))
    summary=dict(windows=len(details),streams=len(set(x['stream'] for x in details)),target_tokens=int(stats["tokens"]),
                 nll={k:stats[k]/stats["tokens"] for k in ("ordered","shuffled","empty")},
                 valid_greedy_pairs=int(stats["valid"]),greedy_pairs=min(12,len(records)),
                 frame_matches=int(stats["frame_match"]),evaluated_frames=2*min(12,len(records)))
    (OUT/"heldout.json").write_text(json.dumps(dict(summary=summary,details=details),indent=2))
    print(summary)
if __name__=="__main__":
    main()
