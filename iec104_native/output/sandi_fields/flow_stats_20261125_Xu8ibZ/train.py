import sys
import numpy as np
import torch
from torch import nn
from common import *
from metrics import *

sys.path[:0]=[str(PHASE),str(JOINT)]
from train_phase import PhaseModel
from joint_fields import INIT,load

class SummaryModel(nn.Module):
    def __init__(self,bank):
        super().__init__()
        self.phase=PhaseModel(load(INIT))
        ck=torch.load(PHASE/'phase.pt',map_location='cpu',weights_only=True)
        expected={k for k,p in self.phase.named_parameters() if p.requires_grad}
        assert expected==set(ck['weights'])
        self.phase.load_state_dict(ck['weights'],strict=False)
        self.phase.requires_grad_(False)
        for k,p in self.phase.named_parameters():
            if 'lora_' in k: p.requires_grad_(True)
        self.head=nn.Linear(self.phase.core.input.embedding_dim,len(bank),device='cuda')
        nn.init.normal_(self.head.weight,std=.002)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('mask',torch.tensor([[r['scene']==s for r in bank] for s in SCENES],device='cuda'))
    def forward(self):
        core=self.phase.core
        tokens=torch.tensor([[256,257+i] for i in range(len(SCENES))],device='cuda')
        emb=core.input(tokens).transpose(0,1).contiguous().bfloat16()
        h=core.backbone(input_ids=tokens,inputs_embeds=emb,use_cache=False,return_dict=True).last_hidden_state[-1].float()
        return self.head(nn.functional.layer_norm(h,(h.shape[-1],))).masked_fill(~self.mask,-1e6)

def run():
    cfg=read(OUT/'protocol.json')
    assert sha(PHASE/'phase.pt')==cfg['parent'] and sha(JOINT/'manifest.json')==cfg['manifest']
    torch.manual_seed(cfg['train_seed'])
    tr=read(OUT/'train.json'); val=read(OUT/'validation.json')
    bank,counts=prototype_bank(tr)
    model=SummaryModel(bank).eval()
    targets=model.mask*torch.tensor(counts,device='cuda')
    targets=targets/targets.sum(1,keepdim=True)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    probe_name=next(k for k in reversed(params) if 'lora_B' in k)
    probe=params[probe_name];initial=probe.detach().float().clone()
    opt=torch.optim.AdamW([dict(params=[p for k,p in params.items() if 'lora_' in k],lr=5e-5),
                           dict(params=model.head.parameters(),lr=.00045)],weight_decay=0.)
    ref={s:population(scene_rows(val,s)) for s in SCENES}
    scales={s:distances(population(scene_rows(tr,s)),ref[s]) for s in SCENES}
    assert all(all(v is not None for v in scales[s].values()) for s in SCENES)
    save('validation_limits.json',scales)
    log=[];best=float('inf')
    for epoch in range(1,cfg['epochs']+1):
        opt.zero_grad(set_to_none=True)
        losses=-(targets*model().log_softmax(-1)).sum(-1)
        if epoch==1:
            audit=[]
            for i,s in enumerate(SCENES):
                grad=torch.autograd.grad(losses[i],probe,retain_graph=True)[0].float().norm().item()
                assert np.isfinite(grad) and grad>0
                rr=scene_rows(tr,s)
                audit.append(dict(scene=s,flows=len(rr),target_count=len(rr),asdus=sum(r['n'] for r in rr),
                      full_windows=sum(r['w'] for r in rr),weight=.5,parameter=probe_name,gradient_norm=grad))
            save('gradient_audit.json',audit)
        losses.mean().backward()
        nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        if epoch not in cfg['candidate_epochs']:continue
        with torch.no_grad(): probs=model().softmax(-1).cpu().double().numpy()
        probabilities={s:probs[i, [r['scene']==s for r in bank]].tolist() for i,s in enumerate(SCENES)}
        scores={s:distances(population(scene_rows(bank,s),probabilities[s]),ref[s]) for s in SCENES}
        score=max(v/(1+scales[s][k]) for s in SCENES for k,v in scores[s].items())
        log.append(dict(epoch=epoch,validation=scores,score=score))
        save('training.json',log)
        if score<best:
            best=score
            delta=float((probe.detach().float()-initial).norm())
            assert delta>0
            path=OUT/'summary.pt'
            torch.save(dict(state={k:p.detach().cpu() for k,p in params.items()},parent=cfg['parent'],epoch=epoch),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            save('selected.json',dict(epoch=epoch,probabilities=probabilities,bank=bank,
                backbone_delta_l2=delta,parameter=probe_name,weights_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json')))
        print('epoch',epoch,'validation',score,flush=True)
    ck=torch.load(OUT/'summary.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['state'],strict=False)
    selected=read(OUT/'selected.json')
    with torch.no_grad(): checked=model().softmax(-1).cpu().numpy()
    for i,s in enumerate(SCENES):
        np.testing.assert_allclose(checked[i,[r['scene']==s for r in bank]],selected['probabilities'][s],atol=1e-7)
    save('weights_locked.json',dict(selected_epoch=ck['epoch'],sha256=sha(OUT/'summary.pt'),same_probabilities_after_reload=True))
if __name__=='__main__':run()
