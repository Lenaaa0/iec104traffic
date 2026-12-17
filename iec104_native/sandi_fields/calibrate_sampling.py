"""Calibrate quantile-gap temperature against the train-only stored time CDF.

Only changes sampling metadata. Neural weights and the fixed evaluation sets stay
unchanged. A small log-temperature penalty avoids gratuitous flattening.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp
import torch
from .model import load
from iec104_native.shared_scene import generate_full
from iec104_native.sandi_peft.wire import from_wire
from iec104_native.evaluation.semantic import evaluate_pcap


def main():
    p=argparse.ArgumentParser();p.add_argument('--adapter',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--packets',type=int,default=128)
    p.add_argument('--seed',type=int,default=1308);args=p.parse_args();args.directory.mkdir(parents=True,exist_ok=True)
    model=load(args.adapter,require_scene=True)
    if not model.gap_profiles:raise ValueError('Quantile-encoded checkpoint required')
    policy={};reports=[]
    for scene,station in [('normal',6),('flood',5)]:
        bounds=model.gap_profiles[f'{int(scene=="flood")}:{station}']
        reference=np.rint(np.interp((np.arange(4096)+.5)/4096,np.linspace(0,1,129),bounds))
        candidates=[]
        for temperature in (1.,2.,4.):
            path=args.directory/f'{scene}-gapT{temperature}.pcap'
            report=generate_full(scene,out=path,packets=args.packets,seed=args.seed,station=station,
                                 temperature=1.,gap_temperature=temperature,single_object=scene=='flood',model=model)
            semantic=evaluate_pcap(path)
            if semantic['errors'] or not semantic['acceptance']['semantic_over_90']:raise RuntimeError('Calibration semantic gate')
            gaps=np.array([row[1] for seq in from_wire(path) for row in seq[1:]])
            ks=float(ks_2samp(reference,gaps).statistic)
            entry=dict(scene=scene,station=station,gap_temperature=temperature,ks_vs_training_cdf=ks,
                       objective=ks+.02*math.log2(temperature),statistics=report['validation']['statistics'],
                       capture=str(path),capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            candidates.append(entry);reports.append(entry);print(entry,flush=True)
        winner=min(candidates,key=lambda x:x['objective'])
        policy[scene]=dict(temperature=1.,gap_temperature=winner['gap_temperature'])
    state=torch.load(args.adapter,map_location='cpu',weights_only=True)
    state['sampling_policy']=policy
    state['sampling_calibration']=dict(parent_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest(),seed=args.seed,
        packets=args.packets,criterion='KS vs stored TRAIN optimization-side time CDF + 0.02*log2(T)',
        choices=[1.,2.,4.],scope='normal station6/flood station5; no original temporal test used')
    args.out.parent.mkdir(parents=True,exist_ok=True);pending=args.out.with_suffix('.pending');torch.save(state,pending);pending.replace(args.out)
    result=dict(policy=policy,probes=reports,metadata=state['sampling_calibration'],checkpoint=str(args.out),sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())
    (args.directory/'calibration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('SELECTED',json.dumps(result['policy']),result['sha256'],flush=True)

if __name__=='__main__':main()
