"""Frozen current-model benchmark: protocol/task, fidelity, utility and controls."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
import scipy,sklearn,scapy

from iec104_native.evaluation.quality import evaluate_quality
from iec104_native.evaluation.fidelity import (window_rows,discriminator,distribution_report,point_report,copying_report,utility_report)
from iec104_native.scripts.eval_similarity import cache_runs,generated_runs,dcr


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--captures',type=Path,default=Path('reports/generation_quality_fix_2026-12-08/after'))
    ap.add_argument('--permutations',type=int,default=99);ap.add_argument('--bootstrap',type=int,default=300)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    model=Path('iec104_native/output/sandi_fields/scene.pt');model_hash=sha(model)
    before_source=Path('reports/generation_quality_fix_2026-12-08')
    tshark=str(Path(os.environ.get('PYTHONUSERBASE',''))/'opt/tshark/usr/bin/tshark')
    if not Path(tshark).exists():tshark=None
    paths=sorted(args.captures.glob('*.pcap'))+[before_source/'cli-normal.pcap',before_source/'cli-flood.pcap']
    expected={**{f'normal-{s}':{'packets':500,'flows':1} for s in (927,928,929)},
              **{f'flood-{s}':{'packets':128,'flows':1} for s in (927,928,929)},
              **{f'normal-station-{s}':{'packets':40,'flows':1} for s in (1,3,5)},
              'rate-35':{'packets':35,'flows':1,'rate_pps':17.5,'nominal_duration_s':2},
              'rate-64':{'packets':64,'flows':1,'rate_pps':3000},
              'cli-normal':{'packets':32,'flows':1},'cli-flood':{'packets':12,'flows':1,'rate_pps':3000}}
    manifest=dict(generator_sha256=model_hash,inputs={str(p):sha(p) for p in paths},expectations=expected,
                  versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,scapy=scapy.__version__),
                  evaluation_source_sha256={str(p):sha(p) for p in Path('iec104_native/evaluation').glob('*.py')},
                  primary_window=32,sensitivity_windows=[16,64],random_seeds=[1128,1129,1130],bootstrap=args.bootstrap,permutations=args.permutations,
                  limits=['real references have been seen during engineering; not a new blind test','normal/flood capture labels do not prove attack effects','12 semantic types, 8-type fidelity cache adapter','only 3 primary generated connections per scene and 2 real flood test connections'])
    (args.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    reports=[]
    for p in paths:
        r=evaluate_quality(p,expected[p.stem],capture_mode='synthetic',tshark=tshark)
        (args.out/(p.stem+'.quality.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
        s=r['protocol'];reports.append(dict(file=str(p),semantic=s['semantic'],interaction=s['interaction'],coverage=s['coverage'],
            flow_macro=s['flow_macro_semantic_percent'],rule_exercise=s['rule_exercise_percent'],wire=s['transport_integrity']['summary'],
            task=r['task'],business=r['business'],independent=r['independent_decoder'],acceptance=s['acceptance']))
        print('CAPTURE',p.stem,s['semantic']['rate_percent'],r['independent_decoder']['status'],flush=True)
    (args.out/'capture_summary.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    normal_cache='iec104_native/output/sandi2/sandi2.data.gz';flood_cache='iec104_native/output/sandi_flood/flood.data.gz'
    actual_flood_train='iec104_native/output/sandi_flood/flood_shared_v2.data.gz'
    real_n,nmeta=cache_runs(normal_cache,2);train_n,ntmeta=cache_runs(normal_cache,0)
    # Reference station matches the primary normal generated station; avoid mixing sites.
    import gzip,pickle
    _,ng,_=pickle.load(gzip.open(normal_cache,'rb'));nids={f'real:{sid}' for sid,ep,_ in ng[0] if ep[-1]==6}
    train_n=[x for x in train_n if x[0] in nids]
    ntmeta['selected_station']=6;ntmeta['selected_connection_ids']=sorted(nids)
    real_f,fmeta=cache_runs(flood_cache,2,True);train_f,ftmeta=cache_runs(actual_flood_train,0,True)
    assert not set(ntmeta['connection_ids'])&set(nmeta['connection_ids'])
    assert not set(ftmeta['connection_ids'])&set(fmeta['connection_ids'])
    syn_n,ns=generated_runs([args.captures/f'normal-{s}.pcap' for s in (927,928,929)])
    syn_f,fs=generated_runs([args.captures/f'flood-{s}.pcap' for s in (927,928,929)],True)
    result=dict(reference=dict(normal_test=nmeta,normal_train=ntmeta,flood_test=fmeta,flood_train=ftmeta,generated_normal=ns,generated_flood=fs),scenes={})
    for scene,real,syn,train in [('normal',real_n,syn_n,train_n),('flood',real_f,syn_f,train_f)]:
        print('FIDELITY',scene,'begin',flush=True)
        stats=distribution_report(real,syn,args.bootstrap)
        analysis=dict(distributions=stats,points=point_report(train,real,syn),copying=copying_report(train,real,syn),discriminators={})
        for width in (32,16,64):
            rw,sw=window_rows(real,width),window_rows(syn,width)
            (args.out/f'{scene}_windows_{width}.json').write_text(json.dumps(dict(real=rw,synthetic=sw),ensure_ascii=False,allow_nan=False))
            analysis['discriminators'][str(width)]=discriminator(rw,sw,args.permutations if width==32 else 0,controls=width==32)
            d=analysis['discriminators'][str(width)];print('DISCRIMINATOR',scene,width,d.get('models',{}).get('rf',{}).get('score'),flush=True)
        analysis['dcr']=dcr(train=window_rows(train),real=window_rows(real),syn=window_rows(syn))
        result['scenes'][scene]=analysis
        (args.out/'fidelity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    result['utility']=utility_report(train_n,train_f,real_n,real_f,syn_n,syn_f)
    result['elapsed_s']=time.monotonic()-start
    (args.out/'fidelity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    assert sha(model)==model_hash
    assert all(sha(p)==h for p,h in manifest['inputs'].items())
    print('COMPLETE',round(result['elapsed_s'],1),'seconds; generator and PCAP hashes unchanged',flush=True)

if __name__=='__main__':main()
