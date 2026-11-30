import csv
import pickle
import sys
from collections import Counter
import numpy as np
from common import *
sys.path.insert(0,str(EVENT))
from acceptance import norm,tv,mix
from flow_model import CountModel
from couple import ConditionalHeaders

def main():
    ref=pickle.loads((EVENT/'reference.pkl').read_bytes())['site_normal']
    counts=CountModel(REFINE/'selected_fields.npz',read(EVENT/'flow_selected.json')['offsets'])
    headers=ConditionalHeaders(ref['train'])
    with (EVENT/'coupling_by_stream.csv').open() as fp:prior=list(csv.DictReader(fp))
    with (EVENT/'event_by_stream.csv').open() as fp:
        old={ (r['split'],r['stream']):r for r in csv.DictReader(fp) if r['scene']=='site_normal' and r['arm']=='independent'}
    results={}
    for part in ('validation','test'):
        records=[]
        for rec in prior:
            if rec['split']!=part:continue
            i=rec['stream'];f=ref[part][i];n=f['n'];truth=norm(f['header'])
            numtruth=Counter()
            for t,p in truth.items():numtruth[t[1]]+=p
            parent=old[part,i]
            rate=float(parent['real_switch_rate'])
            values=[]
            for rep in range(64 if part=='validation' else 32):
                seed=f'event-2026/{part}/site_normal/{i}/{rep}'
                nums=counts.draw(n,seed+'/numix')
                seq=headers.draw(nums,seed+'/conditional-header')
                assert np.array_equal(nums,[t[1] for t in seq])
                err=abs(np.mean(np.diff(nums)!=0)-rate)
                values.append((tv(norm(Counter(seq)),truth),tv(norm(Counter(nums)),numtruth),err))
            current=np.mean(values,axis=0)
            before=np.array([float(rec['joint_tv']),float(rec['numix_tv']),float(parent['switch_mae'])])
            records.append([int(i),*current.tolist(),*before.tolist()])
        a=np.array(records)
        results[part]=dict(flows=len(a),metrics=['header_joint_tv','numix_tv','numix_switch_mae'],
            previous=a[:,4:].mean(0).tolist(),current=a[:,1:4].mean(0).tolist(),
            max_abs_difference=float(abs(a[:,1:4]-a[:,4:]).max()),tolerance=1e-9,
            passed=bool(np.allclose(a[:,1:4],a[:,4:],atol=1e-9,rtol=0)))
    save('normal_conditional_regression.json',results)
    # Independent lengths from already saved model draws. Score against the equally weighted held-out header mix.
    realhist=mix(r['header'] for r in ref['test'].values())
    baseline=mix(r['header'] for r in ref['train'].values())
    draws=read(OUT/'predicted_summaries.json')
    values=[]
    for seed in SEEDS:
        h=[]
        for r in draws:
            if r['scene']!='site_normal' or r['seed']!=seed or r['draw']>=16 or r['n']==0:continue
            key=f'autonomous-normal/{seed}/{r["draw"]}'
            nums=counts.draw(r['n'],key+'/numix')
            h.append(Counter(headers.draw(nums,key+'/conditional-header')))
        values.append(dict(seed=seed,positive_draws=len(h),joint_tv=tv(mix(h),realhist) if h else None))
    save('normal_autonomous_headers.json',dict(per_seed=values,median_joint_tv=float(np.median([x['joint_tv'] for x in values if x['joint_tv'] is not None])),
         train_to_test_tv=tv(baseline,realhist),validation_limit=read(EVENT/'event_protocol.json')['limits']['site_normal']['headers']))
if __name__=='__main__': main()
