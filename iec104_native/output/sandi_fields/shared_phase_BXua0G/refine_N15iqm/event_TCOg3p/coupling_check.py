"""Frozen pre-test comparison for a post-diagnostic normal header candidate."""
import csv,hashlib,json,pickle,sys
from collections import Counter
from pathlib import Path
import numpy as np
from flow_model import CountModel
from couple import ConditionalHeaders
from acceptance import tv,norm
base,dest=map(Path,sys.argv[1:])
raw=pickle.loads((dest/'reference.pkl').read_bytes())['site_normal']
ref=list(csv.DictReader((dest/'event_by_stream.csv').open()))
normal=ConditionalHeaders(raw['train']); chosen=json.loads((dest/'flow_selected.json').read_text())
model=CountModel(base/'selected_fields.npz',chosen['offsets'])
def save(n,v):(dest/n).write_text(json.dumps(v,indent=2))
save('coupling_protocol.json',dict(context='Follow-up designed after diagnostic comparisons on the previously examined test. No changes to the numix flow kernel. Normal training tuples only.',
    validation_gate='Strictly reduce mean joint TV on validation, and preserve the complete numix trace for every matched flow and seed. Test is a reuse; do not claim a new blind test.',
    event_gate='Same predefined train-only joint-histogram benchmark with supplied event lengths. Other fields receive separate marginal regression measurements.'))
rows=[];answers={}
def evaluate(split):
    byfield={}; pool=[]
    for r in ref:
        if (r['scene'],r['split'],r['arm'])!=('site_normal',split,'independent'):continue
        i=r['stream'];n=int(r['n'])
        real=norm(raw[split][i]['header']); results=[]
        for rep in range(64 if split=='validation' else 32):
            seed=f'event-2026/{split}/site_normal/{i}/{rep}'
            nums=model.draw(n,seed+'/numix')
            seq=normal.draw(nums,seed+'/conditional-header')
            assert np.array_equal(nums,[tpl[1] for tpl in seq])
            pred=norm(Counter(seq));obj={'joint_tv':tv(real,pred)}
            for j,f in enumerate(('causetx','numix','sq','nega','test')):
                a,b=Counter(),Counter()
                for k,p in real.items():a[k[j]]+=p
                for k,p in pred.items():b[k[j]]+=p
                obj[f+'_tv']=tv(a,b)
            train_support=normal.kernels[None][0]
            obj['outside_train']=sum(p for tpl,p in pred.items() if tpl not in train_support)
            results.append(obj)
        mean={k:float(np.mean([row[k] for row in results])) for k in results[0]}
        assert abs(mean['numix_tv']-float(r['numix_tv']))<1e-10
        row=dict(split=split,stream=i,n=n,parent_tv=float(r['joint_tv']),train_benchmark=float(r['train_reference_tv']),**mean)
        rows.append(row);pool.append(row)
    return dict(flow_count=len(pool),**{k:float(np.mean([r[k] for r in pool])) for k in pool[0] if k not in ('stream','split','n')})
val=evaluate('validation');use=val['joint_tv']<val['parent_tv']
save('coupling_selection.json',dict(validation=val,selected_for_normal_headers=use))
answers={'validation':val,'selected_on_validation':use}
if use:answers['test']=evaluate('test')
save('coupling_result.json',answers)
with (dest/'coupling_by_stream.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Produce one actual anonymous event sequence for normal inspection, using the
# lower median held-out event count as a length only. No observed field values are input.
if use:
    streams=sorted((f['n'],int(i)) for i,f in raw['test'].items() if f['n'])
    n,i=streams[(len(streams)-1)//2]; seed='event-normal-demo-20261125'
    seq=normal.draw(model.draw(n,seed+'/numix'),seed+'/conditional-header')
    with (dest/'normal_event_example.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['event_index','causetx','numix','sq','nega','test'])
        w.writerows((idx,*tpl) for idx,tpl in enumerate(seq,1))
    save('normal_example_meta.json',dict(input_event_count=n,length_reference=i,seed=seed,headers=len(seq),
         timestamp_source=None,scope='anonymous header only, no full packet'))
