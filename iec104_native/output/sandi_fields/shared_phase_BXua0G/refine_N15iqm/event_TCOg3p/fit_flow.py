import csv,json,pickle,sys
from pathlib import Path
import numpy as np
from flow_model import CountModel

old,base,dest=map(Path,sys.argv[1:])
manifest=json.loads((old/'manifest.json').read_text())['site_normal']['stream_split']
data=pickle.loads((old/'counts.pkl').read_bytes())['site_normal']
weights=base/'selected_fields.npz'
def records(split):
    out={}
    for (i,f),counts in data.items():
        if manifest[i]!=split or f!='numix':continue
        h=np.zeros(128)
        for (x,y),v in counts.items():h[y]+=v
        n=int(h.sum()); changes=sum(v for (x,y),v in counts.items() if x!=256 and x!=y)
        out[i]=(n,changes,h/n)
    return out
def save(name,obj):(dest/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
train=records('train')
lengths=np.array([n for n,c,h in train.values()]); rates=np.array([c/(n-1) for n,c,h in train.values()])
cuts=np.quantile(rates,[1/3,2/3])
def band(rate):return ('low','middle','high')[int(rate>cuts[0])+int(rate>cuts[1])]
save('flow_protocol.json',dict(selection='Validation only. Require high-stratum switch MAE improvement, low and middle within +0.02 of parent where observed, overall field TV within +0.01, and better overall CRPS. Choose lowest CRPS among eligible. Parent fallback. Sampled flow tendency is independent of test outcomes.',
    cuts=cuts.tolist(),calibration='Train-only shrinkage of observed rate by eight transitions toward the equal-flow mean. Seven equiprobable quantiles. Map rate to switch-logit offset with seeded autonomous simulations at training-length quantiles.',
    repeats=64,metric='CRPS measures the accuracy of the predicted distribution of flow switch rates; also report paired MAE, marginal TV, 80% coverage and interval width.'))
grid=np.array([-3,-2,-1.5,-1,-.5,0,.5,1,1.5,2,3,4.])
sizes=np.maximum(2,np.quantile(lengths,[.1,.3,.5,.7,.9]).astype(int))
cal=[]
for alpha in grid:
    model=CountModel(weights,[alpha]); v=[]
    for n in sizes:
        for rep in range(16):
            seq=model.draw(int(n),f'calibration/{n}/{rep}');v.append(np.mean(seq[1:]!=seq[:-1]))
    cal.append(float(np.mean(v)))
cal=np.maximum.accumulate(cal)
shrunk=(rates*(lengths-1)+8*rates.mean())/(lengths-1+8)
q=np.quantile(shrunk,(np.arange(7)+.5)/7); center=float(shrunk.mean())
arms={'parent':[0.]}
for name,scale in [('center',0.),('half',.5),('full',1.)]:
    target=center+scale*(q-center)
    arms[name]=np.unique(np.interp(target,cal,grid)).tolist() if not scale else np.interp(target,cal,grid).tolist()

def evaluate(split,arm):
    model=CountModel(weights,arms[arm]); rows=[]
    for i,(n,c,h) in records(split).items():
        observed=c/(n-1); v=[]; tv=[]
        for rep in range(64):
            seq=model.draw(n,f'profile-v1/{split}/{i}/{rep}')
            v.append(np.mean(seq[1:]!=seq[:-1]));tv.append(np.abs(np.bincount(seq,minlength=128)/n-h).sum()/2)
        vals=np.array(v)
        mae=float(np.abs(vals-observed).mean())
        crps=mae-np.abs(vals[:,None]-vals[None,:]).sum()/(2*64*63)
        lo,hi=np.quantile(vals,[.1,.9])
        rows.append(dict(split=split,arm=arm,stream=i,n=n,band=band(observed),observed_rate=observed,
                         simulated_rate=float(vals.mean()),low80=lo,high80=hi,covered80=float(lo<=observed<=hi),
                         width80=hi-lo,mae=mae,crps=float(crps),field_tv=float(np.mean(tv))))
    return rows
def summary(rows):
    result={}
    for k in ['all','low','middle','high']:
        r=[x for x in rows if k=='all' or x['band']==k]
        result[k]=dict(n=len(r),**{v:float(np.mean([x[v] for x in r])) for v in ('simulated_rate','observed_rate','mae','crps','field_tv','covered80','width80')}) if r else {'n':0}
    return result
rows=[]; val={}
for name in arms:
    r=evaluate('validation',name);rows+=r;val[name]=summary(r)
b=val['parent']
eligible=['parent']
for a,r in val.items():
    if a=='parent':continue
    if (r['all']['crps']<b['all']['crps'] and r['all']['field_tv']<=b['all']['field_tv']+.01
        and r['high']['n']>0 and r['high']['mae']<b['high']['mae']
        and all(r[k]['n']==0 or r[k]['mae']<=b[k]['mae']+.02 for k in ('low','middle'))):
        eligible.append(a)
chosen=min(eligible,key=lambda a:val[a]['all']['crps'])
save('flow_selected.json',dict(selected=chosen,offsets=arms[chosen],candidates=arms,validation=val,eligible=eligible,
    calibration=list(zip(grid.tolist(),cal.tolist())),training_rate_quantiles=q.tolist(),train_flows=len(train)))
test={}
for a in dict.fromkeys(['parent',chosen,'full']):
    r=evaluate('test',a);rows+=r;test[a]=summary(r)
with (dest/'flow_by_stream.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('flow_test.json',test)
