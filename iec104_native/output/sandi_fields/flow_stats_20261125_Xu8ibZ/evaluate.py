import csv
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import *
from metrics import *

FIXED=dict(n=24,w=23,hist=[[1,23]],delta=0.0,mean=1.,p90=1.,p50=1.,empty=0.,duration=23.,tail=1)
LABELS={'n':'ASDU per TCP flow','windows':'ASDU per full second','delta':'Mean absolute adjacent-second change'}
ARMS=('fixed','empirical','model')

def public(row):
    return {k:v for k,v in row.items() if k not in ('scene','stream')}

def generate(scene,selected,training):
    catalog={'empirical':[public(r) for r in scene_rows(training,scene)],
             'model':[public(r) for r in scene_rows(selected['bank'],scene)]}
    p=np.array(selected['probabilities'][scene])
    groups={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        u=rng.random(DRAWS)
        groups[seed]={'fixed':[FIXED]*DRAWS}
        for arm,rows in catalog.items():
            weights=p/p.sum() if arm=='model' else np.ones(len(rows))/len(rows)
            ix=np.searchsorted(weights.cumsum(),u,side='right').clip(0,len(rows)-1)
            groups[seed][arm]=[rows[i] for i in ix]
    return groups

def write_csv(name,items):
    with (OUT/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def run():
    selected=read(OUT/'selected.json')
    assert selected['weights_sha256']==read(OUT/'weights_locked.json')['sha256']==sha(OUT/'summary.pt')
    training=read(OUT/'train.json')
    draws={s:generate(s,selected,training) for s in SCENES}
    # Persist autonomous, seed-indexed anonymous predictions before opening any holdout rows.
    generated=[]
    for s,groups in draws.items():
        for seed,arms in groups.items():
            for i,r in enumerate(arms['model']):
                generated.append(dict(scene=s,seed=seed,draw=i,**r))
    save('predicted_summaries.json',generated)
    test=read(OUT/'test.json');limits=read(OUT/'validation_limits.json')
    per_seed=[]; per_flow=[]; result={}; summaries=[]
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for row,s in enumerate(SCENES):
        goldrows=scene_rows(test,s);gold=population(goldrows)
        groups=draws[s];scores={};distributions={}
        for arm in ARMS:
            for seed in SEEDS:
                p=population(groups[seed][arm])
                scores[seed,arm]=distances(p,gold)
                per_seed.append(dict(scene=s,seed=seed,arm=arm,**scores[seed,arm]))
            distributions[arm]=population([r for seed in SEEDS for r in groups[seed][arm]])
            for r in goldrows:
                # Distance to the predictive distribution; no pairing with synthetic flow IDs.
                err=distances(distributions[arm],population([r]))
                per_flow.append(dict(scene=s,stream=r['stream'],arm=arm,real_n=r['n'],real_mean=r['mean'],real_delta=r['delta'],**err))
        result[s]={}
        for col,k in enumerate(MEASURES):
            vals={a:np.array([scores[seed,a][k] for seed in SEEDS if scores[seed,a][k] is not None]) for a in ARMS}
            entry={}
            for a,v in vals.items():
                entry[a]=dict(median=float(np.median(v)),p10=float(np.percentile(v,10)),p90=float(np.percentile(v,90)),seeds=len(v)) if len(v) else dict(median=None,seeds=0)
            base=entry['fixed']['median'];new=entry['model']['median']
            entry.update(limit=limits[s][k],absolute_pass=None if new is None else new<=limits[s][k]+1e-10,
                reduction=None if new is None else base-new,
                reduction_percent=(base-new)/base*100 if new is not None and base else None)
            result[s][k]=entry
            summaries.append(dict(scene=s,measure=k,fixed=base,empirical=entry['empirical']['median'],model=new,limit=limits[s][k],absolute_pass=entry['absolute_pass'],reduction_percent=entry['reduction_percent']))
            ax=axes[row,col]
            for a,color in [('held-out','#202020'),('fixed','#c45e31'),('empirical','#53825e'),('model','#3469ae')]:
                h=gold[k] if a=='held-out' else distributions[a][k]
                if not h:continue
                xx=sorted(h);yy=np.cumsum([h[x] for x in xx]);yy/=yy[-1]
                ax.step([0]+xx,[0]+yy.tolist(),where='post',c=color,label=a,ls='--' if a=='fixed' else '-',alpha=.85)
            ax.set_xscale('symlog',linthresh=1)
            ax.set_title(('Normal' if row==0 else 'Flood')+' | '+LABELS[k],fontsize=10)
            ax.set_ylabel('Cumulative probability');ax.grid(alpha=.17)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(OUT/'comparison.png',dpi=165);plt.close(fig)
    save('test_scores.json',result);write_csv('seed_errors.csv',per_seed);write_csv('flow_errors.csv',per_flow)
    write_csv('comparison.csv',summaries)
if __name__=='__main__':run()
