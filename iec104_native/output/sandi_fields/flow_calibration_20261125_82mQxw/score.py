import csv
import numpy as np
from fit import OUT,SOURCE,SCENE,KEYS,sha,read,write,normalize
from metrics import distances,population,scene_rows
from evaluate import generate

def run():
    lock=read(OUT/'lock.json')
    for files,root in [(lock['artifacts'],OUT),(lock['source'],SOURCE)]:
        assert all(sha(root/p)==h for p,h in files.items())
    model=read(OUT/'calibration.json')
    sims=read(OUT/'draws.json')
    test=read(SOURCE/'test.json')
    valid=scene_rows(read(SOURCE/'validation.json'),SCENE)
    limits=read(SOURCE/'validation_limits.json')[SCENE]
    original=read(SOURCE/'test_scores.json')
    gold=population(scene_rows(test,SCENE))
    exact=distances(population(model['rows'],model['weights']),gold)
    errors=[distances(population([model['rows'][i] for i in ix]),gold) for ix in sims.values()]
    val_test=distances(population(valid),gold)
    table=[]
    for k in ('windows','delta','n'):
        x=np.array([r[k] for r in errors])
        old=original[SCENE][k]
        med=float(np.median(x))
        table.append(dict(metric=k,old=old['model']['median'],empirical=old['empirical']['median'],fixed=old['fixed']['median'],
            current=med,change_percent=(1-med/old['model']['median'])*100,exact=exact[k],limit=limits[k],passed=bool(med<=limits[k]),
            p10=float(np.quantile(x,.1)),p90=float(np.quantile(x,.9)),passing_seeds=int((x<=limits[k]).sum()),
            validation_to_test=val_test[k],two_split_lower_bound=val_test[k]/2))
    previous=read(SOURCE/'selected.json')
    gold_normal=population(scene_rows(test,'site_normal'))
    normal_draws=generate('site_normal',previous,read(SOURCE/'train.json'))
    normal_scores=[distances(population(arms['model']),gold_normal) for arms in normal_draws.values()]
    normal={k:float(np.median([s[k] for s in normal_scores])) for k in exact}
    assert all(abs(v-original['site_normal'][k]['model']['median'])<1e-9 for k,v in normal.items())
    write('report.json',dict(flood=table,normal=normal,normal_matches_previous=True,seed_errors=errors,official_seeds=list(sims),
          holdout_flows=len(scene_rows(test,SCENE)),measurable_fluctuation=sum(r['delta'] is not None for r in scene_rows(test,SCENE))))
    with (OUT/'comparison.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print('completed',[(r['metric'],r['current'],r['passed']) for r in table])
if __name__=='__main__':run()
