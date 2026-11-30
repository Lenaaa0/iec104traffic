import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SOURCE))
from metrics import distances, population, scene_rows

KEYS = ('windows', 'delta')
SCENE = 'lab_flood'
def read(path):
    return json.loads(path.read_text())

def write(name, value):
    p = OUT / name
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def normalize(p):
    a = np.asarray(p, dtype=float)
    return a / a.sum()

def features(rows, weights, key, xs):
    hist = population(rows, weights)[key]
    raw = np.array([hist.get(x, 0.) for x in xs])
    return raw.cumsum()[:-1], raw.sum()

class BlockFit:
    def __init__(self, blocks, prior_rows, prior_weights, limits, fraction):
        self.blocks = blocks
        self.freq = normalize([len(g) for g in blocks])
        self.fraction = fraction
        self.tables = []
        for key in KEYS:
            sources = [population(g)[key] for g in blocks]
            xs = sorted(set().union(*sources, population(prior_rows, prior_weights)[key]))
            cdf = []
            mass = []
            for g in blocks:
                a, b = features(g, np.full(len(g),1/len(g)), key, xs)
                cdf.append(a); mass.append(b)
            # Conditional normalization preserves equal-flow weighting when some rows lack adjacent windows.
            cdf = np.asarray(cdf); mass = np.asarray(mass)
            prior, den = features(prior_rows, prior_weights, key, xs)
            valid = mass > 0
            self.tables.append((cdf, mass, prior, den, cdf[valid]/mass[valid,None], np.diff(xs)/limits[key]))

    def risk(self, weights):
        scores = []
        for cdf, mass, prior, den, target, widths in self.tables:
            f = self.fraction
            estimate = ((1-f)*weights@cdf+f*prior)/((1-f)*weights@mass+f*den)
            scores.extend(np.abs(target-estimate)@widths)
        return max(scores)

    def solve(self):
        from scipy.optimize import minimize
        n = len(self.blocks)
        def feasible(z):
            w, bound = z[:-1], z[-1]
            errors = []
            for cdf, mass, prior, den, target, widths in self.tables:
                f = self.fraction
                estimate = ((1-f)*w@cdf+f*prior)/max(1e-14,(1-f)*w@mass+f*den)
                errors.extend(np.abs(target-estimate)@widths)
            return bound-np.array(errors)
        start=np.r_[self.freq,self.risk(self.freq)]
        sol=minimize(lambda z:z[-1]+1e-5*np.sum((z[:-1]-self.freq)**2), start,
                     method='SLSQP',bounds=[(0,1)]*n+[(0,None)],
                     constraints=[dict(type='eq',fun=lambda z:z[:-1].sum()-1),dict(type='ineq',fun=feasible)],
                     options={'maxiter':600,'ftol':1e-9})
        w=normalize(np.maximum(sol.x[:-1],0))
        if not np.isfinite(self.risk(w)) or self.risk(w)>self.risk(self.freq): w=self.freq.copy()
        return w,dict(optimizer_success=bool(sol.success),message=str(sol.message),empirical_risk=self.risk(self.freq),achieved_risk=self.risk(w))

def make_models(blocks, prior_rows, prior_weights, cfg, limits):
    engine=BlockFit(blocks,prior_rows,prior_weights,limits,cfg['prior_fraction'])
    robust,diagnostic=engine.solve()
    rows=prior_rows+[r for g in blocks for r in g]
    models={}
    for alpha in cfg['candidates']:
        group=(1-alpha)*engine.freq+alpha*robust
        freq=[weight/len(g) for weight,g in zip(group,blocks) for _ in g]
        weights=normalize(np.r_[cfg['prior_fraction']*prior_weights,(1-cfg['prior_fraction'])*np.asarray(freq)])
        models[alpha]=(rows,weights)
    return models,diagnostic

def main():
    cfg=read(OUT/'protocol.json')
    train=scene_rows(read(SOURCE/'train.json'),SCENE)
    val=scene_rows(read(SOURCE/'validation.json'),SCENE)
    train.sort(key=lambda r:int(r['stream']))
    blocks=[[train[i] for i in ix] for ix in np.array_split(np.arange(len(train)),cfg['blocks'])]
    limits=read(SOURCE/'validation_limits.json')[SCENE]
    selected=read(SOURCE/'selected.json')
    assert sha(SOURCE/'summary.pt')==selected['weights_sha256']==read(SOURCE/'weights_locked.json')['sha256']
    prior=scene_rows(selected['bank'],SCENE)
    probs=normalize(selected['probabilities'][SCENE])
    folds={a:[] for a in cfg['candidates']}
    diagnostics=[]
    for j,hold in enumerate(blocks):
        groups=[g for i,g in enumerate(blocks) if i!=j]
        rr=[r for g in groups for r in g]
        candidates,diag=make_models(groups,rr,normalize(np.ones(len(rr))),cfg,limits)
        diagnostics.append(diag)
        for alpha,(rows,weights) in candidates.items():
            folds[alpha].append(distances(population(rows,weights),population(hold)))
    candidates,diag=make_models(blocks,prior,probs,cfg,limits)
    def risk(score):
        return max(score[k]/limits[k] for k in KEYS if score[k] is not None)
    val_scores={a:distances(population(rows,weights),population(val)) for a,(rows,weights) in candidates.items()}
    def grade(a):
        return (max(risk(v) for v in [val_scores[a],*folds[a]]),risk(val_scores[a]),a)
    choice=min(cfg['candidates'],key=grade)
    write('development.json',dict(fold_scores=folds,validation=val_scores,selection={a:grade(a) for a in candidates},
          original_validation=distances(population(prior,probs),population(val)),fold_diagnostics=diagnostics,full_diagnostic=diag))
    rows,weights=candidates[choice]
    rows=[{k:v for k,v in r.items() if k not in ('stream','scene')} for r in rows]
    write('calibration.json',dict(alpha=choice,rows=rows,weights=weights.tolist(),scene=SCENE))
    draws={}
    for seed in range(801,817):
        u=np.random.default_rng(seed).random(128)
        draws[seed]=np.searchsorted(weights.cumsum(),u).clip(0,len(rows)-1).tolist()
    write('draws.json',draws)
    write('lock.json',dict(alpha=choice,scope='summary output calibration over the previous jointly trained checkpoint',
          source={p:sha(SOURCE/p) for p in ['summary.pt','split.json','train.json','validation.json','validation_limits.json','selected.json']},
          artifacts={p:sha(OUT/p) for p in ['calibration.json','draws.json','fit.py','score.py','protocol.json','development.json']}))
if __name__=='__main__':main()
