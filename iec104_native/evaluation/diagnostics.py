"""Supplementary generalization diagnostics, without changing frozen classifiers."""
from collections import defaultdict

import numpy as np

from .fidelity import (TYPE_FAMILY, flow_summaries, merge_summaries,
                       summary_distances)


def _corr(rows):
    coeff = None
    if len(rows) >= 3:
        x, y = np.asarray(rows, dtype=float).T
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            coeff = float(np.corrcoef(x, y)[0,1])
    return dict(n=len(rows), correlation=coeff)


def dynamics(runs):
    """Within-run signed changes. A bad observation breaks that channel's chain."""
    transitions, pairs = defaultdict(list), defaultdict(list)
    for _, seq in runs:
        prev, step = {}, {}
        for event in seq:
            if event['kind'] != 'I':
                continue
            family = TYPE_FAMILY.get(event['type_id'])
            if family not in (5, 9, 11, 13):
                continue
            identity = (int(event['server']), event['ca'], family)
            values = {}
            for obj in event['objects']:
                ioa = obj['ioa']
                key = (*identity, ioa)
                value = obj['value']
                if value is None or obj.get('nonfinite') or (obj.get('quality') or 0) & 128:
                    prev.pop(key, None)
                    step.pop(key, None)
                    continue
                if key in prev:
                    delta = value-prev[key]
                    if key in step:
                        transitions[key].append((step[key], delta))
                    step[key] = delta
                prev[key] = value
                values[ioa] = value
            # The pre-existing joint-dynamics audit specified these channels.
            if identity == (1, 302, 13) and {50306,50308} <= values.keys():
                pairs[(*identity,50306,50308)].append((values[50306],values[50308]))
    def summarize(series):
        return {':'.join(map(str,k)):_corr(v) for k,v in sorted(series.items())}
    return dict(step_lag1=summarize(transitions), same_asdu=summarize(pairs))


def _distances(left, right):
    return summary_distances(merge_summaries(flow_summaries(left).values()),
                             merge_summaries(flow_summaries(right).values()))


def matched_variability(real, syn, width=256, repeats=200):
    """Compare individual contiguous blocks of equal size against real-real variation."""
    def groups(runs):
        d = defaultdict(list)
        for key, seq in runs:
            if len(seq) >= width:
                d[key].append(seq)
        return d
    a, b = groups(real), groups(syn)
    result = dict(width=width, real_groups=len(a), synthetic_groups=len(b),
                  real_pairs=len(a)*(len(a)-1)//2, draws=repeats,
                  scope='Each draw compares one real block with a different real connection and a synthetic block. '
                        'Draw quantiles show variability, not confidence intervals or independent experiments.')
    if len(a) < 2 or not b:
        return dict(result,status='insufficient_contiguous_support')
    rng = np.random.default_rng(20261212)
    def block(d, key):
        options = d[key]
        seq = options[int(rng.integers(len(options)))]
        i = int(rng.integers(len(seq)-width+1))
        return [(key,seq[i:i+width])]
    stats = defaultdict(list)
    for _ in range(repeats):
        g1, g2 = rng.choice(sorted(a),2,replace=False)
        ref = block(a,g1)
        for name, other in [('real_real',block(a,g2)),('real_synthetic',block(b,rng.choice(sorted(b))))]:
            for k,v in _distances(ref,other).items():
                if v is not None:
                    stats[(name,k)].append(v)
    for name in ('real_real','real_synthetic'):
        result[name] = {k:np.quantile(values,[.1,.5,.9]).tolist()
                        for (label,k),values in stats.items() if name == label}
    return dict(result,status='diagnostic',quantiles=[.1,.5,.9])


def shared_numeric_support(train, real, syn):
    """Separate point inventory shift from failure to emit points seen in training."""
    from .fidelity import point_series
    t, r, s = [set(point_series(x)[0]) for x in (train,real,syn)]
    return dict(train=len(t),real=len(r),synthetic=len(s),real_in_train=len(t&r),
                real_in_synthetic=len(r&s), synthetic_in_train=len(s&t),
                eligible_real_recall=len(t&r&s)/len(t&r) if t&r else None,
                unseen_in_train=sorted(r-t), seen_but_missing=sorted((r&t)-s),
                scope='Usable channels under exact direction, CA, type family and IOA. '
                      'Training source includes validation tails. No site truth inferred.')


def timed_matches(train, real, syn, width=32):
    """Non-overlapping query windows vs every within-run training-source offset."""
    def keys(runs, stride):
        for _, seq in runs:
            base = [(e['server'], e['kind'], e['asdu_sha256']) for e in seq]
            for i in range(0,len(seq)-width+1,stride):
                gaps = tuple(e['gap_us'] for e in seq[i+1:i+width])
                yield tuple(base[i:i+width]), gaps
    pool = set(keys(train,1))
    contents = {c for c, _ in pool}
    def measure(runs):
        rows = list(keys(runs,width))
        return dict(windows=len(rows), asdu_matches=sum(c in contents for c, _ in rows) if pool else None,
                    timed_matches=sum(row in pool for row in rows) if pool else None,
                    unique_timed_windows=len(set(rows)))
    return dict(real=measure(real),synthetic=measure(syn),width=width,train_distinct_timed_windows=len(pool),
                scope='Raw ASDU bytes including timestamps, direction and I/S kind, with or without internal gaps '
                      'rounded to microseconds. Every training offset within a contiguous run. No TCP headers or APCI '
                      'counters. Neither matches nor absence of matches prove memorization or privacy.')
