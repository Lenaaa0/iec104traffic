"""Training-only data augmentation of dimensionless window summaries.

These nine coordinates are statistics, not event times or packet fields. Keep
source groups intact when splitting, weighting or taking bootstrap samples.
"""
from collections import defaultdict
import numpy as np

WIDTH = 32


def check_shape(features):
    """Reject invalid support and missing observation time."""
    v = np.asarray(features, dtype=float)
    if (v.shape != (9,) or not np.all(np.isfinite(v)) or np.any(v[:6] < 0)
            or np.any(np.diff(v[:5]) < 0) or not 0 <= v[6] < 1
            or abs(v[6]*(WIDTH-1)-round(v[6]*(WIDTH-1))) > 1e-7
            or v[7] not in (0., 1.) or abs(v[8]) > 1.0000001
            or (v[7] == 0 and v[8] != 0)):
        raise ValueError('Invalid or zero-span sender_shape descriptor')
    return v


def augment_shapes(training, count, seed, *, blocked_groups):
    """Interpolate nearby training descriptors within the same source group.

    Preserve discrete support, balance source groups, reject exact copies and
    record parent row numbers. No evaluation features enter this function.
    """
    if type(count) is not int or count <= 0:
        raise ValueError('Choose a positive number of rows')
    groups = defaultdict(list)
    observed = set()
    blocked = set(blocked_groups)
    for i, row in enumerate(training):
        group = row['group']
        if not isinstance(group, str) or not group or group in blocked:
            raise ValueError('Missing or held-out group in training')
        v = check_shape(row['features'])
        groups[group].append((i, v))
        observed.add(tuple(v))
    choices = {}
    for key, pool in sorted(groups.items()):
        x = np.array([v for _, v in pool])
        spread = np.std(x, axis=0)
        spread[spread < 1e-9] = 1
        pairs = []
        for j, (a, v) in enumerate(pool):
            d = np.linalg.norm((x-v)/spread, axis=1)
            eligible = (d > 1e-9) & (x[:, 6:8] == v[6:8]).all(axis=1)
            eligible[j] = False
            closest = [k for k in np.argsort(d, kind='stable') if eligible[k]][:3]
            pairs.extend((a, v, *pool[k]) for k in closest)
        if pairs:
            choices[key] = pairs
    if not choices:
        raise ValueError('No two distinct, compatible observations in a training group')
    rng = np.random.default_rng(seed)
    rows = []
    keys = list(choices)
    for i in range(count):
        if i % len(keys) == 0:
            rng.shuffle(keys)
        key = keys[i % len(keys)]
        pairs = choices[key]
        for _ in range(32):
            a, u, b, v = pairs[int(rng.integers(len(pairs)))]
            fraction = float(rng.uniform(.2, .8))
            z = (1-fraction)*u + fraction*v
            z[6:8] = u[6:8]
            if tuple(z) not in observed:
                break
        else:
            raise ValueError('Could not produce a new training descriptor')
        observed.add(tuple(z))
        rows.append(dict(group=key, features=check_shape(z).tolist(), parents=[a,b],
                         fraction=fraction, origin='interpolated_training_summary'))
    return rows


def summarize_windows(runs):
    """Expose exactly the existing benchmark windows, without relabelling."""
    from .evaluation.hard_utility import timing_rows
    rows = timing_rows(runs, 'sender_shape', width=WIDTH)
    kept = [r for r in rows if r['features'][6] < 1]
    for row in kept:
        check_shape(row['features'])
    return dict(schema='offline-window-summary-v1', width=WIDTH, task='sender_shape',
                source='wire', zero_span_excluded=len(rows)-len(kept), windows=kept)
