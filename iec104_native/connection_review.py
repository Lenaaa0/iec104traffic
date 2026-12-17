"""Supplementary time-only evidence from disjoint normal connection folds."""
from dataclasses import asdict

import numpy as np

from .normal_support import WIDTH, NormalShape, fit_shape
from .scripts.score_offline import informative_windows


def fit_connection_review(normal, profile_sha256):
    """Input is the known normal training partition with capture-qualified groups."""
    from sklearn.model_selection import GroupKFold

    if any(r.get('label', 'NORMAL') != 'NORMAL' for r in normal):
        raise ValueError('Only normal training windows are permitted')
    rows = informative_windows(normal)
    groups = np.array([r['group'] for r in rows])
    if len(set(groups)) < 5:
        raise ValueError('Need five or more normal training connections')
    models, folds = [], []
    for train, cal in GroupKFold(5).split(rows, groups=groups):
        m = fit_shape([rows[i] for i in train], [rows[i] for i in cal])
        models.append(asdict(m))
        folds.append(dict(heldout_connections=sorted(set(groups[cal])),
                          windows=len(cal), cutoff=m.cutoff))
    return dict(schema='connection-review-v1', width=WIDTH, profile_sha256=profile_sha256,
                models=models), folds


def connection_votes(features, spec, profile_sha256):
    """Require a strict majority. Abstain on unavailable time evidence upstream."""
    if (spec['schema'] != 'connection-review-v1' or spec['width'] != WIDTH
            or spec['profile_sha256'] != profile_sha256 or len(spec['models']) != 5):
        raise ValueError('Incompatible connection review or reference profile')
    if len(features) == 0:
        return np.array([], dtype=int)
    values = np.asarray(features, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 9 or not np.isfinite(values).all()
            or np.any(values[:, 6] >= 1) or np.any(values[:, 6] < 0)):
        raise ValueError('Need finite shape windows with positive time span')
    votes = np.zeros(len(features), dtype=int)
    for record in spec['models']:
        m = NormalShape(**record)
        if not np.isfinite(m.cutoff) or m.cutoff < 0:
            raise ValueError('Invalid normal calibration')
        scores = m.scores(values)
        if not np.isfinite(scores).all():
            raise ValueError('Invalid normal reference')
        votes += scores > m.cutoff
    return votes
