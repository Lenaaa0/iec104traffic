"""Offline, connection-balanced calibration of binary classifier scores.

The calibration split must be separate from classifier training and final
testing. Application labels are capture labels, not device impact. The inferred
probabilities assume equal class prevalence, not an operational incident rate.
"""
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .evaluation.fidelity import group_weights


def _check(y, scores, groups):
    y, scores, groups = np.asarray(y), np.asarray(scores, float), np.asarray(groups)
    if y.ndim != 1 or scores.shape != y.shape or groups.shape != y.shape:
        raise ValueError('Expected aligned one-dimensional labels, probabilities and groups')
    if set(y) != {0, 1} or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Both binary classes and finite probabilities in [0, 1] required')
    if any(len(set(y[groups == g])) != 1 for g in np.unique(groups)):
        raise ValueError('A connection must have exactly one class label')
    return y.astype(int), scores, groups


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass(frozen=True)
class ScoreCalibration:
    slope: float
    intercept: float
    threshold: float

    def predict_proba(self, scores):
        p = np.asarray(scores, float)
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Invalid probability')
        z = np.clip(self.slope * _logit(p) + self.intercept, -40, 40)
        return 1 / (1 + np.exp(-z))

    def predict(self, scores):
        return (self.predict_proba(scores) >= self.threshold).astype(int)


def _fit(y, scores, groups):
    w = group_weights(y, groups)
    # One long flow may yield many windows. Limit effective weight using the
    # number of independently grouped calibration connections in the smaller class.
    effective = 2 * min(len(np.unique(groups[y == c])) for c in (0, 1))
    classifier = LogisticRegression(C=1., max_iter=1000)
    classifier.fit(_logit(scores)[:, None], y, sample_weight=w*effective/w.sum())
    slope = float(classifier.coef_[0, 0])
    if slope <= 0:
        # Do not silently reverse the semantics of the two classes.
        return ScoreCalibration(0., 0., .5)
    return ScoreCalibration(slope, float(classifier.intercept_[0]), .5)


def evaluate_scores(y, scores, groups, threshold=.5):
    y, scores, groups = _check(y, scores, groups)
    if not 0 <= threshold <= 1:
        raise ValueError('Invalid operating threshold')
    w = group_weights(y, groups)
    pred = (scores >= threshold).astype(int)
    table = confusion_matrix(y, pred, labels=[0, 1], sample_weight=w)
    table /= table.sum()
    tn, fp, fn, tp = table.ravel()
    # Expected calibration error in ten fixed bins.
    bins = np.minimum((scores * 10).astype(int), 9)
    reliability = []
    for b in range(10):
        ix = bins == b
        if ix.any():
            reliability.append(dict(bin=b, mass=float(w[ix].sum()/w.sum()),
                                    predicted=float(np.average(scores[ix], weights=w[ix])),
                                    observed=float(np.average(y[ix], weights=w[ix]))))
    return dict(threshold=float(threshold), auc=float(roc_auc_score(y, scores, sample_weight=w)),
                accuracy=float(tn+tp),
                macro_f1=float(f1_score(y, pred, average='macro', sample_weight=w)),
                normal_f1=float(2*tn/(2*tn+fp+fn)), flood_f1=float(2*tp/(2*tp+fp+fn)),
                precision=float(tp/(tp+fp)) if tp+fp else None, recall=float(tp/(tp+fn)),
                false_positive_rate=float(fp/(tn+fp)), brier=float(np.average((scores-y)**2, weights=w)),
                log_loss=float(log_loss(y, scores, sample_weight=w)),
                ece=float(sum(b['mass']*abs(b['predicted']-b['observed']) for b in reliability)),
                weighted_confusion=table.tolist(), counts=confusion_matrix(y, pred, labels=[0,1]).tolist(),
                reliability=reliability,
                by_connection=[dict(group=str(g),label=int(y[groups==g][0]),windows=int(sum(groups==g)),
                                    predicted_flood=int(pred[groups==g].sum()),
                                    score_quantiles=np.quantile(scores[groups==g], [.1,.5,.9]).tolist())
                               for g in np.unique(groups)])


def fit_calibration(y, scores, groups, *, blocked_groups=(), seed=629):
    """Cross-fit a monotone sigmoid and select a threshold on held-out groups.

    Only the calibration data enter this function. Group identifiers must be
    source-qualified stream IDs, not window IDs.
    """
    y, scores, groups = _check(y, scores, groups)
    ids, first = np.unique(groups, return_index=True)
    if set(ids) & set(blocked_groups):
        raise ValueError('Calibration groups overlap train or test')
    labels = y[first]
    folds = int(min(6, np.bincount(labels).min()))
    if folds < 2:
        raise ValueError('At least two calibration connections per class required')
    oof = np.full(len(y), np.nan)
    schedule = []
    for train, valid in StratifiedKFold(folds, shuffle=True, random_state=seed).split(ids, labels):
        tr, va = np.isin(groups, ids[train]), np.isin(groups, ids[valid])
        m = _fit(y[tr], scores[tr], groups[tr])
        oof[va] = m.predict_proba(scores[va])
        schedule.append(dict(train=ids[train].tolist(), validation=ids[valid].tolist(), **asdict(m)))
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete calibration folds')
    w = group_weights(y, groups)
    curve = {i/100:float(f1_score(y, oof >= i/100, sample_weight=w, average='macro'))
             for i in range(5,96)}
    threshold = max(curve, key=lambda t:(curve[t], -abs(t-.5), t))
    final = _fit(y, scores, groups)
    if final.slope == 0:
        threshold = .5
    result = ScoreCalibration(final.slope, final.intercept, threshold)
    return result, dict(parameters=asdict(result), folds=schedule, oof_threshold_curve=curve,
                        heldout_predictions=evaluate_scores(y, oof, groups, threshold),
                        counts=[int(sum(labels==c)) for c in (0,1)],
                        note='OOF used for threshold selection, not an independent test. Equal class and per-class connection weights.')
