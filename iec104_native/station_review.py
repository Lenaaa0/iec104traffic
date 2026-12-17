"""Supplementary offline station review. The archived v3 screen is immutable."""
from math import isfinite

from .normal_support import WIDTH, corroborate_station, normal_limit


def fit_review(negative_groups, profile_sha256):
    """Build an upper normal envelope, with equal standing for each site.

    negative_groups is a mapping from anonymous training site to its normal
    station windows. No grouping, labels or endpoint addresses enter inference.
    """
    sites = []
    for rows in negative_groups.values():
        if any(row['label'] != 'NORMAL' for row in rows):
            raise ValueError('Review calibration accepts normal training windows only')
        x = [row['point_concentration'] for row in rows if row['point_concentration'] is not None]
        if len(x) < 99:
            raise ValueError('Need at least 99 usable training windows per site')
        if any(not 0 <= v <= 1 for v in x):
            raise ValueError('Invalid normal proportion')
        sites.append(dict(windows=len(x), upper=normal_limit(x, alpha=.01)))
    if len(sites) < 2:
        raise ValueError('Need multiple normal training sites')
    return dict(schema='station-review-v1', width=WIDTH, profile_sha256=profile_sha256,
                sites=sites, upper=max(s['upper'] for s in sites))


def validate_review(model, profile_sha256):
    if (model['schema'] != 'station-review-v1' or model['profile_sha256'] != profile_sha256
            or model['width'] != WIDTH or len(model['sites']) < 2
            or any(s['windows'] < 99 or not 0 <= s['upper'] <= 1 for s in model['sites'])
            or model['upper'] != max(s['upper'] for s in model['sites'])):
        raise ValueError('Incompatible station review or reference profile')


def review_station(row, profile, model):
    """Report both decisions. A de-prioritized flag still needs human review."""
    if profile['schema'] != 'normal-support-v3' or profile['width'] != WIDTH:
        raise ValueError('Expected the v3 station reference')
    spec = profile['station']
    concentration = row['point_concentration']
    if concentration is None:
        return dict(original=None, priority=None, reason='insufficient_evidence')
    if any(not isfinite(v) or not 0 <= v <= 1 for v in
           (concentration, row['session_dispersion'], row['singleton_share'])):
        raise ValueError('Invalid station observation')
    original = corroborate_station(row, spec, profile['breadth_floor'])
    if not original:
        return dict(original=False, priority=False, reason='no_corroborated_evidence')
    # Check the session evidence independently of the point contribution.
    dispersed = ((row['session_dispersion'] - spec['center'][0]) / spec['scale'][0]
                 > spec['cutoff'])
    if dispersed and row['singleton_share'] > .5:
        return dict(original=True, priority=True, reason='fragmented_sessions')
    priority = concentration > model['upper']
    return dict(original=True, priority=priority,
                reason='point_dominance' if priority else 'within_normal_envelope')
