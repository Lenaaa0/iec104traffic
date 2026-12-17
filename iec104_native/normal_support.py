"""Two offline anomaly screens. Never infer sample times inside a captured packet.

Connection view uses the unchanged sender_shape variables. Station view measures
concentration across connections and object addresses, not entity identities.
A flag means 'outside the fitted normal reference', not confirmed malice.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import groupby
import math

import numpy as np

from .evaluation.canonical import pcap_runs
from .evaluation.hard_utility import timing_rows
from .scripts.score_offline import informative_windows

WIDTH = 32


def point_keys(tid, addresses):
    """Monitor point identities only. Commands still count in object totals."""
    return list(addresses) if tid is not None and 1 <= tid <= 40 else [None]*len(addresses)


def concentration(counts):
    total = sum(counts.values())
    if not total:
        return None
    return max((n for point,n in counts.items() if point is not None),default=0) / total


def attach_concentration(runs, rows):
    """Attach summaries to exactly the windows retained by timing_rows."""
    summaries = defaultdict(list)
    for group, seq in runs:
        selected = [e for e in seq if e['server'] and e['kind']=='I']
        for start in range(0,len(selected)-WIDTH+1,WIDTH):
            w = selected[start:start+WIDTH]
            gaps = np.rint(np.diff([e['time'] for e in w])*1_000_000)
            if not np.isfinite(gaps).all() or np.any(gaps<0):
                continue
            points = Counter()
            for event in w:
                points.update(point_keys(event['type_id'],[o['ioa'] for o in event['objects']]))
            summaries[group].append(concentration(points))
    cursor = 0
    for group, values in sorted(summaries.items()):
        for idx in np.linspace(0,len(values)-1,min(64,len(values)),dtype=int):
            if rows[cursor]['group']!=group:
                raise ValueError('Timing and signal groups differ')
            rows[cursor]['point_concentration']=values[idx]
            cursor += 1
    if cursor!=len(rows):
        raise ValueError('Timing and signal windows differ')
    return rows


def normal_limit(scores, alpha=.05):
    """Finite-sample upper order statistic. Windows need not be independent."""
    x = np.asarray(scores, float)
    if not 0 < alpha < 1 or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Invalid calibration scores or level')
    index = math.ceil((len(x)+1)*(1-alpha))-1
    if index >= len(x):
        raise ValueError('Too few calibration windows')
    return float(np.partition(x, index)[index])


@dataclass(frozen=True)
class NormalShape:
    center: list
    scale: list
    reference: list
    neighbors: int
    cutoff: float

    def scores(self, x):
        x = np.asarray(x, float)
        ref = np.asarray(self.reference, float)
        if x.ndim != 2 or x.shape[1] != 9 or not np.isfinite(x).all():
            raise ValueError('Expected nine finite timing features')
        if not 0 < self.neighbors <= len(ref) or np.any(np.asarray(self.scale) <= 0):
            raise ValueError('Invalid normal reference')
        out = []
        for start in range(0, len(x), 256):
            v = (x[start:start+256] - self.center)/self.scale
            dist = np.sqrt(np.sum((v[:, None, :] - ref[None, :, :])**2, axis=2))
            out.extend(np.partition(dist, self.neighbors-1, axis=1)[:, :self.neighbors].mean(axis=1))
        return np.array(out, float)


def fit_shape(train, calibration, alpha=.05):
    if {r['group'] for r in train} & {r['group'] for r in calibration}:
        raise ValueError('Fit and calibration groups overlap')
    train, calibration = map(informative_windows, (train, calibration))
    x = np.asarray([r['features'] for r in train], float)
    if len(x) < 5 or x.shape[1:] != (9,) or not np.isfinite(x).all():
        raise ValueError('Insufficient usable normal fit windows')
    m = np.median(x, axis=0)
    spread = np.maximum(1.4826*np.median(np.abs(x-m), axis=0), x.std(axis=0)*.5)
    spread[spread < 1e-8] = 1
    profile = NormalShape(m.tolist(), spread.tolist(), ((x-m)/spread).tolist(), 5, 0.)
    scores = profile.scores([r['features'] for r in calibration])
    return NormalShape(**dict(asdict(profile), cutoff=normal_limit(scores,alpha)))


def station_rows(observations):
    """Input: (station, integer timestamp, connection, point addresses, label).
    Never split by a label; mixed-label windows stay visible. Caller passes
    one capture at a time. Use one vote per connection per capture instant.
    """
    by_station = defaultdict(list)
    for station, timestamp, connection, points, label in observations:
        by_station[station].append((timestamp,connection,points,label))
    rows = []
    tails = 0
    for ordinal, items in enumerate(by_station.values(), 1):
        instants = []
        for stamp, events in groupby(sorted(items,key=lambda r:r[0]),key=lambda r:r[0]):
            flows = set()
            points = Counter()
            labels = set()
            for _, conn, addresses, label in events:
                flows.add(conn)
                points.update(addresses)
                labels.add(label)
            instants.append((stamp, flows, points, labels))
            if len(instants) != WIDTH:
                continue
            flow_counts, point_counts = Counter(), Counter()
            truth = set()
            for _, conns, signals, tags in instants:
                flow_counts.update(conns)
                point_counts.update(signals)
                truth.update(tags)
            # Share statistics only. Numeric station, flow and address IDs
            # never enter a fitted model or a report.
            flow_share = max(flow_counts.values()) / sum(flow_counts.values())
            point_share = concentration(point_counts)
            rows.append(dict(station=ordinal, span_us=stamp-instants[0][0],
                             session_dispersion=1-flow_share, point_concentration=point_share,
                             singleton_share=sum(n == 1 for n in flow_counts.values()) / sum(flow_counts.values()),
                             unique_points=sum(key is not None for key in point_counts),
                             label=next(iter(truth)) if len(truth)==1 else 'MIXED'))
            instants = []
        tails += len(instants)
    return rows,tails


def fit_station(rows, calibration, alpha=.05):
    """Threshold the larger of within-station point concentration and turnover."""
    def matrix(data):
        return np.array([[r['session_dispersion'], r['point_concentration']] for r in data
                         if r['point_concentration'] is not None],float)
    x=matrix(rows)
    if x.ndim!=2 or len(x)<5:
        raise ValueError('Insufficient station data')
    # Both columns are fractions. The floor preserves a finite uncertainty
    # margin for constant features in a small single-session training sample.
    center=np.median(x,axis=0)
    scale=np.maximum(np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0), 1/WIDTH)
    spec=dict(center=center.tolist(),scale=scale.tolist())
    held=matrix(calibration)
    if not len(held):
        raise ValueError('No station calibration windows')
    return dict(spec, cutoff=normal_limit(np.max((held-center)/scale,axis=1),alpha))


def station_score(row,spec):
    if row['point_concentration'] is None:
        return None
    v=np.array([row['session_dispersion'],row['point_concentration']])
    return float(np.max((v-spec['center'])/spec['scale']))


def corroborate_station(row, spec, breadth_floor):
    """A routine handover or a busy point alone is weak station evidence."""
    if row['point_concentration'] is None:
        return None
    v = np.array([row['session_dispersion'], row['point_concentration']])
    unusual_sessions, unusual_point = (v - spec['center']) / spec['scale'] > spec['cutoff']
    fragmented = unusual_sessions and row['singleton_share'] > .5
    narrow = unusual_point and 0 < row['unique_points'] < breadth_floor
    return bool(fragmented or narrow)


def capture_views(path, label=None):
    runs,meta=pcap_runs(path,path.stem,flood=True)
    stations={f['group']:next((a for a,p in f['endpoints'] if p==2404), None) for f in meta['flows']}
    events=((stations[group],round(e['time']*1e6),group,point_keys(e['type_id'],[o['ioa'] for o in e['objects']]),label)
            for group,seq in runs for e in seq)
    station,tail=station_rows(events)
    shape=attach_concentration(runs,timing_rows(runs,'sender_shape'))
    return shape,station,tail


def screen(shape,station,profile):
    if profile['schema'] not in {'normal-support-v2', 'normal-support-v3'} or profile['width']!=WIDTH:
        raise ValueError('Wrong reference schema')
    informative=informative_windows(shape)
    m=NormalShape(**profile['connection'])
    scores=m.scores([r['features'] for r in informative]) if informative else []
    a=[]
    for row, score in zip(informative,scores):
        share=row.get('point_concentration')
        flag=bool(score>m.cutoff)
        corroborated=None if share is None else flag and share>profile['point_cutoff']
        a.append(dict(group=row['group'],score=float(score),flag=flag,point_concentration=share,
                      corroborated=corroborated))
    b=[]
    for row in station:
        s=station_score(row,profile['station'])
        confirmed = (corroborate_station(row,profile['station'],profile['breadth_floor'])
                     if profile['schema']=='normal-support-v3' else None)
        b.append(dict(row,score=s,flag=None if s is None else s>profile['station']['cutoff'],
                      corroborated=confirmed))
    return dict(connection=a, station=b,zero_span_excluded=len(shape)-len(informative))
