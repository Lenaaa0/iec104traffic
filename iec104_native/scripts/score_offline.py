"""Reproducible offline timing classifier for closed IEC-104 evaluation PCAPs.

Only integer-indexed JSON decision trees are consumed. No model code or
pickled objects are loaded. Scores refer to the benchmark's balanced classes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from iec104_native.downstream_calibration import ScoreCalibration
from iec104_native.evaluation.canonical import pcap_runs
from iec104_native.evaluation.hard_utility import timing_rows
from iec104_native.evaluation.semantic import file_sha256


def tree_scores(tree, x):
    data = np.asarray(x, dtype=np.float32)
    if data.ndim!=2 or data.shape[1]!=9 or not np.isfinite(data).all():
        raise ValueError('Expected nine finite timing features per observation')
    nodes=np.zeros(len(data),dtype=int)
    left,right,feature,cut,prob = map(np.asarray, tree)
    if not 0<len(left)<=127 or any(a.shape!=left.shape for a in (right,feature,cut,prob)):
        raise ValueError('Invalid decision tree')
    if np.any((prob<0)|(prob>1)) or not np.isfinite(prob).all() or not np.isfinite(cut).all():
        raise ValueError('Invalid score or threshold')
    for _ in range(7):
        active=np.flatnonzero(left[nodes]>=0)
        if not len(active):
            return prob[nodes]
        at=nodes[active]
        cols=feature[at]
        if np.any((cols<0)|(cols>=9)):
            raise ValueError('Invalid feature index')
        new=np.where(data[active,cols]<=cut[at],left[at],right[at])
        if np.any((new<0)|(new>=len(left))):
            raise ValueError('Invalid tree child')
        nodes[active]=new
    raise ValueError('Tree depth exceeds the published model')


def predict(model, x, mode):
    if model['schema']!='offline-timing-v1' or model['task'] not in ('sender_shape','sender_timing'):
        raise ValueError('Unsupported offline model')
    if mode not in ('synthetic','calibrated','mixed'):
        raise ValueError('Unsupported scoring mode')
    forests=model['mixed' if mode=='mixed' else 'synthetic']
    if len(forests)!=3 or any(len(f)!=100 for f in forests):
        raise ValueError('Expected the frozen three-forest ensemble')
    scores=np.mean([np.mean([tree_scores(tree,x) for tree in forest],axis=0)
                    for forest in forests],axis=0)
    if mode=='calibrated':
        model=ScoreCalibration(**model['calibration'])
        return model.predict_proba(scores),model.threshold
    return scores,.5


def informative_windows(rows):
    """The 7th feature is the fraction of zero gaps in a timing window."""
    return [row for row in rows if row['features'][6] < 1.]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcap',type=Path)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--mode',choices=('calibrated','mixed','synthetic'),default='calibrated')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.resolve() in (a.pcap.resolve(),a.model.resolve()):
        ap.error('Choose a separate output path')
    model=json.loads(a.model.read_text())
    before=file_sha256(a.pcap)
    runs,_=pcap_runs(a.pcap,a.pcap.stem,flood=True)
    raw=timing_rows(runs,model['task'])
    rows=informative_windows(raw)
    status='scored' if rows else ('no_time_span' if raw else 'insufficient_contiguous_server_I_frames')
    result=dict(input_sha256=before,model_sha256=file_sha256(a.model),task=model['task'],mode=a.mode,
                status=status, zero_span_abstentions=len(raw)-len(rows),
                rows=len(rows),width=32,maximum_per_connection=64,observations=[],
                scope='SANDI retrospective offline benchmark only. Balanced class prior. Cross-source validation failed.',
                warning='Do not use for operational alarms. No decision for a window with zero elapsed time.')
    if rows:
        scores,t=predict(model,[r['features'] for r in rows],a.mode)
        result.update(threshold=t,called_flood=int(sum(scores>=t)))
        result['observations']=[dict(group=row['group'],score=float(p),predicted_flood=bool(p>=t))
                                for row,p in zip(rows,scores)]
    if file_sha256(a.pcap)!=before:
        raise ValueError('Input changed during evaluation')
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['status'],len(rows),result.get('called_flood'))

if __name__=='__main__':
    main()
