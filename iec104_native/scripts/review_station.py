"""Write a separate offline review report from an existing v3 screen."""
import argparse
import json
from pathlib import Path

from iec104_native.evaluation.semantic import file_sha256
from iec104_native.station_review import review_station, validate_review


def review(screen, profile, model, digest):
    validate_review(model, digest)
    if screen['profile_sha256'] != digest:
        raise ValueError('The screen and reference profile differ')
    rows = []
    for i, row in enumerate(screen['station']):
        decision = review_station(row, profile, model)
        if row['corroborated'] != decision['original']:
            raise ValueError('Cannot reproduce the original decision')
        rows.append(dict(index=i, **decision))
    usable = [r for r in rows if r['priority'] is not None]
    return dict(sha256=screen['sha256'], profile_sha256=digest,
                status='reviewed' if usable else 'insufficient_evidence',
                windows=len(usable), unscored=len(rows)-len(usable),
                original=sum(r['original'] for r in usable) if usable else None,
                priority=sum(r['priority'] for r in usable) if usable else None,
                decisions=rows,
                scope='Offline triage only. Lower priority does not establish normal behavior.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('screen', 'profile', 'model', 'out'):
        p.add_argument('--'+arg, required=True, type=Path)
    args = p.parse_args()
    data = [json.loads(f.read_text()) for f in (args.screen, args.profile, args.model)]
    report = review(*data, file_sha256(args.profile))
    report.update(model_sha256=file_sha256(args.model), screen_sha256=file_sha256(args.screen))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write('\n')
    print({k: v for k,v in report.items() if k in ('status','windows','original','priority')})


if __name__ == '__main__':
    main()
