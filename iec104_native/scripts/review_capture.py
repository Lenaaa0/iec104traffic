"""Re-read an offline PCAP, retaining v3 evidence and separate review decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from iec104_native.connection_review import connection_votes
from iec104_native.evaluation.semantic import file_sha256
from iec104_native.normal_support import capture_views, screen
from iec104_native.scripts.score_offline import informative_windows
from iec104_native.scripts.review_station import review as review_station


def summarize(flags):
    usable = [v for v in flags if v is not None]
    return dict(windows=len(usable), unscored=len(flags)-len(usable),
                flagged=sum(usable) if usable else None,
                status='scored' if usable else 'insufficient_evidence')


def review_views(shape, stations, profile, station_model, connection_model, digest, capture_digest):
    evidence = screen(shape, stations, profile)
    evidence.update(profile_sha256=digest, sha256=capture_digest)
    station = review_station(evidence, profile, station_model, digest)
    features = [r['features'] for r in informative_windows(shape)]
    votes = connection_votes(features, connection_model, digest)
    if len(votes) != len(evidence['connection']):
        raise ValueError('Review and baseline window counts differ')
    for row, n in zip(evidence['connection'], votes):
        row.update(normal_reference_votes=int(n), time_priority=bool(row['flag'] and n >= 3))
    for row, decision in zip(evidence['station'], station['decisions']):
        row.update(priority=decision['priority'], reason=decision['reason'])
    summaries = {}
    for view, fields in (('connection', ('flag', 'corroborated', 'time_priority')),
                         ('station', ('flag', 'corroborated', 'priority'))):
        summaries[view] = {field: summarize([r[field] for r in evidence[view]]) for field in fields}
    evidence.update(summary=summaries,
                    scope='Offline review. Retain all v3 flags. Priority is not a probability or a verdict.')
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pcap', type=Path)
    for opt in ('profile', 'station-model', 'connection-model', 'out'):
        parser.add_argument('--'+opt, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output path')
    sources = [p.read_bytes() for p in (args.profile, args.station_model, args.connection_model)]
    base, station, connection = [sha256(data).hexdigest() for data in sources]
    capture = file_sha256(args.pcap)
    a, b, tail = capture_views(args.pcap)
    report = review_views(a, b, *(json.loads(data) for data in sources), base, capture)
    if file_sha256(args.pcap) != capture:
        raise ValueError('Capture changed during scoring')
    report.update(station_model_sha256=station, connection_model_sha256=connection,
                  unused_station_instants=tail)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write('\n')
    print(report['summary'])


if __name__ == '__main__':
    main()
