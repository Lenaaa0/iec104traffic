"""Evaluate arbitrary offline scan captures. Old default paths remain supported."""
import argparse
import json
from pathlib import Path
from iec104_native.evaluation.scan import evaluate_scan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcaps', nargs='*', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--packets', type=int)
    ap.add_argument('--targets', type=int)
    ap.add_argument('--tshark')
    a = ap.parse_args()
    paths = a.pcaps or [p for mode in ('empirical', 'rule', 'model')
                        if (p := Path(f'output/portscan-{mode}-5000.pcap')).exists()]
    if not paths:
        ap.error('No PCAPs found')
    if a.out.resolve() in {p.resolve() for p in paths}:
        ap.error('Output must not overwrite input')
    expected = a.packets if a.pcaps or a.packets is not None else 5000
    rows = []
    for path in paths:
        row = evaluate_scan(path, expected, a.targets, a.tshark)
        row['mode'] = None if a.pcaps else path.stem.split('-')[1]
        rows.append(row)
        print(path.name, row['status'], row['packets'], row['distinct_destination_ports'])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
