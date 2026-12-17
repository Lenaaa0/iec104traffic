"""Check an archived verbose instruction receipt against a hashed offline evaluation."""
import argparse
import json
from pathlib import Path
from iec104_native.evaluation.semantic import file_sha256


def audit(entry, quality, digest):
    expected_hash = quality.get('input_sha256', quality.get('sha256'))
    if expected_hash != digest:
        raise ValueError('The capture and quality result differ')
    task = entry['result']['task']
    actual = entry['result']['params']
    explicit = entry.get('evidence') or {}
    prediction = entry.get('model_query')
    corrected = {}
    if isinstance(prediction, dict):
        for key, value in explicit.items():
            if prediction.get(key) != value:
                corrected[key] = dict(model=prediction.get(key), requested=value,
                                      resolved=actual.get(key, task.split('.')[-1] if key=='type' else None))
    state = ('missing' if not isinstance(prediction, dict)
             else 'disagreement' if corrected else 'agrees_with_explicit_fields')
    checks = {}

    def check(key, wanted, seen):
        checks[key] = dict(requested=wanted, observed=seen,
                           matched=None if seen is None else wanted==seen)

    if task in ('iec104.normal','iec104.flood'):
        if 'packets' in explicit:
            count = explicit['packets']
            if explicit.get('scope') == 'each':
                count *= explicit.get('sessions',1)
            check('packets', count, quality['protocol']['packet_count'])
        if 'sessions' in explicit:
            check('sessions', explicit['sessions'], quality['protocol']['tcp_flows'])
    elif task == 'iec104.portscan':
        # Counts from the existing file only. A probe count cannot establish
        # unique port coverage. Multi-target details are not in this report.
        if 'ports' in explicit:
            requested = explicit['ports']
            supported = (quality['target_count']==1 and actual.get('targets',1)==1
                         and actual.get('rounds',1)==1)
            check('distinct_ports', requested, quality['distinct_destination_ports'] if supported else None)
        if 'targets' in explicit:
            check('targets', explicit['targets'], quality['target_count'])
    else:
        raise ValueError('Unsupported archived task')
    flags = [v['matched'] for v in checks.values()]
    status = ('mismatch' if False in flags else 'insufficient_evidence' if not flags or None in flags
              else 'matched')
    return dict(task=task, sha256=digest, model_state=state, discrepancies=corrected,
                count_status=status, checks=checks,
                scope='Explicit count fields only. Does not change protocol validation or the capture.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('log','quality','pcap','out'):
        parser.add_argument('--'+name,type=Path, required=True)
    args = parser.parse_args()
    log = args.log.read_text()
    entry = json.loads(log[log.rindex('{\n  "instruction":'):])
    result = audit(entry, json.loads(args.quality.read_text()), file_sha256(args.pcap))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
    print(result['task'],result['model_state'],result['count_status'])


if __name__=='__main__':
    main()
