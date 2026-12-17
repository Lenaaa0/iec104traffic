"""Read-only postconditions for offline data. No changes to packets or sampler."""
from collections import Counter, defaultdict
from pathlib import Path

from .evaluation.semantic import file_sha256


def scan_counts(observations, params, explicit):
    """Do not use the number of capture rows as distinct coverage."""
    by_target = defaultdict(Counter)
    for group, category in observations:
        by_target[group][category] += 1
    records = sum(sum(counts.values()) for counts in by_target.values())
    counts = [len(c) for c in by_target.values()]
    targets = params['targets']
    per_target = params['scope'] == 'each'
    total = params['ports'] * (targets if per_target else 1)
    expected = total * params['rounds']
    checks = dict(record_budget=records == expected, target_count=len(counts) == targets)
    # Rounds and observed segments need not correspond. Do not invent round
    # boundaries from pauses or claim global port uniqueness across hosts.
    if 'ports' in explicit:
        if params['rounds'] != 1:
            checks['distinct_per_round'] = None
        elif per_target:
            checks['distinct_per_target'] = len(counts)==targets and all(
                n==params['ports'] for n in counts)
        elif targets == 1:
            checks['distinct_ports'] = len(counts)==1 and counts[0] == total
        else:
            checks['distinct_target_port_pairs'] = sum(counts) == total
    return dict(records=records, distinct_per_target=counts,
                distinct_global=len(set().union(*by_target.values())),
                repeated_within_target=records-sum(counts), checks=checks)


def status(checks):
    if any(v is False for v in checks.values()):
        return 'mismatch'
    if not checks or any(v is None for v in checks.values()):
        return 'insufficient_evidence'
    return 'matched'


def verify_capture(path, request, known, model_query, report):
    from scapy.all import IP, TCP, PcapReader
    from .evaluation.canonical import pcap_runs
    from .offline_descriptors import summarize_windows
    path = Path(path)
    digest = file_sha256(path)
    task = request['task']
    params = request['params']
    explicit = known or {}
    model_matches = isinstance(model_query, dict)
    conflicts = {}
    if model_matches:
        conflicts = {k:dict(model=model_query.get(k), requested=v)
                     for k,v in explicit.items() if model_query.get(k) != v}
    source = 'unavailable' if not model_matches else 'corrected' if conflicts else 'agrees'
    result = dict(schema='offline-delivery-v1',sha256=digest,model_status=source,
                  explicit_disagreements=conflicts,task=task)
    if task == 'iec104.portscan':
        with PcapReader(str(path)) as reader:
            counts = scan_counts(((p[IP].dst,int(p[TCP].dport)) for p in reader),params,explicit)
        checks = counts['checks']
        checks['report_count'] = counts['records'] == report['probes']
        checks['report_distinct'] = counts['distinct_global'] == report['distinct_dst_ports']
        result.update(counts)
    elif task == 'iec104.flood':
        with PcapReader(str(path)) as reader:
            sizes = Counter((p[IP].src,p[IP].dst,p[TCP].sport,p[TCP].dport) for p in reader)
        runs, meta = pcap_runs(path,path.stem,flood=True)
        summary = summarize_windows(runs)
        observed = Counter(event['type_id'] for _,events in runs for event in events)
        declared = Counter()
        for item in report['field_sampling']:
            declared.update({int(k):v for k,v in item['output_coverage']['emitted_type_counts'].items()})
        checks = dict(budgets=list(sizes.values()) == report['budgets'],
                      packet_count=sum(sizes.values()) == meta['packets'] == report['validation']['packets'],
                      only_recorded_senders=bool(sizes) and all((b,a,d,c) not in sizes for a,b,c,d in sizes),
                      type_counts=bool(observed) and declared==observed,
                      all_streams_seen=len(meta['flows']) == len(sizes))
        if 'packets' in explicit:
            checks['requested_packets'] = meta['packets']==explicit['packets']
        result.update(records=meta['packets'],observed_types=dict(observed),
                      coverage='single_type' if len(observed)==1 else 'multiple_types',
                      observed_i_apdus=sum(observed.values()),summary=summary,checks=checks)
    elif task == 'iec104.normal':
        result['checks'] = dict(verified=report.get('verified') is True,
                                counts=report['request']==params)
    else:
        raise ValueError('Unknown task')
    if file_sha256(path) != digest:
        raise ValueError('Capture changed while auditing')
    result['status'] = status(result['checks'])
    return result
