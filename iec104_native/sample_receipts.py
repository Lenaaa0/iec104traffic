"""Descriptive accounting of already selected offline samples. No sampling logic."""
from collections import Counter


def probe_summary(plans):
    """Never join timing runs or count the first timestamp as a gap across targets."""
    sizes, targets = [], []
    for plan in plans:
        if not plan:
            continue
        n = 0
        start = len(sizes)
        for gap, _ in plan:
            if n and gap >= 1_000_000:
                sizes.append(n)
                n = 0
            n += 1
        sizes.append(n)
        distinct = len({p for _,p in plan})
        targets.append(dict(probes=len(plan), distinct_ports=distinct, repeated_probes=len(plan)-distinct,
                            observed_segments=len(sizes)-start))
    return dict(unit='probe records, not unique ports', by_target=targets, segment_sizes=sizes,
                target_port_pairs=sum(t['distinct_ports'] for t in targets),
                observed_segments=len(sizes), pause_boundaries=len(sizes)-len(targets),
                definition='split at target changes and pauses >=1s; request rounds multiply record counts')


def sender_summary(selected, regimes):
    """Separate emitted APDUs from latent record budgets and training support."""
    types = Counter(f[1] for (direction,frames), *_ in selected if direction for f in frames if f[0]=='I')
    support = set().union(*(r['types'] for r in regimes))
    return dict(emitted_packets=len(selected), emitted_i_apdus=sum(types.values()),
                emitted_type_counts=dict(types), supported_training_types=sorted(support),
                unobserved_training_types=sorted(support-types.keys()),
                scope='one output connection; supported training types are not a required per-session mix')
