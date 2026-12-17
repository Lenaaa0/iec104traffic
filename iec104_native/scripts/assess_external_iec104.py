"""External-source portability audit. No claim of same-distribution flood realism."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
from iec104_native.evaluation.semantic import evaluate_pcap,file_sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--view',choices=['qtester','iecserver1'],default='qtester');args=ap.parse_args()
    root=Path('/root/autodl-tmp/users/zln/data/iec104_external_uowm')
    out=Path('reports/evaluation_v3_2026-12-11');out.mkdir(parents=True,exist_ok=True)
    archive=root/'m_sp_na_1_DoS.7z'
    assert hashlib.md5(archive.read_bytes()).hexdigest()=='6b5747455eeda9bef97a7d1ea76a1185'
    pcaps=list((root/'extracted').rglob(f'*{args.view}_iec104_only.pcap'));assert len(pcaps)==1
    path=pcaps[0]
    label_audit=[]
    for p in (root/'extracted').rglob('*.csv'):
        with p.open(newline='',encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        keys=list(rows[0]) if rows else [];labels=[k for k in keys if 'label' in k.lower()]
        label_audit.append(dict(file=str(p),sha256=file_sha256(p),rows=len(rows),label_columns={k:dict(Counter(r[k] for r in rows)) for k in labels},
            note='flow-aggregation labels not automatically promoted to per-packet truth; no timestamp/IP joining guessed'))
    print('evaluating external capture',path,flush=True)
    r=evaluate_pcap(path)
    counts=Counter();endpoints={f['flow']:f['endpoints'] for f in r['flows']}
    for m in r['messages']:
        if m.get('asdu'):
            sender=endpoints[m['flow']][m['direction']]
            counts[f"{'server_to_peer' if sender[1]==2404 else 'peer_to_server'}:Type{m['asdu']['type_id']}"]+=1
    attacker_ips={'192.168.1.27','192.168.1.28','192.168.1.29'}
    attack_flows={f['flow'] for f in r['flows'] if any(ep[0] in attacker_ips for ep in f['endpoints'])}
    attack_messages=[m for m in r['messages'] if m['flow'] in attack_flows and m.get('asdu')]
    from iec104_native.evaluation.semantic import metric
    attack_view=dict(topology_source='published archive topology PNG',attacker_ips=sorted(attacker_ips),connections=len(attack_flows),I_messages=len(attack_messages),asdu_types=dict(Counter(m['asdu']['type_id'] for m in attack_messages)),semantic=metric(m['status'] for m in attack_messages),note='Connections selected from published attacker roles, not blanket capture labels; still not proof every packet causes harm')
    result=dict(view=args.view,attacker_connections=attack_view,dataset=json.loads((out/'external_source.json').read_text()),archive_sha256=file_sha256(archive),pcap=str(path),pcap_sha256=r['sha256'],
        selection=json.loads((root/'selection.json').read_text()),independent_dataset_sources=1,attack_episodes=1,packet_count=r['packet_count'],tcp_flows=r['tcp_flows'],
        asdu_types=r['asdu_types'],direction_type_counts=dict(counts),semantic=r['semantic'],interaction=r['interaction'],coverage=r['coverage'],
        error_rules=dict(Counter(x['rule'] for x in r['errors'])),unknown_rules=dict(Counter(x['rule'] for x in r['unknowns'])),
        wire=r['transport_integrity']['summary'],site_semantics=r['site_semantics'],label_audit=label_audit,
        first_errors=r['errors'][:50],
        scope='external attack-episode capture; new evaluation-only source, not model training; cannot pool with SANDI same-scene fidelity or count seven servers as seven independent attack experiments')
    (out/f'external_{args.view}_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (out/f'external_{args.view}_errors.json').write_text(json.dumps(dict(errors=r['errors'],unknowns=r['unknowns']),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('DONE',r['packet_count'],r['tcp_flows'],r['semantic'],flush=True)

if __name__=='__main__':main()
