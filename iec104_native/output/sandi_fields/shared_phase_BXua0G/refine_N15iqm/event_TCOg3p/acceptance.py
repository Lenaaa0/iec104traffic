"""Compare candidate offline capture(s) to held-out aggregate IEC-104 events."""
import argparse,csv,json,pickle
from collections import Counter
from pathlib import Path
import numpy as np
from reference import decode

def norm(h):
    total=sum(h.values())
    return Counter({k:v/total for k,v in h.items()}) if total else Counter()
def mix(histograms):
    acc=Counter(); n=0
    for h in histograms:
        if h: acc.update(norm(h));n+=1
    return norm(acc)
def tv(a,b):return max(0.,1.-sum(min(v,b.get(k,0)) for k,v in a.items()))
def w1(a,b):
    xs=sorted(a.keys()|b.keys());delta=0.;area=0.
    for x,y in zip(xs,xs[1:]):
        delta+=a.get(x,0)-b.get(x,0);area+=(y-x)*abs(delta)
    return float(area)
def metrics(flows):
    flows=list(flows)
    return dict(headers=mix(f['header'] for f in flows),counts=norm(Counter(f['n'] for f in flows)),
                windows=mix(f['windows'] for f in flows))
def compare(lhs,rhs):
    return {k:(tv(lhs[k],rhs[k]) if k=='headers' else w1(lhs[k],rhs[k])) if lhs[k] and rhs[k] else None for k in lhs}
def denominators(flows):
    flows=list(flows)
    return dict(tcp_flows=len(flows),positive_flows=sum(f['n']>0 for f in flows),asdu=sum(f['n'] for f in flows),
                full_seconds=sum(sum(f['windows'].values()) for f in flows),
                partial_events=sum(f['partial'] for f in flows))
def make_thresholds(ref):
    result={}
    for s,part in ref.items():
        tr=metrics(part['train'].values()); va=metrics(part['validation'].values())
        result[s]=compare(tr,va)
    return result
def grade(ref,limits,s,candidates):
    obs=metrics(candidates);gold=metrics(ref[s]['test'].values())
    distances=compare(obs,gold)
    return {k:dict(distance=d,limit=limits[s][k],status=('unmeasurable' if d is None or limits[s][k] is None else
                  ('pass' if d<=limits[s][k]+1e-10 else 'fail'))) for k,d in distances.items()}
def load_reference(path):
    # Portable aggregate tables contain no raw packets or endpoints.
    document=json.loads(path.read_text())
    return {s:{split:{i:dict(n=f['n'],partial=f['partial'],
            header=Counter({tuple(k):n for k,n in f['header']}),
            windows=Counter({int(k):n for k,n in f['windows']})) for i,f in group.items()}
            for split,group in parts.items()} for s,parts in document.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('reference.json'))
    parser.add_argument('--tshark-root',type=Path,help='Wireshark prefix containing bin/tshark')
    parser.add_argument('--format',choices=('pcap','headers'),default='pcap')
    parser.add_argument('--length-origin',choices=('given','generated','observed'),default=None,
                        help='Provenance of the total ASDU count: default given for header CSV and observed for PCAP')
    parser.add_argument('--time-origin',choices=('given','generated','observed'),default='observed')
    parser.add_argument('--scene',choices=('site_normal','lab_flood'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('captures',type=Path,nargs='+',help='PCAP files or one header CSV per flow, including empty flows')
    args=parser.parse_args()
    if args.format=='pcap' and args.tshark_root is None:parser.error('--tshark-root is required for pcap')
    ref=load_reference(args.reference)
    candidates=[]; checks=[]
    for path in args.captures:
        if args.format=='pcap':
            group,a=decode(path,args.tshark_root)
            candidates+=list(group.values());checks.append(a)
        else:
            with path.open(encoding='utf-8-sig',newline='') as fp:
                reader=csv.DictReader(fp)
                from reference import FIELDS
                if not set(FIELDS)<=set(reader.fieldnames or []):raise ValueError('Missing ASDU header columns')
                h=Counter(tuple(int(r[f]) for f in FIELDS) for r in reader)
            candidates.append(dict(header=h,n=sum(h.values()),windows=Counter(),partial=0))
    test=grade(ref,make_thresholds(ref),args.scene,candidates)
    count_origin=args.length_origin or ('given' if args.format=='headers' else 'observed')
    if count_origin=='given':
        test['counts'].update(observed_distance=test['counts']['distance'],distance=None,status='unmeasurable',reason='externally supplied flow lengths')
    if args.format=='pcap' and args.time_origin=='given':
        test['windows'].update(observed_distance=test['windows']['distance'],distance=None,status='unmeasurable',reason='externally supplied times')
    if args.format=='headers':test['windows']['reason']='timestamps unavailable'
    coverage=denominators(candidates)
    if args.format=='headers':coverage.update(full_seconds=None,partial_events=None)
    passed=all(v['status']=='pass' for v in test.values())
    report={'scene':args.scene,'coverage':coverage,'checks':checks,'test':test,'full_pass':passed,
            'length_origin':count_origin,'time_origin':args.time_origin if args.format=='pcap' else None,
            'autonomous_pass':passed and count_origin=='generated' and args.format=='pcap' and args.time_origin=='generated'}
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__': main()
