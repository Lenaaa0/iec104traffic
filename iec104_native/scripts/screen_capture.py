"""Offline anomaly screens for an existing normal-reference profile."""
import argparse
from pathlib import Path
import json
from iec104_native.normal_support import capture_views,screen
from iec104_native.evaluation.semantic import file_sha256


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pcap',type=Path)
    ap.add_argument('--profile',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.resolve() in {args.profile.resolve(),args.pcap.resolve()}:
        ap.error('Choose a new report path')
    h=file_sha256(args.pcap)
    profile=json.loads(args.profile.read_text())
    a,b,tail=capture_views(args.pcap)
    result=screen(a,b,profile)
    assert h==file_sha256(args.pcap)
    result.update(sha256=h,profile_sha256=file_sha256(args.profile),unused_station_instants=tail,
                  scope='Research only. Outliers relative to a synthetic normal baseline are not proof of attack.')
    result['summary']={}
    for view in ('connection','station'):
        flags=[row['flag'] for row in result[view] if row['flag'] is not None]
        result['summary'][view]=dict(windows=len(flags),flagged=sum(flags) if flags else None,
                                     status='scored' if flags else 'insufficient_evidence')
    for view, name in [('connection','connection_with_point_evidence'), ('station','station_corroborated')]:
        corroborated=[r['corroborated'] for r in result[view] if r['corroborated'] is not None]
        result['summary'][name]=dict(
            windows=len(corroborated),flagged=sum(corroborated) if corroborated else None,
            status='scored' if corroborated else 'insufficient_evidence')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result['summary'])


if __name__=='__main__':
    main()
