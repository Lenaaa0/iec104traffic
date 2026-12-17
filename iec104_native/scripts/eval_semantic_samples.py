"""Repeatable scoring of existing samples and mutations of their actual bytes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from scapy.all import IP, TCP, Raw, rdpcap, wrpcap
from iec104_native.evaluation.semantic import evaluate_pcap


def run(out, directories):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];paths=sorted(p for d in directories for p in Path(d).glob('*.pcap'))
    if not paths:raise ValueError('No input PCAPs')
    for p in paths:
        r=evaluate_pcap(p)
        (out/(p.stem+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
        rows.append(dict(file=str(p),sha256=r['sha256'],semantic=r['semantic'],interaction=r['interaction'],
                         coverage=r['coverage'],message_types=r['message_types'],asdu_types=r['asdu_types'],
                         acceptance=r['acceptance'],errors=dict(Counter(x['rule'] for x in r['errors']))))
    (out/'existing_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    mutations=[]
    for stem,mode in [('normal-927','cot'),('normal-927','sequence'),('normal-927','gi_confirmation'),('flood_1s_3000','cot')]:
        source=next((p for p in paths if p.stem==stem),None)
        if source is None:raise ValueError(f'Missing mutation source {stem}')
        before=hashlib.sha256(source.read_bytes()).hexdigest()
        packets=list(rdpcap(str(source)));found=False
        for number,p in enumerate(packets,1):
            if TCP not in p:continue
            raw=bytearray(bytes(p[TCP].payload));off=0
            while off+6<=len(raw) and raw[off]==104:
                end=off+2+raw[off+1]
                if end>len(raw):break
                if not raw[off+2]&1:
                    tid,cot=raw[off+6],raw[off+8]&63
                    if mode=='gi_confirmation' and tid==100 and cot==10:
                        raw[off+8]=(raw[off+8]&192)|7;found=True;expected='duplicate_confirmation'
                    elif mode=='cot' and tid in (1,9,13,30,34,36):
                        raw[off+8]=(raw[off+8]&192)|6;found=True;expected='type_cot'
                    elif mode=='sequence':
                        ns=(int.from_bytes(raw[off+2:off+4],'little')>>1)+7
                        raw[off+2:off+4]=((ns%32768)*2).to_bytes(2,'little');found=True;expected='send_sequence'
                    if found:break
                off=end
            if found:
                p[TCP].remove_payload();p=p/Raw(bytes(raw))
                del p[TCP].chksum
                if IP in p:del p[IP].chksum;del p[IP].len
                packets[number-1]=p;break
        if not found:raise AssertionError((source,mode))
        dest=out/(stem+'-mutated-'+mode+'.pcap');wrpcap(str(dest),packets)
        r=evaluate_pcap(dest);assert expected in {x['rule'] for x in r['errors']}
        assert hashlib.sha256(source.read_bytes()).hexdigest()==before
        (out/(dest.stem+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
        mutations.append(dict(source=str(source),source_sha256=before,output=str(dest),changed_packet=number,
                              expected_rule=expected,detected=True,semantic=r['semantic'],interaction=r['interaction']))
    (out/'mutation_summary.json').write_text(json.dumps(mutations,ensure_ascii=False,indent=2)+'\n')
    return dict(existing=len(rows),mutations=len(mutations),all_existing_semantic_over_90=all(r['acceptance']['semantic_over_90'] for r in rows))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--directories',nargs='+',default=['reports/shared_scene_integration_2026-12-08','output/e2e_shared_demo_20261208_sEKyL6'])
    a=ap.parse_args();print(json.dumps(run(a.out,a.directories),ensure_ascii=False))
