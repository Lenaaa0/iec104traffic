"""Persist evaluator positive/negative controls and rule-to-test evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
from scapy.all import IP,TCP,wrpcap
from iec104_native.scripts.accept_semantic import case_definitions,packets,apdu,u,base_events,changed
from iec104_native.evaluation.semantic import evaluate_pcap
from iec104_native.evaluation.registry import RULES


def controls():
    cases={n:dict(packets=p,expected_rule=rule,mode=mode,kwargs={}) for n,(p,rule,mode) in case_definitions().items()}
    cases['bad_clock_response']['kwargs']['profile']={'clock_response':'echo'}
    cases['bad_clock_response']['mode']='configured_bad'
    def add(name,ps,rule=None,mode='bad',**kw):cases[name]=dict(packets=ps,expected_rule=rule,mode=mode,kwargs=kw)
    add('no_business_evidence',packets([(0,u(7)),(1,u(11))]),mode='insufficient')
    add('short_asdu_header',packets([(1,b'\x68\x04\0\0\0\0')],False),'asdu_header')
    add('zero_objects',packets([(1,apdu(0,0,vsq=0))],False),'object_count')
    add('system_command_sq',packets([(0,apdu(0,0,100,6,b'\x14',ioa=0,vsq=129))],False),'system_command_vsq')
    add('negative_request_flag',packets([(0,apdu(0,0,100,6|64,b'\x14',ioa=0))],False),'negative_request')
    add('common_address_zero',packets([(1,apdu(0,0,ca=0))],False),'common_address')
    add('sequential_ioa_overflow',packets([(1,apdu(0,0,body=b'\0\0',ioa=0xffffff,vsq=130))],False),'ioa_overflow')
    clock=struct.pack('<H5B',12345,20|64,10,8,12,26)
    add('reserved_time_bit',packets([(1,apdu(0,0,30,3,b'\0'+clock))],False),'time_reserved')
    add('reserved_i_control',packets(changed(base_events(),4,4,3)),'apci_reserved')
    add('valid_clock_device_time',packets(changed(base_events(),7,-3,9)),mode='good')
    e=base_events();add('valid_testfr',packets(e[:-2]+[(0,u(67)),(1,u(131))]+e[-2:]),mode='good')
    s=lambda nr:b'\x68\x04\x01\0'+struct.pack('<H',nr*2)
    add('valid_delayed_and_duplicate_ack',packets([(0,u(7)),(1,u(11)),(1,apdu(0,0)),(1,apdu(1,0)),(1,apdu(2,0)),(0,s(1)),(0,s(1)),(0,s(3)),(0,u(19)),(1,u(35))]),mode='good')
    e=base_events()[:5]+[(0,apdu(1,2,100,8,b'\x14',ioa=0)),(1,apdu(2,2,100,9,b'\x14',ioa=0)),(0,u(19)),(1,u(35))]
    add('valid_deactivation',packets(e),mode='good')
    ps=packets([(1,apdu(0,0))],False);ps[0][TCP].chksum=0
    add('wire_bad_checksum',ps,'tcp_checksum','wire_bad')
    ps=packets(base_events());ps=[p for p in ps if not(p[TCP].sport==2404 and bytes(p[TCP].payload))]
    add('missing_entire_peer_payload',ps,'tcp_gap','unknown')
    ps=packets(base_events()[:3]+[(1,apdu(0,1))])[:-4];ps[-1].time+=2
    add('configured_timeout',ps,'transaction_timeout','bad',profile={'transaction_timeout_s':1})
    add('resource_ceiling',packets([(1,apdu(i,0)) for i in range(10)],False),'resource_limit','unknown',max_flow_bytes=35)
    add('explicit_device_incompatibility',packets([(1,apdu(0,0))],False),mode='profile_bad',profile={'allowed_cot':{'1':[1]}})
    return cases


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[];rule_evidence={key:dict(positive=[],negative=[],unknown=[]) for key in RULES}
    for name,c in controls().items():
        p=args.out/(name+'.pcap');wrpcap(str(p),c['packets']);r=evaluate_pcap(p,capture_mode='synthetic',**c['kwargs'])
        mode=c['mode'];target=c['expected_rule'];codes={x['rule'] for x in r['diagnostics']}
        if mode in ('good','sender','partial'):
            assert not r['errors'],(name,r['errors']);assert r['semantic']['rate_percent']==100
        if mode=='good':assert r['interaction']['rate_percent']==100
        if mode=='sender':assert r['interaction']['rate_percent'] is None
        if mode in ('bad','configured_bad'):assert target in {x['rule'] for x in r['errors']},(name,target,r['errors'])
        if mode=='unknown':assert target in codes and not r['acceptance']['eligible'],name
        if mode=='insufficient':assert not r['acceptance']['eligible']
        if mode=='wire_bad':assert r['transport_integrity']['by_rule'][target]['failed'] and not r['acceptance']['eligible']
        if mode=='profile_bad':assert not r['external_profile']['all_requirements_met'] and r['semantic']['rate_percent']==100
        for key,m in r['rule_inventory'].items():
            if m['passed']:rule_evidence[key]['positive'].append(name)
            if m['failed']:rule_evidence[key]['negative'].append(name)
            if m['unknown']:rule_evidence[key]['unknown'].append(name)
        p.with_suffix('.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
        rows.append(dict(name=name,mode=mode,expected_rule=target,profile=c['kwargs'].get('profile'),passed=True,semantic=r['semantic'],interaction=r['interaction']['rate_percent']))
    summary=dict(controls=len(rows),passed=len(rows),by_mode=dict(Counter(r['mode'] for r in rows)),rows=rows,rule_evidence=rule_evidence,
                 all_rules_have_positive=all(v['positive'] for v in rule_evidence.values()),
                 all_rules_have_negative_or_unknown=all(v['negative'] or v['unknown'] for v in rule_evidence.values()),
                 warning='100% control detection is limited to this test catalogue; not a universal false-positive/false-negative guarantee')
    assert summary['all_rules_have_positive'] and summary['all_rules_have_negative_or_unknown'],rule_evidence
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','rule_evidence')},ensure_ascii=False))

if __name__=='__main__':main()
