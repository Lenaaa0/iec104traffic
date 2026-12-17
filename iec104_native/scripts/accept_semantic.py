"""Hand-authored positive/negative controls, independent of traffic generator codecs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import struct
from scapy.all import Ether, IP, TCP, Raw, wrpcap
from iec104_native.evaluation.semantic import evaluate_pcap


def apdu(ns, nr, tid=1, cot=3, body=b'\x01', ca=1, ioa=100, vsq=1):
    asdu=bytes([tid,vsq,cot,0])+ca.to_bytes(2,'little')+ioa.to_bytes(3,'little')+body
    return b'\x68'+bytes([4+len(asdu)])+struct.pack('<HH',ns*2,nr*2)+asdu


def u(code):return bytes([104,4,code,0,0,0])


def base_events():
    clock=struct.pack('<H5B',12345,20,10,8,12,26)
    return [(0,u(7)),(1,u(11)),
            (0,apdu(0,0,100,6,b'\x14',ioa=0)),
            (1,apdu(0,1,100,7,b'\x14',ioa=0)),
            (1,apdu(1,1,1,20)),
            (1,apdu(2,1,100,10,b'\x14',ioa=0)),
            (0,apdu(1,3,103,6,clock,ioa=0)),
            (1,apdu(3,2,103,7,clock,ioa=0)),
            (0,u(19)),(1,u(35))]


def packets(events, full=True, seq_start=100):
    endpoints=[('192.0.2.10',45000),('192.0.2.20',2404)]
    seq=[seq_start,200];out=[]
    def add(d,flags,data=b''):
        a,b=endpoints[d],endpoints[1-d]
        p=Ether(src='02:00:00:00:00:01',dst='02:00:00:00:00:02')/IP(src=a[0],dst=b[0])/TCP(sport=a[1],dport=b[1],flags=flags,seq=seq[d]%2**32,ack=seq[1-d]%2**32)
        if data:p=p/Raw(data)
        p.time=1700000000+len(out)*.01;out.append(p)
        seq[d]+=len(data)+('S' in flags)+('F' in flags)
    if full:
        add(0,'S');add(1,'SA');add(0,'A')
    for d,data in events:add(d,'PA',data)
    if full:
        add(0,'FA');add(1,'A');add(1,'FA');add(0,'A')
    return out


def changed(events, index, byte, value):
    events=list(events);d,data=events[index];data=bytearray(data);data[byte]=value;events[index]=(d,bytes(data));return events


def case_definitions():
    e=base_events();cases={}
    def add(name,ps,rule=None,mode=None):cases[name]=(ps,rule,mode or ('bad' if rule else 'good'))
    add('valid_full_transactions',packets(e))
    add('bad_type_cot',packets(changed(e,4,8,6)),'type_cot')
    add('bad_object_count',packets(changed(e,4,7,2)),'object_length')
    add('bad_quality_reserved',packets(changed(e,4,-1,3)),'quality_reserved')
    add('bad_system_ioa',packets(changed(e,2,12,1)),'system_command_ioa')
    add('bad_qoi',packets(changed(e,2,-1,19)),'qoi')
    add('bad_cp56_month',packets(changed(e,6,-2,13)),'time_value')
    add('bad_u_reserved',packets(changed(e,0,3,1)),'u_control')
    add('bad_send_sequence',packets(changed(e,4,2,18)),'send_sequence')
    add('bad_ack_ahead',packets(changed(e,4,4,100)),'ack_bounds')
    add('bad_ack_backward',packets(changed(e,5,4,0)),'receive_sequence_backward')
    add('bad_clock_response',packets(changed(e,7,-3,9)),'response_mismatch')
    add('bad_gi_end_before_confirm',packets(changed(e,3,8,10)),'gi_termination')
    add('bad_orphan_u',packets([(1,u(11))]+e),'orphan_u_confirmation')
    add('bad_early_i',packets([(1,apdu(0,0))]+e),'transfer_state')
    # Replace end with valid spontaneous data, keeping transport and sequence intact.
    noend=list(e);noend[5]=(1,apdu(2,1));add('bad_missing_gi_end',packets(noend),'unfinished_transaction')
    neg=e[:3]+[(1,apdu(0,1,100,7|64,b'\x14',ioa=0)),(0,u(19)),(1,u(35))]
    add('valid_negative_confirmation',packets(neg))
    add('valid_error_confirmation',packets(e[:3]+[(1,apdu(0,1,100,47,b'\x14',ioa=0)),(0,u(19)),(1,u(35))]))
    one=[(1,apdu(i,0)) for i in range(4)]
    add('valid_sender_only',packets(one,False),mode='sender')
    add('valid_ns_wrap',packets([(1,apdu(n,0)) for n in [32766,32767,0,1]],False),mode='sender')
    add('valid_tcp_wrap',packets([(0,apdu(i,0)) for i in range(4)],False,2**32-20),mode='sender')
    add('valid_midstream',packets([(1,apdu(75,10)),(0,apdu(10,76)),(1,apdu(76,11))],False),mode='partial')
    add('valid_multi_object_sq0',packets([(1,apdu(0,0,body=b'\x01'+(101).to_bytes(3,'little')+b'\x00',vsq=2))],False),mode='sender')
    add('valid_multi_object_sq1',packets([(1,apdu(0,0,body=b'\x01\x00',vsq=130))],False),mode='sender')
    clock=struct.pack('<H5B',12345,20,10,8,12,26)
    for tid,body in [(9,b'\0\0\0'),(11,b'\0\0\0'),(13,struct.pack('<fB',1.5,0)),
                     (30,b'\x01'+clock),(31,b'\x02'+clock),(34,b'\0\0\0'+clock),
                     (35,b'\0\0\0'+clock),(36,struct.pack('<fB',1.5,0)+clock)]:
        add('valid_type_'+str(tid),packets([(1,apdu(0,0,tid,3,body))],False),mode='sender')
    # Re-segment/reorder the same TCP byte stream without changing application messages.
    ps=packets(one,False);p=ps[0];raw=bytes(p[TCP].payload);parts=[]
    for lo,hi in [(0,5),(5,len(raw))]:
        q=p.copy();q[TCP].remove_payload();q[TCP].seq+=lo;q=q/Raw(raw[lo:hi]);parts.append(q)
    add('valid_split_apdu',parts+ps[1:],mode='sender')
    add('valid_reordered_segments',[parts[1],parts[0]]+ps[1:],mode='sender')
    add('valid_retransmission',[ps[0],ps[0].copy()]+ps[1:],mode='sender')
    q=ps[0].copy();q[TCP].remove_payload();q=q/Raw(bytes(ps[0][TCP].payload)+bytes(ps[1][TCP].payload))
    add('valid_coalesced_apdus',[q]+ps[2:],mode='sender')
    overlap=ps[0].copy();rr=bytearray(bytes(overlap[TCP].payload));rr[-1]^=1;overlap[TCP].remove_payload();overlap=overlap/Raw(bytes(rr))
    add('unknown_conflicting_retransmission',[ps[0],overlap]+ps[1:],'tcp_overlap_conflict','unknown')
    add('unknown_capture_gap',[ps[0]]+ps[2:],'tcp_gap','unknown')
    add('unknown_unsupported_type',packets([(1,apdu(0,0,200))],False),'unsupported_type','unknown')
    add('unknown_truncated_apdu',packets([(1,apdu(0,0)[:-2])],False),'unframed_payload','unknown')
    add('unknown_unfinished_capture',packets(e[:3])[:-4],'unfinished_transaction','partial')
    # Duplicate complete connection with same 5-tuple, distinct SYN sequence.
    reused=packets(e)+packets(e,seq_start=5000)
    for i,p in enumerate(reused):p.time=1700000000+i*.01
    add('valid_reused_five_tuple',reused)
    # Missing head/tail data must reduce coverage even when a later APDU is intact.
    ps=packets(e)
    add('unknown_missing_first_payload',ps[:3]+ps[4:],'tcp_gap','unknown')
    add('unknown_missing_last_payload',ps[:12]+ps[13:],'tcp_gap','unknown')
    add('bad_initial_sequence',packets(changed(e,2,2,8)),'send_sequence')
    add('bad_s_reserved',packets(e[:2]+[(0,bytes([104,4,1,1,0,0]))]+e[2:]),'s_control')
    # Timestamp marked invalid is a valid quality indication, not malformed data.
    iv=struct.pack('<H5B',65535,128,0,0,0,0)
    add('valid_invalid_timestamp_flag',packets([(1,apdu(0,0,30,3,b'\x01'+iv))],False),mode='sender')
    return cases


def run_controls(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for name,(ps,rule,mode) in case_definitions().items():
        path=out/(name+'.pcap');wrpcap(str(path),ps);r=evaluate_pcap(path,profile={'clock_response':'echo'} if name=='bad_clock_response' else None)
        codes={x['rule'] for x in r['diagnostics']}
        if rule:assert rule in codes,(name,rule,codes)
        if mode in ('good','sender','partial'):
            assert not r['errors'],(name,r['errors'])
            assert r['semantic']['rate_percent']==100,(name,r['semantic'])
        if mode=='good':assert r['interaction']['rate_percent']==100,(name,r['interaction'])
        if mode=='sender':assert r['interaction']['rate_percent'] is None,(name,r['interaction'])
        if mode=='unknown':assert not r['acceptance']['eligible'],name
        if mode=='bad':
            assert rule in {x['rule'] for x in r['errors']},name
            assert r['semantic']['failed'] or r['interaction']['failed'],name
        if rule and mode=='good':raise AssertionError('invalid test definition')
        (out/(name+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
        rows.append(dict(name=name,mode=mode,expected_rule=rule,passed=True,
                         semantic=r['semantic'],interaction_rate=r['interaction']['rate_percent'],
                         detected_rules=sorted(codes)))
    (out/'summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=run_controls(a.out)
    print(json.dumps(dict(cases=len(rows),passed=sum(r['passed'] for r in rows),summary=str(a.out/'summary.json')),ensure_ascii=False))
