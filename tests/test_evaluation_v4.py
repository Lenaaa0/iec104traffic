"""Literal PCAP controls, with no model or generator weight dependency."""
from decimal import Decimal
import json

import numpy as np
import pytest
from scapy.all import ARP, Ether, IP, TCP, Raw, PcapWriter, wrpcap

from iec104_native.evaluation.quality import evaluate_quality
from iec104_native.evaluation.scan import evaluate_scan
from iec104_native.evaluation.scan_fidelity import compare_scan, reference_runs
from iec104_native.evaluation.fidelity import matched_point_coverage, utility_report
from iec104_native.evaluation.hard_utility import balanced_sample, timing_rows
from iec104_native.evaluation.diagnostics import dynamics, matched_variability
from iec104_native.evaluation.semantic import file_sha256
from iec104_native.evaluation.transport import inspect_wire
from iec104_native.scripts.accept_semantic import packets, apdu, base_events, u
from iec104_native.scripts.assess_generation_regression import validate_cohort


def quality(tmp_path, frames, view=None, **extras):
    path = tmp_path/'sample.pcap'
    wrpcap(str(path), frames)
    if view:
        extras['traffic_view'] = view
    return evaluate_quality(path, extras, capture_mode='synthetic', tshark='unavailable-test-decoder')


def test_bidirectional_checks_decoded_apdus_per_connection(tmp_path):
    ps = packets([(1,apdu(0,0)),(0,apdu(0,1))],False)
    ps[1][TCP].sport = 50001
    assert quality(tmp_path,ps,'bidirectional')['task']['summary']['failed'] == 1
    assert quality(tmp_path,packets(base_events()),'full_bidirectional')['task']['summary']['failed'] == 0


@pytest.mark.parametrize('corruption',['ack_only','missing_close','ack_ahead','duplicate','service_ambiguous'])
def test_full_session_control(tmp_path,corruption):
    ps = packets(base_events())
    if corruption == 'ack_only':
        ps = packets([(1,apdu(0,0))])
    elif corruption == 'missing_close':
        ps = ps[:-1]
    elif corruption == 'ack_ahead':
        ps[4][TCP].ack += 10000
    elif corruption == 'duplicate':
        ps.insert(4,ps[3].copy())
    else:
        ps[0][TCP].sport = 2404
    assert quality(tmp_path,ps,'full_bidirectional')['task']['summary']['failed'] == 1


def test_sender_checks_every_packet_and_ignores_ethernet_padding(tmp_path):
    ps = packets([(1,apdu(0,0)+apdu(1,0))],False)
    p = Ether(bytes(ps[0])+bytes(5))
    r = quality(tmp_path,[p],'server_i_only',packets=1)
    assert not r['task']['summary']['failed']
    assert r['protocol']['semantic']['total'] == 2
    assert r['protocol']['interaction']['rate_percent'] is None
    assert r['protocol_and_task_gate']['status'] == 'primary_pass_interaction_partial'


@pytest.mark.parametrize('case',['reverse','empty_ack','control','partial','padding','wrong_side','fin'])
def test_bad_sender_views(tmp_path,case):
    ps = packets([(1,apdu(0,0)),(1,apdu(1,0))],False)
    if case == 'reverse':
        ps += packets([(0,apdu(0,0))],False)
    elif case == 'empty_ack':
        ps[1][TCP].remove_payload()
    elif case == 'control':
        ps = packets([(1,apdu(0,0)+u(7))],False)
    elif case == 'partial':
        ps[1][TCP].seq += 1
    elif case == 'padding':
        ps += [Ether(dst='ff:ff:ff:ff:ff:ff')/ARP()]
    elif case == 'wrong_side':
        ps = packets([(0,apdu(0,0))],False)
    else:
        ps[1][TCP].flags = 'FA'
    q = quality(tmp_path,ps,'server_i_only')
    assert q['task']['summary']['failed'] == 1


@pytest.mark.parametrize('kwargs',[dict(traffic_view='unrecognized'),dict(packets=True),
                                   dict(nominal_duration_s=1),dict(packet_scope='all'),
                                   dict(rate_pps=20,nominal_duration_s=-1)])
def test_bad_task_configs_raise(tmp_path,kwargs):
    with pytest.raises(ValueError):
        quality(tmp_path,packets([(1,apdu(0,0))],False),**kwargs)


def test_single_timestamp_never_proves_rate(tmp_path):
    r = quality(tmp_path,packets([(1,apdu(0,0))],False),rate_pps=50)
    assert r['task']['summary']['unknown'] == 1


def scan_frames():
    ps = []
    for i in range(3):
        p = Ether(src='02:00:00:00:00:01',dst='02:00:00:00:00:02')/IP(
            src='192.0.2.1',dst='198.51.100.1')/TCP(sport=35000,dport=1+i%2,flags='S')
        p.time = Decimal(1700000000) + Decimal(i)/1_000_000
        ps.append(p)
    return ps


def scan(tmp_path,ps):
    path = tmp_path/'scan.pcap'
    if ps:
        wrpcap(str(path),ps)
    else:
        with PcapWriter(str(path),linktype=1):
            pass
    return evaluate_scan(path,max(1,len(ps)),1,'missing-test-tshark',return_runs=True)


def test_scan_probe_count_and_distinct_are_different(tmp_path):
    q,runs = scan(tmp_path,scan_frames())
    assert q['status']=='pass' and q['syn_probes']==3 and q['distinct_destination_ports']==2
    assert q['iat_us_p10_p50_p90']==[1.,1.,1.] and q['iec104_semantics'] is None
    assert runs==[[(None,1),(1.,2),(1.,1)]]


@pytest.mark.parametrize('case',['reverse','syn_ack','syn_fin','payload','bad_checksum','arp','zero','no_syn','empty'])
def test_scan_mixed_or_invalid_fails_without_fidelity(tmp_path,case):
    ps = scan_frames()
    if case=='reverse':
        p = ps[1][IP]
        p.src,p.dst = p.dst,p.src
    elif case=='syn_ack':
        ps[1][TCP].flags='SA'
    elif case=='syn_fin':
        ps[1][TCP].flags='SF'
    elif case=='payload':
        ps[1]=ps[1]/Raw(b'x')
    elif case=='bad_checksum':
        ps[0][TCP].chksum=0
    elif case=='arp':
        ps[0]=Ether(dst='ff:ff:ff:ff:ff:ff')/ARP()
    elif case=='zero':
        ps[0][TCP].dport=0
    elif case=='no_syn':
        for p in ps:p[TCP].flags='A'
    else:
        ps = []
    r, runs = scan(tmp_path,ps)
    assert r['status']=='fail' and not runs
    if case!='bad_checksum':
        assert not r['sender_only']


def test_singleton_scan_has_no_gap_and_no_nan(tmp_path):
    q,runs = scan(tmp_path,scan_frames()[:1])
    assert q['status']=='pass' and q['iat_us_p10_p50_p90'] is None
    assert compare_scan(runs,runs)['intra_burst_gap_ks'] is None
    json.dumps(q,allow_nan=False)


def test_nanosecond_reversal_is_visible(tmp_path):
    rows = scan_frames()[:2]
    rows[0].time += Decimal('.100000001')
    rows[1].time=rows[0].time-Decimal('.000000001')
    path=tmp_path/'ns.pcap'
    with PcapWriter(str(path),nano=True) as writer:
        writer.write(rows)
    assert inspect_wire(path,'synthetic')['by_rule']['capture_time_order']['failed']==1


def test_scan_boundaries_are_not_treated_as_iats():
    runs = [[(None,20),(1,80)],[(None,81),(2,80)]]
    r = compare_scan(runs,runs,width=3)
    assert r['real']['intra_burst_gaps']==2 and r['real']['windows']==0
    assert r['intra_burst_gap_ks']==0 and r['distinct_per_window_ks'] is None


def test_split_spanning_scan_burst_is_removed(tmp_path,monkeypatch):
    (tmp_path/'manifest.json').write_text(json.dumps({'sources':{'sandi':{'probes':10}}}))
    def line(port):
        return json.dumps(dict(tokens=[256,0,0,0,0,0,port],boundaries=[0]))+'\n'
    (tmp_path/'test.jsonl').write_text(line(10)+line(20))
    raw = tmp_path/'simulated'
    raw.write_text('fixture')
    rows = [[str(t),str(port),'0x2','0','a','b','0'] for t,port in [(0,1)]*8+[(.1,10),(1.1,20)]]
    monkeypatch.setattr('iec104_native.evaluation.scan_fidelity.tshark_fields',lambda *a:rows)
    primary,parts,audit=reference_runs(tmp_path,raw,None)
    assert len(parts['sandi'])==2 and primary==[[(None,20)]] and audit['excluded_boundary_probes']==1
    (tmp_path/'test.jsonl').write_text(line(10)+line(99))
    with pytest.raises(ValueError):
        reference_runs(tmp_path,raw,None)


def event(i):
    return dict(time=i*.01,gap_us=10000,kind='I',server=True,type_id=13,ca=302,object_count=1,
                objects=[dict(ioa=50306,quality=0,value=i*i)])


def test_gaps_break_matched_points_and_step_correlations():
    real = [('g',[event(0),event(1)]),('g',[event(2),event(3)])]
    assert matched_point_coverage(real,[('s',[event(i) for i in range(4)])],5)['matched_apdu_budget_p10_p50_p90']==[2]*3
    assert not dynamics(real)['step_lag1']
    assert matched_variability(real,real,width=2)['status']=='insufficient_contiguous_support'
    seq=[event(i) for i in range(6)]
    assert dynamics([('g',seq)])['step_lag1']['1:302:13:50306']['correlation']==pytest.approx(1)
    seq[2]['objects'][0]['quality']=128
    assert dynamics([('g',seq)])['step_lag1']['1:302:13:50306']['n']==1


def test_epoch_does_not_leak_into_shape_or_create_correlation():
    a=[event(i) for i in range(32)]
    b=[dict(x,time=1700000000+x['time']) for x in a]
    assert timing_rows([('g',a)],'sender_shape')==timing_rows([('g',b)],'sender_shape')
    assert timing_rows([('g',b)],'sender_shape')[0]['features'][-2:]==[0,0]


def test_insufficient_budget_is_explicit():
    assert utility_report(*([[]]*6))['status']=='insufficient_windows'
    with pytest.raises(ValueError):
        balanced_sample([],1,np.random.default_rng(1))


def test_missing_repeated_or_edited_capture_is_not_an_independent_sample(tmp_path):
    path=tmp_path/'one.pcap'
    wrpcap(str(path),scan_frames())
    item=dict(path=str(path),sha256=file_sha256(path),seed=1,scene='portscan',packets=3)
    cohort=dict(seeds=[1,2],files=[item],scan_checkpoint_sha256='x',requests={'scan':3})
    with pytest.raises(ValueError,match='Missing'):
        validate_cohort(cohort,{'portscan'})
    cohort['files'].append(dict(item,seed=2))
    with pytest.raises(ValueError,match='Duplicate'):
        validate_cohort(cohort,{'portscan'})
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):
        validate_cohort(cohort,{'portscan'})


def test_copy_audit_checks_shifted_training_offsets_and_actual_intervals():
    from iec104_native.evaluation.diagnostics import timed_matches
    seq = [dict(event(i),asdu_sha256=str(i),gap_us=100) for i in range(5)]
    shifted = [dict(e) for e in seq[1:]]
    shifted[1]['gap_us'] = 101
    result = timed_matches([('train',seq)],[('ref',seq[1:])],[('gen',shifted)],4)
    assert result['real']['timed_matches']==1
    assert result['synthetic']['asdu_matches']==1 and result['synthetic']['timed_matches']==0


def test_matched_blocks_calibrate_against_other_real_connections():
    groups = [(name,[dict(event(i),gap_us=100,cot=3,sq=0) for i in range(4)]) for name in 'abc']
    metrics = matched_variability(groups[:2],groups[2:],width=4,repeats=3)
    assert metrics['real_pairs']==1
    assert metrics['real_real']['gap_ks']==metrics['real_synthetic']['gap_ks']==[0,0,0]


@pytest.mark.parametrize('a,b',[(5,32),(9,21),(21,34)])
def test_v3_type_families_align_without_erasing_raw_distribution(a,b):
    from iec104_native.evaluation.fidelity import point_report
    one = [('g',[dict(event(1),type_id=a)])]
    other = [('h',[dict(event(1),type_id=b)])]
    stats = point_report(one,one,other)
    assert stats['shared_points']==1 and stats['observed_point_coverage']==0


def test_decoder_control_list_disagreement_is_visible(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from iec104_native.evaluation.quality import independent_tshark
    from iec104_native.evaluation.semantic import evaluate_pcap
    path=tmp_path/'one.pcap'
    wrpcap(str(path),packets([(1,apdu(0,0))],False))
    semantic=evaluate_pcap(path,capture_mode='synthetic')
    fields=['1','0x00','1','','3','0','1','1','0','100','0','0','']
    monkeypatch.setattr('subprocess.run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout='\t'.join(fields)+'\n'))
    assert independent_tshark(path,semantic,'dummy')['status']=='agree'
    fields[10]='5'
    result=independent_tshark(path,semantic,'dummy')
    assert result['status']=='disagree' and not result['matches']['per_packet_tx_rx_u']
