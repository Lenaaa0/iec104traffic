"""Evaluator controls independent of generator weights and generated reports."""
import random
import struct
from pathlib import Path
import pytest
from scapy.all import Ether,IP,TCP,Raw,wrpcap
from iec104_native.scripts.accept_semantic import packets,apdu,u,base_events,changed
from iec104_native.evaluation.semantic import evaluate_pcap


def score(tmp_path,ps,**kw):
    p=tmp_path/'case.pcap';wrpcap(str(p),ps);return evaluate_pcap(p,**kw)


def test_handshake_only_is_not_business_acceptance(tmp_path):
    r=score(tmp_path,packets([(0,u(7)),(1,u(11))]))
    assert r['semantic']['rate_percent']==100
    assert not r['acceptance']['semantic_over_90']
    assert r['coverage']['business_messages']==0
    assert 'interrogation' in r['interaction']['unobserved_families']


def test_checksums_are_separate_and_offload_is_explicit(tmp_path):
    ps=packets([(1,apdu(0,0))],False);ps[0][TCP].chksum=0
    r=score(tmp_path,ps,capture_mode='synthetic')
    assert r['semantic']['rate_percent']==100
    assert r['transport_integrity']['by_rule']['tcp_checksum']['failed']==1
    assert not r['acceptance']['eligible']
    r=score(tmp_path,ps)
    assert r['transport_integrity']['by_rule']['tcp_checksum']['unknown']==1


def test_whole_missing_direction_is_not_full_coverage(tmp_path):
    ps=packets(base_events());ps=[p for p in ps if not (p[TCP].sport==2404 and bytes(p[TCP].payload))]
    r=score(tmp_path,ps)
    assert r['coverage']['gap_bytes']>0 and not r['acceptance']['eligible']


def test_midstream_then_new_syn_starts_new_connection(tmp_path):
    ps=packets([(1,apdu(50,0))],False)+packets(base_events(),seq_start=5000)
    for i,p in enumerate(ps):p.time=1700000000+i*.01
    r=score(tmp_path,ps)
    assert r['iec104_candidate_flows']==2
    assert not r['errors']


def test_deactivation_and_negative_deactivation(tmp_path):
    e=base_events()[:5]
    e += [(0,apdu(1,2,100,8,b'\x14',ioa=0)),(1,apdu(2,2,100,9,b'\x14',ioa=0)),(0,u(19)),(1,u(35))]
    r=score(tmp_path,packets(e));assert not r['errors']
    assert r['interaction']['families']['deactivation']['rate_percent']==100
    e[6]=(1,apdu(2,2,100,9|64,b'\x14',ioa=0))
    e.insert(7,(1,apdu(3,2,100,10,b'\x14',ioa=0)))
    r=score(tmp_path,packets(e));assert not r['errors']


def test_timeout_requires_explicit_configuration(tmp_path):
    ps=packets(base_events()[:3]+[(1,apdu(0,1))])[:-4]
    ps[-1].time+=2
    r=score(tmp_path,ps);assert not any(x['rule']=='transaction_timeout' for x in r['errors'])
    r=score(tmp_path,ps,profile={'transaction_timeout_s':1})
    assert any(x['rule']=='transaction_timeout' for x in r['errors'])


def test_device_profile_does_not_rewrite_generic_score(tmp_path):
    ps=packets([(1,apdu(0,0))],False)
    r=score(tmp_path,ps,profile={'name':'explicit-test-device','allowed_cot':{'1':[1]}})
    assert r['semantic']['rate_percent']==100
    assert r['external_profile']['compatibility']['rate_percent']==0


def test_missing_expected_type_is_visible(tmp_path):
    r=score(tmp_path,packets([(1,apdu(0,0))],False),profile={'expected_types':[1,13],'required_transactions':['interrogation']})
    assert r['external_profile']['expected_type_coverage_percent']==50
    assert r['external_profile']['missing_required_transactions']==['interrogation']
    assert not r['acceptance']['configured_expectations_met']


def test_resource_limit_cannot_pass_by_scoring_prefix_only(tmp_path):
    r=score(tmp_path,packets([(1,apdu(i,0)) for i in range(10)],False),max_flow_bytes=35)
    assert not r['acceptance']['eligible']
    assert r['coverage']['uninspected_bytes']>0


def test_nonstandard_port_requires_explicit_selection(tmp_path):
    ps=packets([(1,apdu(0,0))],False);ps[0][TCP].sport=2504
    assert score(tmp_path,ps)['semantic']['rate_percent'] is None
    assert score(tmp_path,ps,ports=(2504,))['semantic']['rate_percent']==100


def test_padding_is_not_tcp_payload(tmp_path):
    ps=[]
    for p in packets(base_events()):
        padded=Ether(bytes(p)+b'\0'*8);padded.time=p.time;ps.append(padded)
    r=score(tmp_path,ps,capture_mode='synthetic')
    assert not r['errors'] and r['acceptance']['eligible']


def test_two_bad_fields_count_once_and_unknown_bound(tmp_path):
    r=score(tmp_path,packets([(1,apdu(0,0,cot=6,body=b'\x03')),(1,apdu(1,0)),(1,apdu(2,0,200))],False))
    assert r['semantic']['failed']==1
    assert r['semantic']['rate_percent']==50
    assert r['semantic']['confirmed_pass_percent']==pytest.approx(100/3,abs=1e-5)
    assert r['coverage']['type_support_percent']==pytest.approx(200/3,abs=1e-5)


def test_ipv6_direct_tcp(tmp_path):
    from scapy.all import IPv6
    ps=[Ether(src='02:00:00:00:00:01',dst='02:00:00:00:00:02')/IPv6(src='2001:db8::1',dst='2001:db8::2')/TCP(sport=2404,dport=45000,seq=100,flags='PA')/Raw(apdu(0,0))]
    r=score(tmp_path,ps,capture_mode='synthetic');assert r['acceptance']['eligible']


@pytest.mark.parametrize('seed',range(20))
def test_random_legal_segmentation_reorder_and_retransmission(tmp_path,seed):
    rng=random.Random(seed);data=b''.join(apdu(i,0) for i in range(12));parts=[];off=0
    while off<len(data):
        n=rng.randint(1,25);q=packets([],False)
        p=Ether(src='02:00:00:00:00:01',dst='02:00:00:00:00:02')/IP(src='192.0.2.20',dst='192.0.2.10')/TCP(sport=2404,dport=45000,seq=(2**32-40+off)%2**32,flags='PA')/Raw(data[off:off+n])
        parts.append(p);off+=n
    parts+=[p.copy() for p in rng.sample(parts,min(3,len(parts)))];rng.shuffle(parts)
    for i,p in enumerate(parts):p.time=1700000000+i*.001
    r=score(tmp_path,parts,capture_mode='synthetic')
    assert r['semantic']['total']==12
    assert r['semantic']['rate_percent']==100 and not r['errors']
    assert r['coverage']['duplicate_bytes']>0


def test_long_good_flow_cannot_hide_bad_flow_macro(tmp_path):
    good=packets([(1,apdu(i,0)) for i in range(100)],False)
    bad=packets([(1,apdu(0,0,cot=6))],False)
    bad[0][TCP].dport=45001
    ps=good+bad
    for i,p in enumerate(ps):p.time=1700000000+i*.001
    r=score(tmp_path,ps)
    assert r['semantic']['rate_percent']>99
    assert r['flow_macro_semantic_percent']==50
    assert not r['acceptance']['flow_macro_over_90']


def test_device_clock_time_reply_is_not_universal_echo_violation(tmp_path):
    ps=packets(changed(base_events(),7,-3,9))
    generic=score(tmp_path,ps)
    assert not generic['errors']
    strict=score(tmp_path,ps,profile={'clock_response':'echo'})
    assert any(x['rule']=='response_mismatch' for x in strict['errors'])


def test_declared_zero_ip_length_is_not_defaulted_to_actual_length(tmp_path):
    ps=packets([(1,apdu(0,0))],False);ps[0][IP].len=0
    r=score(tmp_path,ps,capture_mode='synthetic')
    assert not r['acceptance']['eligible']
    assert r['transport_integrity']['by_rule']['ip_length']['failed']==1


def test_rejection_can_quote_invalid_requested_ioa(tmp_path):
    # Envelope of an error response is legal even though it quotes an unknown IOA.
    r=score(tmp_path,packets([(1,apdu(0,0,100,47,b'\x14',ioa=777))],False))
    assert r['semantic']['rate_percent']==100


def test_negative_clock_reply_can_quote_invalid_requested_time(tmp_path):
    invalid=struct.pack('<H5B',1,0,0,1,13,26)
    r=score(tmp_path,packets([(1,apdu(0,0,103,7|64,invalid,ioa=0))],False))
    assert r['semantic']['rate_percent']==100


def test_concurrent_interrogation_groups_are_not_same_transaction(tmp_path):
    e=[(0,u(7)),(1,u(11)),(0,apdu(0,0,100,6,b'\x14',ioa=0)),(0,apdu(1,0,100,6,b'\x15',ioa=0)),
       (1,apdu(0,2,100,7,b'\x14',ioa=0)),(1,apdu(1,2,100,7,b'\x15',ioa=0)),
       (1,apdu(2,2,1,20)),(1,apdu(3,2,1,21)),
       (1,apdu(4,2,100,10,b'\x14',ioa=0)),(1,apdu(5,2,100,10,b'\x15',ioa=0))]
    r=score(tmp_path,packets(e));assert not r['errors']
    assert r['interaction']['families']['interrogation']['passed']==2


def test_control_padding_cannot_buy_business_acceptance(tmp_path):
    s=b'\x68\x04\x01\0\0\0'
    e=[(0,u(7)),(1,u(11))]+[(0,s)]*100+[(1,apdu(0,0,cot=6))]
    r=score(tmp_path,packets(e))
    assert r['semantic']['rate_percent']>90
    assert r['semantic_components']['business_messages']['rate_percent']==0
    assert not r['acceptance']['semantic_over_90']


def test_compact_quality_keeps_error_locations(tmp_path):
    from iec104_native.evaluation.quality import evaluate_quality
    p=tmp_path/'bad.pcap';wrpcap(str(p),packets([(1,apdu(0,0,cot=6))],False))
    r=evaluate_quality(p,capture_mode='synthetic')
    assert 'messages' not in r['protocol']
    assert r['protocol']['errors'][0]['packet_numbers']==[1]


def test_non_iec_padding_does_not_satisfy_iec_packet_budget(tmp_path):
    from scapy.all import ARP
    from iec104_native.evaluation.quality import evaluate_quality
    ps=packets([(1,apdu(0,0))],False)
    ps.append(Ether(src='02:00:00:00:00:01',dst='ff:ff:ff:ff:ff:ff')/ARP())
    p=tmp_path/'mixed.pcap';wrpcap(str(p),ps)
    r=evaluate_quality(p,expected={'packets':2},capture_mode='synthetic')
    assert r['task']['summary']['failed']==1
    assert r['protocol']['selection']['candidate_packet_percent']==50


def test_same_key_overlap_is_unknown_unless_forbidden_by_contract(tmp_path):
    e=[(0,u(7)),(1,u(11)),(0,apdu(0,0,100,6,b'\x14',ioa=0)),(0,apdu(1,0,100,6,b'\x14',ioa=0)),
       (1,apdu(0,2,100,7,b'\x14',ioa=0)),(1,apdu(1,2,1,20)),(1,apdu(2,2,100,10,b'\x14',ioa=0))]
    r=score(tmp_path,packets(e));assert not r['errors']
    assert any(x['rule']=='overlapping_transaction' for x in r['unknowns'])
    strict=score(tmp_path,packets(e),profile={'strict_same_key_outstanding':True})
    assert any(x['rule']=='overlapping_transaction' for x in strict['errors'])
    assert not strict['external_profile']['all_requirements_met']


def test_negative_capture_latency_is_unknown_not_zero(tmp_path):
    ps=packets(base_events());ps[10].time=ps[9].time-.005
    r=score(tmp_path,ps)
    clocks=[o for o in r['interaction_instances'] if o['family']=='clock_sync' and o['status']=='pass']
    assert clocks and clocks[0]['duration_s'] is None
    assert clocks[0]['duration_status']=='unknown_capture_clock_order'


def test_quality_api_supports_nonstandard_ports(tmp_path):
    from iec104_native.evaluation.quality import evaluate_quality
    ps=packets([(1,apdu(0,0))],False);ps[0][TCP].sport=2504
    p=tmp_path/'custom.pcap';wrpcap(str(p),ps)
    r=evaluate_quality(p,capture_mode='synthetic',ports=(2504,))
    assert r['protocol']['semantic']['rate_percent']==100


def test_invalid_type_occurrence_does_not_satisfy_valid_type_coverage(tmp_path):
    r=score(tmp_path,packets([(1,apdu(0,0,cot=6))],False),profile={'expected_types':[1]})
    assert r['external_profile']['observed_expected_type_coverage_percent']==100
    assert r['external_profile']['expected_type_coverage_percent']==0
    assert not r['external_profile']['all_requirements_met']


def test_ack_unwrap_handles_large_legal_lag_and_rejects_real_backwards():
    from iec104_native.evaluation.semantic import unwrap_ack
    assert unwrap_ack(0,30000,20000)==(20000,True)
    assert unwrap_ack(20000,40000,0)==(32768,True)
    assert unwrap_ack(1,3,0)==(32768,False)


def test_single_direction_large_ack_jump_is_unknown_not_false_error(tmp_path):
    r=score(tmp_path,packets([(1,apdu(0,0)),(1,apdu(1,20000))],False))
    assert not r['errors']
    assert r['semantic']['unknown']==1
    assert any(x['rule']=='receive_sequence_ambiguous' for x in r['unknowns'])
