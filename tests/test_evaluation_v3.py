import hashlib
import pytest
from scapy.all import wrpcap
from iec104_native.evaluation.semantic import asdu_check,evaluate_pcap
from iec104_native.evaluation.site_contract import evaluate_site_contract,validate_site_contract
from iec104_native.scripts.accept_semantic import apdu,packets

@pytest.mark.parametrize('tid,body,value,transient',[(5,b'\xff\x00',-1,True),(5,b'\x40\x00',-64,False),(21,b'\x00\x80',-1,None),(32,bytes.fromhex('3f000000000001011a'),63,False)])
def test_new_types_literal(tid,body,value,transient):
    errors,unknown,meta=asdu_check(apdu(0,0,tid=tid,body=body)[6:])
    assert not errors and not unknown
    assert meta['objects'][0]['value']==value
    if transient is not None:assert meta['objects'][0]['transient'] is transient

@pytest.mark.parametrize('tid,body,rule',[(5,b'\x00\x02','quality_reserved'),(5,b'\x00','object_length'),(21,b'\x00\x00\x00','object_length'),(32,bytes.fromhex('000000000000010d1a'),'time_value')])
def test_new_types_errors(tid,body,rule,tmp_path):
    p=tmp_path/'bad.pcap';wrpcap(str(p),packets([(1,apdu(0,0,tid=tid,body=body))],False))
    r=evaluate_pcap(p)
    assert r['semantic']['failed']==1
    assert rule in {e['rule'] for e in r['errors']}


def message(value=1,status='pass'):
    return dict(status=status,flow=1,packet_numbers=[1],asdu=dict(type_id=1,ca=1,cot=3,objects=[dict(ioa=100,value=value,quality=0)]))

def contract(kind='example'):
    return dict(evidence=dict(kind=kind),points={'1:1:100':dict(name='Example only',unit='dimensionless',allowed_values=[0,1],required=True)})

def test_no_site_truth_never_passes():
    r=evaluate_site_contract([message()]);assert r['rate_percent'] is None
    r=evaluate_site_contract([message()],contract());assert r['rate_percent'] is None and r['accepted'] is None
    assert r['diagnostic_checks']['rate_percent']==100


def test_verified_site_is_bound_to_evidence_and_capture(tmp_path):
    p=tmp_path/'site.txt';p.write_text('Test fixture, not actual site authority')
    c=contract();c['evidence']=dict(kind='external_reviewed',path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),reviewer='test',scope='fixture')
    c['capture_sha256']=['a'*64]
    assert evaluate_site_contract([message()],c,'b'*64)['rate_percent'] is None
    assert evaluate_site_contract([message()],c,'a'*64)['accepted']
    r=evaluate_site_contract([message(3)],c,'a'*64);assert not r['accepted'] and r['findings'][0]['rule']=='engineering_value'
    assert not evaluate_site_contract([],c,'a'*64)['accepted']
    assert not evaluate_site_contract([message(status='unknown')],c,'a'*64)['accepted']
    p.write_text('changed');assert evaluate_site_contract([message()],c,'a'*64)['rate_percent'] is None


def test_profile_schema_rejects_incomplete_claim():
    with pytest.raises(ValueError):validate_site_contract(contract('external_reviewed'))


def test_hard_task_does_not_use_content_shortcuts():
    from iec104_native.evaluation.hard_utility import timing_rows
    a=[dict(time=i*.01,kind='I',server=True,type_id=1,object_count=1,cot=3,ca=1) for i in range(32)]
    b=[dict(e,cot=1,ca=100) for e in a]
    assert timing_rows([('g',a)],'type1_single_timing')==timing_rows([('g',b)],'type1_single_timing')
    slow=[dict(e,time=e['time']*10) for e in a]
    assert timing_rows([('g',a)],'type1_single_shape')[0]['features']==pytest.approx(timing_rows([('g',slow)],'type1_single_shape')[0]['features'],abs=1e-12)

@pytest.mark.parametrize('tid,body',[(5,b'\x00\x00'),(21,b'\x00\x00'),(32,bytes.fromhex('00000000000001011a'))])
@pytest.mark.parametrize('sq',[False,True])
def test_new_type_multiple_objects_and_address_overflow(tid,body,sq):
    def wire(base):
        header=bytes([tid,2+(128 if sq else 0),3,0,1,0])
        return header+base.to_bytes(3,'little')+body+(b'' if sq else (base-1).to_bytes(3,'little'))+body
    errors,unknown,a=asdu_check(wire(101))
    assert not errors and not unknown and len(a['objects'])==2
    assert [o['ioa'] for o in a['objects']]==([101,102] if sq else [101,100])
    errors,_,_=asdu_check(wire(0xffffff))
    assert any(e[0]=='ioa_overflow' for e in errors)==sq


def test_site_gate_cannot_be_mistaken_for_protocol_pass(tmp_path):
    from iec104_native.evaluation.quality import evaluate_quality
    p=tmp_path/'ok.pcap';wrpcap(str(p),packets([(1,apdu(0,0))],False))
    r=evaluate_quality(p,capture_mode='synthetic')
    assert r['protocol']['semantic']['rate_percent']==100
    assert r['site_business_gate']['status']=='not_assessed'


def test_primary_fidelity_feature_vocabulary_is_frozen():
    from iec104_native.evaluation.fidelity import enhanced_features
    e=dict(kind='I',server=True,type_id=1,cot=3,ca=1,bytes=16,time=0,gap_us=0,object_count=1,supported=True,objects=[])
    f=enhanced_features([e,e])
    assert 'type_5_fraction' not in f and 'type_21_fraction' not in f and 'type_32_fraction' not in f
    assert f['type_1_fraction']==1
