"""Unified per-capture report. Keep protocol, task and device meaning separate."""
import argparse
from collections import Counter,defaultdict
from decimal import Decimal,ROUND_HALF_EVEN
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .semantic import evaluate_pcap,metric


def task_checks(path,semantic,expected=None):
    from scapy.all import PcapReader
    from .views import CaptureView
    expected=dict(expected or {})
    allowed={'packets','flows','rate_pps','nominal_duration_s','rate_tolerance_us','packet_scope','min_business_messages','traffic_view'}
    if set(expected)-allowed:raise ValueError('Unknown expectation fields')
    if 'rate_pps' not in expected and {'nominal_duration_s','rate_tolerance_us'} & expected.keys():
        raise ValueError('Duration and tolerance require rate_pps')
    if expected and not expected.keys() & {'packets','flows','min_business_messages','rate_pps','traffic_view'}:
        raise ValueError('No task check requested')
    for key in ('packets','flows','min_business_messages'):
        if key in expected and (type(expected[key]) is not int or expected[key]<0):
            raise ValueError(f'Expected {key} must be a nonnegative integer')
    if 'nominal_duration_s' in expected:
        window=Decimal(str(expected['nominal_duration_s']))
        if not window.is_finite() or window<=0:raise ValueError('Invalid nominal duration')
    view=CaptureView(semantic,expected['traffic_view']) if 'traffic_view' in expected else None
    checks=[];data_frames=defaultdict(set)
    for m in semantic['messages']:
        if m['kind'] in ('I','S'):data_frames[m['flow']].update(m['packet_numbers'])
    times={}
    with PcapReader(str(path)) as reader:
        for i,p in enumerate(reader,1):
            times[i]=Decimal(str(p.time))
            if view:view.observe(i,p)
    def add(rule,actual,wanted,passed):checks.append(dict(rule=rule,actual=actual,expected=wanted,status='pass' if passed else 'fail'))
    scope=expected.get('packet_scope','iec104_flows')
    if scope not in ('all','iec104_flows'):raise ValueError('packet_scope must be all or iec104_flows')
    count=semantic['packet_count'] if scope=='all' else semantic['selection']['candidate_packet_count']
    if 'packets' in expected:add('packet_budget',count,expected['packets'],count==expected['packets'])
    if 'min_business_messages' in expected:add('business_minimum',semantic['coverage']['business_messages'],expected['min_business_messages'],semantic['coverage']['business_messages']>=expected['min_business_messages'])
    if 'flows' in expected:add('flow_budget',semantic['iec104_candidate_flows'],expected['flows'],semantic['iec104_candidate_flows']==expected['flows'])
    observed=view.report() if view else None
    if view:add('traffic_view',observed,view.view,observed['passed'])
    rates=[]
    if 'rate_pps' in expected:
        rate=Decimal(str(expected['rate_pps']))
        if not rate.is_finite() or rate<=0:raise ValueError('Expected rate must be positive and finite')
        tolerance=Decimal(str(expected.get('rate_tolerance_us',1)))
        if not tolerance.is_finite() or tolerance<0:raise ValueError('Invalid schedule tolerance')
        if not data_frames or len(data_frames)!=semantic['iec104_candidate_flows']:
            checks.append(dict(rule='rate_schedule',status='unknown',detail='missing I/S timestamps for at least one flow'))
        for flow,frames in data_frames.items():
            stamps=[times[i] for i in sorted(frames)];origin=stamps[0];errors=[]
            for i,t in enumerate(stamps):
                wanted=(Decimal(i)*1000000/rate).to_integral_value(rounding=ROUND_HALF_EVEN)
                actual=((t-origin)*1000000).to_integral_value(rounding=ROUND_HALF_EVEN)
                errors.append(abs(actual-wanted))
            error=max(errors);nominal=Decimal(len(stamps))/rate
            if len(stamps)<2:
                checks.append(dict(rule=f'rate_schedule_flow_{flow}',status='unknown',detail='rate requires at least two payload packets'))
            else:add(f'rate_schedule_flow_{flow}',float(error),float(tolerance),error<=tolerance)
            if 'nominal_duration_s' in expected:
                d=Decimal(str(expected['nominal_duration_s']))
                add(f'nominal_window_flow_{flow}',float(nominal),float(d),abs(nominal-d)<=Decimal('0.000001'))
            rates.append(dict(flow=flow,payload_packets=len(stamps),requested_pps=float(rate),max_schedule_error_us=float(error),
                              first_last_span_s=float(stamps[-1]-origin),nominal_window_s=float(nominal)))
    return dict(configured=bool(expected),expectations=expected,summary=metric(c['status'] for c in checks),checks=checks,rates=rates,
                note='rate applies to captured packets contributing I/S payload, separately per flow; N/R window differs from first-last span')


def independent_tshark(path,semantic,executable=None):
    executable=executable or shutil.which('tshark')
    if not executable:return dict(status='not_assessed',reason='TShark unavailable')
    executable=Path(executable);env=dict(os.environ)
    lib=executable.parent.parent/'lib/x86_64-linux-gnu'
    if lib.exists():env['LD_LIBRARY_PATH']=str(lib)+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    cmd=[str(executable),'-n','-2','-r',str(path),'-o','tcp.check_checksum:TRUE','-o','ip.check_checksum:TRUE',
         '-T','fields','-e','frame.number','-e','iec60870_104.type','-e','iec60870_asdu.typeid','-e','_ws.malformed',
         '-e','iec60870_asdu.causetx','-e','iec60870_asdu.oa','-e','iec60870_asdu.addr',
         '-e','iec60870_asdu.numix','-e','iec60870_asdu.sq','-e','iec60870_asdu.ioa',
         '-e','iec60870_104.tx','-e','iec60870_104.rx','-e','iec60870_104.utype']
    for port in semantic['selection']['ports']:
        if port!=2404:cmd+=['-d',f'tcp.port=={port},iec60870_104']
    try:proc=subprocess.run(cmd,text=True,capture_output=True,env=env,timeout=120)
    except (subprocess.TimeoutExpired,OSError) as exc:return dict(status='not_assessed',reason=str(exc))
    if proc.returncode:return dict(status='not_assessed',reason='TShark failed',stderr=proc.stderr[-2000:])
    kinds=Counter();types=Counter();malformed=[];headers=Counter();ioas=Counter();alignment_errors=[]
    controls={};expected_controls=defaultdict(lambda:[[],[],[]])
    for line in proc.stdout.splitlines():
        values=line.split('\t');values+=['']*(13-len(values));number,ks,ts,bad=values[:4]
        if ks or any(values[10:13]):
            controls[int(number)]=[[int(x,0) for x in v.split(',') if x] for v in values[10:13]]
        for x in filter(None,ks.split(',')):kinds[int(x,0)]+=1
        for x in filter(None,ts.split(',')):types[int(x,0)]+=1
        if bad:malformed.append(int(number))
        columns=[[int(x,0) for x in v.split(',') if x] for v in [ts,*values[4:9]]]
        if len({len(c) for c in columns})>1:alignment_errors.append(int(number))
        else:
            for header in zip(*columns):headers[(int(number),*header)]+=1
        for x in filter(None,values[9].split(',')):ioas[(int(number),int(x,0))]+=1
    expected={int(k):v for k,v in semantic['asdu_types'].items()}
    comparable=semantic['transport_integrity']['clean'] and semantic['semantic_components']['intrinsic_checks']['failed']==0 and semantic['coverage']['type_support_percent'] in (None,100) and all(len(m['packet_numbers'])==1 for m in semantic['messages']) and not any(semantic['coverage'].get(k,0) for k in ['gap_bytes','conflict_bytes','duplicate_bytes','uninspected_bytes'])
    expected_headers=Counter();expected_ioas=Counter()
    for m in semantic['messages']:
        control=expected_controls[max(m['packet_numbers'])]
        if m['ns'] is not None:control[0].append(m['ns'])
        if m['nr'] is not None:control[1].append(m['nr'])
        if m['u'] is not None:control[2].append(m['u']>>2)
        a=m.get('asdu')
        if a:
            frame=max(m['packet_numbers'])
            expected_headers[(frame,a['type_id'],a['cot'],a['oa'],a['ca'],a['declared_objects'],int(a['sq']))]+=1
            expected_ioas.update((frame,o['ioa']) for o in a['objects'])
    matches=dict(type_counts=dict(types)==expected,apdu_count=sum(kinds.values())==semantic['semantic']['total'],
                 per_packet_asdu_headers=not alignment_errors and headers==expected_headers,per_packet_ioas=ioas==expected_ioas,
                 per_packet_tx_rx_u=controls==expected_controls) if comparable else None
    return dict(status='agree' if comparable and all(matches.values()) and not malformed else 'disagree' if comparable else 'not_comparable',
                matches=matches,apdu_count=sum(kinds.values()),asdu_types=dict(types),malformed_frames=malformed,
                note='count/header/IOA and per-packet Tx/Rx/U list agreement for supported, structurally valid, checksum-clean captures without gaps, overlap or APDU fragmentation; not a full semantic or value-field certification')


def business_observations(semantic):
    from numpy import quantile
    families={};duration_counts=defaultdict(list)
    for o in semantic['interaction_instances']:
        if o['status']=='pass' and o.get('duration_s') is not None:duration_counts[o['family']].append(o['duration_s']*1000)
    occurrences=Counter()
    for m in semantic['messages']:
        occurrences[m['kind']+'_apdus']+=1
        a=m.get('asdu')
        if a:
            if a['type_id']==100 and a['cot']==6:occurrences['interrogation_requests']+=1
            if a['type_id']==103 and a['cot']==6:occurrences['clock_requests']+=1
            if a['negative'] or a['cot'] in (44,45,46,47):occurrences['negative_or_error_responses']+=1
    for name in ('link_transaction','interrogation','clock_sync','deactivation'):
        m=semantic['interaction']['families'].get(name,metric([]));durations=duration_counts[name]
        outcomes=Counter('rejected' if o['rule']=='negative_response' else 'cancelled' if o['rule']=='transaction_cancelled' else 'positive_completed' for o in semantic['interaction_instances'] if o['family']==name and o['status']=='pass' and o.get('response_observed'))
        families[name]=dict(m,outcomes=dict(outcomes),completed_observed=sum(outcomes.values()),latency_observations=len(durations),latency_ms_p50_p90=quantile(durations,[.5,.9]).tolist() if durations else None)
    object_quality=Counter()
    for m in semantic['messages']:
        for o in m.get('asdu',{}).get('objects',[]):
            object_quality['objects']+=1
            monitoring=m.get('asdu',{}).get('type_id') not in (100,103)
            object_quality['measurement_objects']+=monitoring
            if monitoring:object_quality['reported_usable_measurements']+=not(o['nonfinite'] or o['quality'] is not None and o['quality']&128)
            object_quality['nonfinite_values']+=bool(o['nonfinite'])
            object_quality['quality_marked_invalid']+=bool(o['quality'] is not None and o['quality']&128)
            object_quality['timestamps_marked_invalid']+=bool(o.get('timestamp_marked_invalid'))
    object_quality=dict(object_quality)
    n=object_quality.get('measurement_objects',0)
    object_quality['reported_usable_percent']=100*object_quality.get('reported_usable_measurements',0)/n if n else None
    clocks=[o for o in semantic['interaction_instances'] if 'timestamp_echo_equal' in o]
    return dict(transactions=families,observed_counts=dict(occurrences),
                requests_per_1000_I_apdus={k:1000*occurrences[k]/occurrences['I_apdus'] if occurrences['I_apdus'] else None for k in ('interrogation_requests','clock_requests')},data_quality=dict(object_quality),
                clock_exact_echo_fraction=sum(o['timestamp_echo_equal'] for o in clocks)/len(clocks) if clocks else None,
                note='zero observed transactions is not a 100% completion result; invalid-quality flags are not inherently protocol violations')


def evaluate_quality(path,expected=None,profile=None,capture_mode='unknown',tshark=None,full_trace=False,ports=(2404,),max_flow_bytes=64*1024**2,max_capture_bytes=256*1024**2):
    start=time.monotonic();s=evaluate_pcap(path,ports=ports,profile=profile,capture_mode=capture_mode,max_flow_bytes=max_flow_bytes,max_capture_bytes=max_capture_bytes)
    task=task_checks(path,s,expected)
    result=dict(report_version='iec104-quality-v4',input=s['input'],input_sha256=s['sha256'],
                protocol=s,task=task,business=business_observations(s),independent_decoder=independent_tshark(path,s,tshark),
                not_assessed=dict(fidelity='reference data required; use run_quality_suite for the paired benchmark',device_acceptance='offline PCAP does not demonstrate receiver acceptance',
                                  attack_effect='no target load/availability or per-packet attack-effect ground truth',
                                  physical_process='point contracts/ranges do not provide a dynamic physical-process model'),
                elapsed_s=time.monotonic()-start)
    site=s['site_semantics']
    result['site_business_gate']=dict(status='not_assessed' if site.get('accepted') is None else 'configured_site_contract_pass' if site['accepted'] else 'configured_site_contract_not_met',
                                     scope='separate from protocol gate; only the explicitly bound reviewed point contract')
    from .semantic import file_sha256
    if file_sha256(path)!=s['sha256']:raise ValueError('Capture changed during quality checks')
    if not s['transport_integrity']['clean']:
        gate='wire_failure' if s['transport_integrity']['summary']['failed'] else 'insufficient_wire_evidence'
    elif not s['acceptance']['eligible']:gate='insufficient_semantic_evidence'
    elif not s['acceptance']['semantic_over_90'] or not s['acceptance']['flow_macro_over_90']:gate='semantic_threshold_not_met'
    elif task['configured'] and (task['summary']['failed'] or task['summary']['unknown']):gate='task_contract_not_met'
    elif s['external_profile']['configured'] and not s['external_profile']['all_requirements_met']:gate='configured_profile_not_met'
    elif result['independent_decoder']['status']=='disagree':gate='decoder_disagreement_requires_review'
    elif s['interaction']['failed']:gate='interaction_violations'
    elif s['interaction']['unknown']:gate='primary_pass_interaction_partial'
    else:gate='assessed_protocol_and_task_checks_pass'
    result['protocol_and_task_gate']=dict(status=gate,scope='not a fidelity, physical correctness or attack-effect certificate')
    if not full_trace:
        result['protocol']['trace_summary']=dict(messages=len(s['messages']),interaction_instances=len(s['interaction_instances']),positive_traces_omitted=True)
        for name in ('messages','interaction_instances','diagnostics'):result['protocol'].pop(name,None)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('pcap',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ports',type=int,nargs='+',default=[2404]);ap.add_argument('--max-flow-bytes',type=int,default=64*1024**2);ap.add_argument('--max-capture-bytes',type=int,default=256*1024**2)
    ap.add_argument('--profile',type=Path);ap.add_argument('--expectations',type=Path)
    ap.add_argument('--full-trace',action='store_true')
    ap.add_argument('--capture-mode',choices=['unknown','synthetic'],default='unknown');ap.add_argument('--tshark')
    a=ap.parse_args()
    if a.out.resolve()==a.pcap.resolve():ap.error('output must not overwrite input')
    r=evaluate_quality(a.pcap,json.loads(a.expectations.read_text()) if a.expectations else None,
                       json.loads(a.profile.read_text()) if a.profile else None,a.capture_mode,a.tshark,a.full_trace,ports=a.ports,max_flow_bytes=a.max_flow_bytes,max_capture_bytes=a.max_capture_bytes)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(semantic=r['protocol']['semantic'],interaction=r['protocol']['interaction']['rate_percent'],task=r['task']['summary'],independent=r['independent_decoder']['status']),ensure_ascii=False))

if __name__=='__main__':main()
