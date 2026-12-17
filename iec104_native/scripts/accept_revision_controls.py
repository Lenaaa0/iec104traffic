"""Frozen semantic checks for packet/rate controls on revised production paths."""
import argparse,json,os,gc,subprocess,sys
from pathlib import Path
from iec104_native.shared_scene import generate_full,DEFAULT_ADAPTER
from iec104_native.sandi_fields.model import load
from iec104_native.scripts.make_rate_flood import generate_rate
from iec104_native.evaluation.quality import evaluate_quality
from iec104_native.evaluation.semantic import file_sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    m=load(DEFAULT_ADAPTER,require_scene=True);sha=file_sha256(DEFAULT_ADAPTER);results=[];exe=Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
    cases=[('normal-each',{'sessions':2,'packets':40,'scope':'each'},{'packets':80,'flows':2}),('normal-total',{'sessions':3,'packets':53},{'packets':53,'flows':3}),('normal-minimum-business',{'packets':9},{'packets':9,'flows':1})]
    cases += [(f'normal-station-{s}',{'packets':40,'station':s},{'packets':40,'flows':1}) for s in [1,3,5]]
    for name,options,expected in cases:
        p=a.out/(name+'.pcap');r=generate_full('normal',out=p,model=m,seed=2410,**options);q=evaluate_quality(p,expected,capture_mode='synthetic',tshark=str(exe))
        assert q['protocol_and_task_gate']['status']=='assessed_protocol_and_task_checks_pass',(name,q['protocol']['errors']);assert r['checkpoint']['sha256']==sha
        (a.out/(name+'.quality.json')).write_text(json.dumps(q,ensure_ascii=False,indent=2));results.append(dict(name=name,checkpoint_sha256=sha,gate=q['protocol_and_task_gate'],task=q['task'],semantic=q['protocol']['semantic']));print('PASS',name,flush=True)
    for name,packets,rate in [('rate-fractional',35,17.5)]:
        p=a.out/(name+'.pcap');r=generate_rate(out=p,packets=packets,rate=rate,sender_only=True,model=m,seed=2410);q=evaluate_quality(p,{'packets':packets,'flows':1,'rate_pps':rate,'nominal_duration_s':packets/rate},capture_mode='synthetic',tshark=str(exe))
        assert q['protocol']['acceptance']['semantic_over_90'] and q['task']['summary']['failed']==0;assert q['protocol']['interaction']['rate_percent'] is None;assert r['checkpoint']['sha256']==sha
        (a.out/(name+'.quality.json')).write_text(json.dumps(q,ensure_ascii=False,indent=2));results.append(dict(name=name,checkpoint_sha256=sha,gate=q['protocol_and_task_gate'],task=q['task'],semantic=q['protocol']['semantic']));print('PASS',name,flush=True)
    del m
    import torch
    torch.cuda.empty_cache();gc.collect()
    cli_cases=[('cli-normal','生成正常IEC104流量，共32个包',{'packets':32,'flows':1}),
               ('cli-flood-1s-3000','生成洪泛流量，持续1秒，每秒3000个包',{'packets':3000,'flows':1,'rate_pps':3000,'nominal_duration_s':1}),
               ('cli-portscan','生成端口扫描流量，扫描2000个端口',{'packets':2000})]
    for name,instruction,expected in cli_cases:
        p=a.out/(name+'.pcap')
        with (a.out/(name+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-u','-m','iec104_native.scripts.run_instruction','--instruction-device','cpu','--instruction',instruction,'--seed','2410','--out',str(p),'--verbose'],
                           stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8'))
        if name=='cli-portscan':
            from iec104_native.scripts.assess_generation_regression import scan_stats
            q=scan_stats(p,2000);assert q['packet_budget_match'] and q['syn_fraction']==1 and q['wire']['failed']==0 and q['wire']['unknown']==0
        else:
            q=evaluate_quality(p,expected,capture_mode='synthetic',tshark=str(exe));assert q['protocol']['acceptance']['semantic_over_90'] and q['task']['summary']['failed']==0
            assert q['protocol_and_task_gate']['status']==('assessed_protocol_and_task_checks_pass' if name=='cli-normal' else 'primary_pass_interaction_partial')
            r=json.loads(p.with_suffix('.report.json').read_text());assert r['checkpoint']['sha256']==sha
        (a.out/(name+'.quality.json')).write_text(json.dumps(q,ensure_ascii=False,indent=2))
        results.append(dict(name=name,input_sha256=file_sha256(p),expected=expected,passed=True));print('PASS',name,flush=True)
    (a.out/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
