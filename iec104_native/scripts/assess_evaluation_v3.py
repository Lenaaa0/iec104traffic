"""Reproducible v2/v3 comparison, corpus exposure audit and harder utility tasks.
Run from repository root. No model fitting or network traffic transmission.
"""
import argparse,importlib.util,json,os,subprocess,sys
from collections import Counter
from pathlib import Path
from iec104_native.evaluation.semantic import evaluate_pcap,file_sha256
from iec104_native.evaluation.canonical import pcap_runs
from iec104_native.evaluation.fidelity import distribution_report
from iec104_native.evaluation.hard_utility import hard_utility_report
from iec104_native.evaluation.quality import independent_tshark


def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def compact(r):
    return {k:r[k] for k in ('rule_version','sha256','semantic','interaction','asdu_types','coverage','acceptance','site_semantics') if k in r} | dict(error_rules=dict(Counter(x['rule'] for x in r['errors'])))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('reports/evaluation_v3_2026-12-11'));a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    frozen=out/'baseline/evaluation'
    spec=importlib.util.spec_from_file_location('baseline_eval',frozen/'__init__.py',submodule_search_locations=[str(frozen)])
    pkg=importlib.util.module_from_spec(spec);sys.modules['baseline_eval']=pkg;spec.loader.exec_module(pkg)
    from baseline_eval.semantic import evaluate_pcap as old_evaluate
    tshark=Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
    env=dict(os.environ,LD_LIBRARY_PATH=str(tshark.parent.parent/'lib/x86_64-linux-gnu'))
    reference=Path('reports/evaluation_v2_2026-12-08/raw_reference');manifest=json.loads((reference/'manifest.json').read_text())
    raw=Path('/root/autodl-tmp/users/zln/data/sandi2024/raw_iec104/raw/iec104/attack-data/capture104-floodattack.pcap')
    # Conservatively mark the entire historical train+validation lineage exposed.
    exposed=set(range(1,28,2))|{31,33};test={37,39};extra={29,35}
    assert not (exposed & (test|extra))
    rp=out/'reference';rp.mkdir(exist_ok=True)
    expanded=rp/'flood-retrospective-4flows.pcap'
    subprocess.run([str(tshark),'-n','-r',str(raw),'-Y',' || '.join(f'tcp.stream == {i}' for i in sorted(test|extra)),'-F','pcap','-w',str(expanded)],env=env,check=True,capture_output=True)
    # TShark original stream numbers are used only for source lineage, not scoring.
    p=subprocess.run([str(tshark),'-n','-r',str(raw),'-Y','iec60870_asdu.typeid','-T','fields','-e','tcp.stream','-e','iec60870_asdu.typeid'],env=env,check=True,capture_output=True,text=True)
    stream_types={}
    for line in p.stdout.splitlines():
        sid,ts=line.split('\t');c=stream_types.setdefault(int(sid),Counter());c.update(map(int,ts.split(',')))
    corpus=dict(source=str(raw),source_sha256=file_sha256(raw),capture_count=1,
        roles={'original_test':dict(streams=sorted(test),role='retrospective temporal test, reused during development'),
               'expanded_retrospective':dict(streams=sorted(test|extra),path=str(expanded),sha256=file_sha256(expanded),role='not optimizer train/validation; same capture, previously inspected; NOT blind'),
               'full_source_stress':dict(streams=sorted(stream_types),role='contains training and validation sources; NOT held-out quality evidence')},
        flows=[dict(original_tcp_stream=s,asdu_counts=dict(c),training_lineage_exposed=s in exposed,retrospective_test=s in test|extra) for s,c in sorted(stream_types.items())],
        warning='Flows/windows are not independent sites or attack episodes. Never substitute the full-source pool for held-out results.')
    save(out/'reference_audit.json',corpus)
    print('reference lineage audited',len(stream_types),flush=True)
    results={'comparison':{},'reference_comparison':{},'hard_utility':None}
    checks={};datasets={};synthetics={};genroot=Path('reports/sender_joint_repair_2026-12-10/after_v2')
    for scene in ('normal','flood'):
        datasets[scene]={};synthetics[scene]=[]
        for role in ('train_source','test'):
            item=manifest['subsets'][f'{scene}_{role}'];path=Path(item['path']);assert file_sha256(path)==item['sha256'];checks[str(path)]=item['sha256']
            datasets[scene][role]=pcap_runs(path,f'{scene}-{role}',flood=scene=='flood')[0]
        for path in sorted(genroot.glob(f'{scene}-*.pcap')):
            checks[str(path)]=file_sha256(path)
            b=old_evaluate(path,capture_mode='synthetic');r=evaluate_pcap(path,capture_mode='synthetic')
            results['comparison'][path.name]=dict(before=compact(b),after=compact(r))
            # Same captures and frozen features: evaluator extension must not alter old scores.
            assert b['semantic']==r['semantic'] and b['interaction']==r['interaction']
            synthetics[scene]+=pcap_runs(path,'generated-'+path.stem,flood=scene=='flood')[0]
            print('same-capture check',path.name,r['semantic']['rate_percent'],flush=True)
    full=None;expanded_runs=None
    for role,path in [('original_test',reference/'flood-test.pcap'),('expanded_retrospective',expanded),('full_source_stress',raw)]:
        b=old_evaluate(path);r=evaluate_pcap(path);runs,meta=pcap_runs(path,role,flood=True)
        results['reference_comparison'][role]=dict(before=compact(b),after=compact(r),adapter=meta,similarity_to_current_generated=distribution_report(runs,synthetics['flood']))
        checks[str(path)]=file_sha256(path)
        print('reference',role,r['coverage']['type_support_percent'],flush=True)
    print('hard utility start',flush=True)
    results['hard_utility']=hard_utility_report(datasets['normal']['train_source'],datasets['flood']['train_source'],datasets['normal']['test'],datasets['flood']['test'],synthetics['normal'],synthetics['flood'])
    save(out/'results.json',results)
    print('hard utility done',flush=True)
    # Persist literal protocol mutation controls, with independent wire decoding.
    from iec104_native.scripts.accept_semantic import apdu,packets
    from scapy.all import wrpcap
    cases={
        'type5_valid':(5,bytes.fromhex('ff00'),None),
        'type21_valid':(21,bytes.fromhex('0080'),None),
        'type32_valid':(32,bytes.fromhex('3f000000000001011a'),None),
        'type5_reserved_quality':(5,bytes.fromhex('0002'),'quality_reserved'),
        'type21_extra_byte':(21,bytes.fromhex('000000'),'object_length'),
        'type32_bad_month':(32,bytes.fromhex('000000000000010d1a'),'time_value'),
        'type32_reserved_time':(32,bytes.fromhex('00000000400001011a'),'time_reserved')}
    controls={};cp=out/'controls';cp.mkdir(exist_ok=True)
    for name,(tid,body,rule) in cases.items():
        path=cp/(name+'.pcap');wrpcap(str(path),packets([(1,apdu(0,0,tid=tid,body=body))],False));r=evaluate_pcap(path,capture_mode='synthetic')
        ok=(r['semantic']['rate_percent']==100 and not r['errors']) if rule is None else any(e['rule']==rule for e in r['errors'])
        assert ok,(name,r['errors'])
        independent=independent_tshark(path,r,tshark)
        if rule is None:assert independent['status']=='agree',independent
        controls[name]=dict(expected_rule=rule,verified=ok,evaluation=compact(r),independent=independent)
    save(out/'controls.json',controls)
    model=Path('iec104_native/output/sandi_fields/scene.pt');assert file_sha256(model)=='00e0e43402e5bb7be5fca23db63bb37ce385434a2f5e8fbe0baf654b23c8057c'
    assert all(file_sha256(p)==h for p,h in checks.items())
    save(out/'verification.json',dict(inputs_unchanged=True,scene_pt_sha256=file_sha256(model),input_sha256=checks,
        source_sha256={str(p):file_sha256(p) for p in Path('iec104_native/evaluation').glob('*.py')},
        frozen_baseline_sha256={str(p):file_sha256(p) for p in frozen.glob('*.py')},
        controls_passed=len(controls),scope='no generator edits; fixed v2 feature vocabulary; additional tasks versioned separately'))
    print('DONE',flush=True)

if __name__=='__main__':main()
