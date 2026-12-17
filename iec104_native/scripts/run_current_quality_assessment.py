"""Final current-artifact assessment with fixed expectations and real-reference checks."""
from pathlib import Path
from collections import Counter
import argparse,json,os
from iec104_native.evaluation.quality import evaluate_quality
from iec104_native.evaluation.semantic import file_sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--references',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    root=Path('reports/generation_quality_fix_2026-12-08');model=Path('iec104_native/output/sandi_fields/scene.pt');model_hash=file_sha256(model)
    exe=Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
    expected={**{f'normal-{s}':{'packets':500,'flows':1} for s in (927,928,929)},**{f'flood-{s}':{'packets':128,'flows':1} for s in (927,928,929)},
              **{f'normal-station-{s}':{'packets':40,'flows':1} for s in (1,3,5)},'rate-35':{'packets':35,'flows':1,'rate_pps':17.5,'nominal_duration_s':2},
              'rate-64':{'packets':64,'flows':1,'rate_pps':3000},'cli-normal':{'packets':32,'flows':1},'cli-flood':{'packets':12,'flows':1,'rate_pps':3000}}
    paths=sorted((root/'after').glob('*.pcap'))+[root/'cli-normal.pcap',root/'cli-flood.pcap'];hashes={str(p):file_sha256(p) for p in paths};rows=[];producer=[]
    for p in paths:
        r=evaluate_quality(p,expected[p.stem],capture_mode='synthetic',tshark=str(exe))
        (a.out/(p.stem+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
        s=r['protocol'];rows.append(dict(name=p.stem,packets=s['packet_count'],apdus=s['semantic']['total'],semantic=s['semantic'],
          interaction=s['interaction'],coverage=s['coverage'],flow_macro=s['flow_macro_semantic_percent'],wire=s['transport_integrity']['summary'],
          task=r['task'],business=r['business'],independent=r['independent_decoder'],gate=r['protocol_and_task_gate'],rule_inventory=s['rule_inventory']))
        report_path=p.with_suffix('.report.json')
        if report_path.exists():
            g=json.loads(report_path.read_text());stats=[x.get('field_sampling',{}) for x in g.get('stats',[])] or g.get('field_sampling',[])
            if isinstance(stats,dict):stats=[stats]
            c=Counter()
            for x in stats:c.update({k:v for k,v in x.items() if isinstance(v,(int,float))})
            producer.append(dict(capture=str(p),capture_sha256=hashes[str(p)],report=str(report_path),report_sha256=file_sha256(report_path),
                checkpoint=g.get('checkpoint'),fixed_tokens=c.get('fixed_tokens',0),sampled_tokens=c.get('sampled_tokens',0),
                constrained_argmax=c.get('constrained_argmax',0),
                fixed_token_fraction=c.get('fixed_tokens',0)/(c.get('fixed_tokens',0)+c.get('sampled_tokens',0)) if c.get('fixed_tokens',0)+c.get('sampled_tokens',0) else None,
                masked_argmax_fraction=c.get('constrained_argmax',0)/c['sampled_tokens'] if c.get('sampled_tokens') else None,
                evidence_scope='producer self-report paired by filename, not an independently authenticated PCAP origin or unconstrained-model quality score'))
        print('GENERATED',p.stem,s['semantic']['rate_percent'],r['protocol_and_task_gate']['status'],flush=True)
    (a.out/'generated_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    (a.out/'producer_diagnostics.json').write_text(json.dumps(producer,ensure_ascii=False,indent=2))
    refs={}
    for scene in ['normal','flood']:
        for role in ['test','unused']:
            p=a.references/f'{scene}-{role}.pcap'
            r=evaluate_quality(p,capture_mode='unknown',tshark=str(exe))
            (a.out/f'real-{scene}-{role}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
            s=r['protocol'];refs[scene+'_'+role]=dict(semantic=s['semantic'],interaction=s['interaction'],coverage=s['coverage'],wire=s['transport_integrity']['summary'],
                business=r['business'],independent=r['independent_decoder'],errors_by_rule=dict(Counter(e['rule'] for e in s['errors'])),unknowns_by_rule=dict(Counter(e['rule'] for e in s['unknowns'])))
            print('REAL',scene,role,s['semantic']['rate_percent'],s['semantic']['coverage_percent'],s['interaction']['rate_percent'],flush=True)
    # Controlled audit: same raw bytes and same evaluator, only the explicit echo contract differs.
    r=evaluate_quality(a.references/'normal-test.pcap',profile={'name':'strict_echo_audit','clock_response':'echo'},capture_mode='unknown')
    echo_errors=[e for e in r['protocol']['errors'] if e['rule']=='response_mismatch']
    (a.out/'clock_contract_audit.json').write_text(json.dumps(dict(strict_echo_mismatches=len(echo_errors),examples=echo_errors[:5],
        generic_clock_echo_fraction=refs['normal_test']['business']['clock_exact_echo_fraction'],
        explanation='strict echo is a configurable convention, not a universal IEC104 rule; official lib60870 example uses current device time in ACT_CON',
        source='https://github.com/mz-automation/lib60870/blob/master/lib60870-C/examples/cs104_server/simple_server.c'),ensure_ascii=False,indent=2))
    (a.out/'reference_summary.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2))
    assert file_sha256(model)==model_hash and all(file_sha256(p)==h for p,h in hashes.items())
    (a.out/'manifest.json').write_text(json.dumps(dict(generator_sha256=model_hash,input_sha256=hashes,expectations=expected,
         evaluator_source_sha256={str(p):file_sha256(p) for p in Path('iec104_native/evaluation').glob('*.py')},runner_sha256=file_sha256(__file__)),indent=2))
    print('ASSESSMENT COMPLETE; generator and input PCAPs unchanged',flush=True)

if __name__=='__main__':main()
