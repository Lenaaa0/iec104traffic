"""Reproducible GPU regression and real Chinese CLI acceptance for shared scenes."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from iec104_native.shared_scene import DEFAULT_ADAPTER, ROOT, generate_full


def independent(path, expected_budgets, sender_only=False, rate=None):
    from iec104_native.sandi_peft.wire import tshark
    from iec104_native.scripts.make_rate_flood import verify_rate_capture
    executable = Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
    result = tshark(path, executable)
    assert result['packets'] == sum(expected_budgets), result
    assert list(result['streams'].values()) == expected_budgets, result
    assert not result['undecoded_payload'] and not result['flagged_frames'], result
    if sender_only:
        result['rate'] = verify_rate_capture(path, expected_budgets, rate, True)
    return result


def run(args):
    import torch
    from iec104_native.sandi_fields.model import load
    from iec104_native.scripts.make_rate_flood import generate_rate

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path=args.out/'acceptance.json'
    report=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    expected_hash=hashlib.sha256(DEFAULT_ADAPTER.read_bytes()).hexdigest()
    if report and report.get('checkpoint_sha256') != expected_hash:
        raise ValueError('Acceptance directory belongs to another checkpoint')
    report.update(checkpoint_sha256=expected_hash, source_revision='working tree', started=time.time())
    def save():summary_path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    def record(name,path,result,budgets,section,rate=None):
        assert result['verified'] and result['budgets']==budgets
        assert result['checkpoint']['sha256']==expected_hash
        assert result['checkpoint']['scene_conditioned']
        assert result['scene_id']==int(result['scenario']=='flood')
        assert result['scene_token']==264+result['scene_id']
        assert ('sandi_flood' if result['scenario']=='flood' else 'sandi2') in result['catalog']['path']
        if result['scenario']=='normal':assert result['constraints']=='transactions'
        verdict=independent(path,budgets,result['sender_only'],rate)
        section[name]=dict(file=str(path),budgets=budgets,checkpoint=result['checkpoint'],
                          scenario=result['scenario'],constraints=result['constraints'],
                          catalog=result['catalog'],validation=result['validation'],independent=verdict)
        save()
        print('PASS',name,'packets',sum(budgets),flush=True)

    if args.phase in ('regression','all'):
        report['regression']={};save()
        net=load(DEFAULT_ADAPTER,require_scene=True)
        section=report['regression']
        for seed in (927,928,929):
            for scene in ('normal','flood'):
                name=f'{scene}-{seed}'
                path=args.out/(name+'.pcap')
                count=500 if scene=='normal' else 128
                options={} if scene=='normal' else dict(gap_cap=20000,single_object=True)
                r=generate_full(scene,packets=count,out=path,seed=seed,
                                station=6 if scene=='normal' else 5,model=net,**options)
                record(name,path,r,[count],section)
            name=f'rate-flood-{seed}';path=args.out/(name+'.pcap')
            r=generate_rate(packets=64,rate=3000,sender_only=True,out=path,seed=seed,model=net)
            record(name,path,r,[64],section,3000)
        for station in (1,3,5):
            name=f'normal-station-{station}';path=args.out/(name+'.pcap')
            r=generate_full('normal',packets=96,out=path,seed=928,station=station,model=net)
            record(name,path,r,[96],section)
        for name,options,budgets in [
            ('normal-each',dict(sessions=2,packets=40,scope='each'),[40,40]),
            ('normal-total',dict(sessions=3,packets=53),[18,18,17]),
            ('normal-minimum',dict(packets=8),[8]),
        ]:
            path=args.out/(name+'.pcap')
            r=generate_full('normal',out=path,seed=929,model=net,**options)
            record(name,path,r,budgets,section)
        for name,options,budgets in [
            ('rate-full-count',dict(sessions=2,packets=65,rate=7,sender_only=False),[33,32]),
            ('rate-single',dict(packets=1,rate=7,sender_only=True),[1]),
            ('rate-fractional',dict(packets=5,rate=2.5,sender_only=True),[5]),
        ]:
            path=args.out/(name+'.pcap')
            r=generate_rate(out=path,seed=929,model=net,**options)
            record(name,path,r,budgets,section,options['rate'])
        gi=sum(r['validation'].get('general_interrogation',{}).get('complete',0)
               for r in section.values() if r['scenario']=='normal')
        clocks=sum(r['validation'].get('clock_sync',{}).get('matched',0)
                   for r in section.values() if r['scenario']=='normal')
        assert gi>0 and clocks>0, 'Regression must exercise GI and clock synchronization'
        report['regression_totals']=dict(captures=len(section),packets=sum(sum(r['budgets']) for r in section.values()),
                                         completed_gi=gi,matched_clocks=clocks)
        report['regression_passed']=True;save()
        del net;gc.collect();torch.cuda.empty_cache()

    if args.phase in ('e2e','all'):
        report['e2e']={};save()
        cases=[
            ('normal-default','生成正常 IEC-104 流量','normal',[32],None),
            ('normal-each','生成两条正常连接，每条四十个包','normal',[40,40],None),
            ('normal-total','生成两条正常连接，一共三十五个包','normal',[18,17],None),
            ('flood-count','生成洪泛流量，共40个包','flood',[40],None),
            ('flood-rate','生成洪泛流量，每秒3000包，共12个包','flood',[12],3000),
            ('flood-duration','生成洪泛流量，每秒7包，持续2秒','flood',[14],7),
            ('flood-count-duration','生成洪泛流量，共35包，持续2秒','flood',[35],17.5),
            ('flood-one','生成洪泛流量，共1包，每秒7包','flood',[1],7),
        ]
        for name,text,scene,budgets,rate in cases:
            path=args.out/('e2e-'+name+'.pcap')
            cmd=[sys.executable,'-m','iec104_native.scripts.run_instruction',
                 '--instruction',text,'--out',str(path),'--seed','928','--verbose']
            print('E2E',text,flush=True)
            proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
            (args.out/('e2e-'+name+'.log')).write_text(proc.stdout+'\n'+proc.stderr)
            if proc.returncode:
                raise RuntimeError(f'E2E failed: {name}; see saved log')
            rp=path.with_suffix('.report.json')
            if not rp.exists():raise RuntimeError(f'No capture/report from instruction: {name}')
            r=json.loads(rp.read_text())
            assert r['scenario']==scene
            assert r['instruction_parse']['instruction']==text
            assert r['instruction_parse']['request']['task']=='iec104.'+scene
            record(name,path,r,budgets,report['e2e'],rate)
            report['e2e'][name]['instruction_parse']=r['instruction_parse'];save()
        hashes={r['checkpoint']['sha256'] for r in report['e2e'].values()}
        assert hashes=={expected_hash}
        report['e2e_passed']=True;save()
    report['finished']=time.time();save()
    print('DONE',summary_path,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=('regression','e2e','all'),default='all')
    ap.add_argument('--out',type=Path,default=ROOT/'reports/shared_scene_integration_2026-12-08')
    run(ap.parse_args())
