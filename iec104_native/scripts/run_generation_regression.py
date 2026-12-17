"""Generate a declared fresh cohort, recording exact checkpoint and requests."""
import argparse,gc,json,time,hashlib,os
from pathlib import Path
import torch
from iec104_native.shared_scene import generate_full,DEFAULT_ADAPTER
from iec104_native.sandi_fields.model import load


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--adapter',type=Path,default=DEFAULT_ADAPTER);ap.add_argument('--seeds',type=int,nargs='+',default=[2401,2402,2403,2404,2405]);ap.add_argument('--normal-packets',type=int,default=1000);ap.add_argument('--flood-packets',type=int,default=512);ap.add_argument('--scan-packets',type=int,default=2000);ap.add_argument('--scene-order',choices=['normal-first','flood-first'],default='normal-first');ap.add_argument('--resume',action='store_true');ap.add_argument('--skip-scenes',action='store_true');ap.add_argument('--skip-scan',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    manifest=dict(inference_runtime="int8" if os.environ.get("TRAFFICLLM_INFERENCE_INT8")=="1" else "bfloat16",seeds=a.seeds,requests={'normal':a.normal_packets,'flood':a.flood_packets,'scan':a.scan_packets},scene_checkpoint_sha256=sha(a.adapter),files=[],generator_sources={str(p):sha(p) for folder in ['sandi_fields','sandi_portscan'] for p in (Path('iec104_native')/folder).glob('*.py')});manifest['generator_sources']['iec104_native/shared_scene.py']=sha('iec104_native/shared_scene.py')
    if a.resume and (a.out/'cohort.json').exists():
        old=json.loads((a.out/'cohort.json').read_text())
        for key in ['seeds','requests','scene_checkpoint_sha256','generator_sources','inference_runtime']:
            if old[key]!=manifest[key]:raise ValueError(f"Cannot resume changed cohort {key}")
        for item in old['files']:
            if sha(item['path'])!=item['sha256']:raise ValueError('Cannot resume changed capture')
        manifest=old
    # This historical runner calls generate_full and budgets only three scan seeds.
    # Make both assumptions explicit for the independent cohort evaluator.
    manifest.update(flood_view='full_bidirectional',scan_seeds=a.seeds[:3])
    completed={(x['scene'],x['seed']) for x in manifest['files']}
    def save(): (a.out/'cohort.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    save()
    if not a.skip_scenes:
        m=load(a.adapter,require_scene=True)
        scene_jobs=[('normal',6,a.normal_packets),('flood',5,a.flood_packets)]
        if a.scene_order=='flood-first':scene_jobs.reverse()
        for scene,station,count in scene_jobs:
            for seed in a.seeds:
                if (scene,seed) in completed:continue
                p=a.out/f'{scene}-{seed}.pcap';t=time.monotonic();print('BEGIN',scene,seed,flush=True)
                r=generate_full(scene,packets=count,out=p,seed=seed,station=station,model=m,adapter=a.adapter)
                manifest['files'].append(dict(scene=scene,seed=seed,path=str(p),sha256=sha(p),checkpoint_sha256=r['checkpoint']['sha256'],packets=count,elapsed_s=time.monotonic()-t));save();print('DONE',scene,seed,round(time.monotonic()-t,1),flush=True)
        del m;gc.collect();torch.cuda.empty_cache()
    if not a.skip_scan:
        from iec104_native.sandi_portscan.model import load as load_scan
        from iec104_native.sandi_portscan.generate import Generator,domain_ports
        from iec104_native.scripts.make_portscan_pcap import ADAPTER,DATA_DIR,build_packets,verify
        from scapy.all import wrpcap
        import random
        sm=load_scan(ADAPTER);domain=domain_ports(json.loads((DATA_DIR/'manifest.json').read_text()));g=Generator(sm,.75,domain)
        manifest['scan_checkpoint_sha256']=sha(ADAPTER)
        for seed in a.seeds[:3]:
            if ('portscan',seed) in completed:continue
            p=a.out/f'portscan-{seed}.pcap';t=time.monotonic();print('BEGIN scan',seed,flush=True);probes,stats=g.sequence(a.scan_packets,None,seed)
            wrpcap(str(p),build_packets([probes],random.Random(seed).randrange(30000,64000)));v=verify(p,a.scan_packets,set(domain));p.with_suffix('.report.json').write_text(json.dumps(dict(seed=seed,sampling=stats,verification=v,adapter_sha256=sha(ADAPTER)),indent=2))
            manifest['files'].append(dict(scene='portscan',seed=seed,path=str(p),sha256=sha(p),packets=a.scan_packets,elapsed_s=time.monotonic()-t));save();print('DONE scan',seed,round(time.monotonic()-t,1),flush=True)
    print('COHORT COMPLETE',flush=True)

if __name__=='__main__':main()
