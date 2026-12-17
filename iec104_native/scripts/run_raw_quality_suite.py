"""Primary v2 fidelity benchmark on independent raw-PCAP APDU decoding."""
import argparse,json,os,platform,time
from pathlib import Path
import numpy as np,scipy,sklearn,scapy
from iec104_native.evaluation.semantic import file_sha256
from iec104_native.evaluation.canonical import pcap_runs
from iec104_native.evaluation.fidelity import (window_rows,discriminator,distribution_report,point_report,copying_report,distance_to_training,utility_report,matched_point_coverage)
from iec104_native.evaluation.quality import evaluate_quality


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--references',type=Path,required=True)
    ap.add_argument('--captures',type=Path,default=Path('reports/generation_quality_fix_2026-12-08/after'));ap.add_argument('--permutations',type=int,default=99);ap.add_argument('--bootstrap',type=int,default=300)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    ref=json.loads((a.references/'manifest.json').read_text());model=Path('iec104_native/output/sandi_fields/scene.pt');mh=file_sha256(model)
    meta={};datasets={};synthetics={};source_hashes={str(model):mh}
    for scene in ['normal','flood']:
        datasets[scene]={}
        for role in ['train_source','test','unused']:
            item=ref['subsets'][scene+'_'+role];p=Path(item['path']);assert file_sha256(p)==item['sha256']
            ds,dm=pcap_runs(p,scene+'-'+role,flood=scene=='flood');datasets[scene][role]=ds;meta[scene+'_'+role]=dm;source_hashes[str(p)]=item['sha256']
        gen=[];gm=[]
        for seed in [927,928,929]:
            p=a.captures/f'{scene}-{seed}.pcap';ds,dm=pcap_runs(p,f'generated-{scene}-{seed}',flood=scene=='flood');gen+=ds;gm.append(dm);source_hashes[str(p)]=file_sha256(p)
        synthetics[scene]=gen;meta[scene+'_generated']=gm
    manifest=dict(generator_sha256=mh,input_sha256=source_hashes,reference_manifest=ref,adapter_metadata=meta,
        source_sha256={str(p):file_sha256(p) for p in Path('iec104_native/evaluation').glob('*.py')},
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,scapy=scapy.__version__),
        primary_unit='APDU, not TCP payload record',primary_width=32,sensitivity_widths=[16,64],permutations=a.permutations,bootstrap=a.bootstrap,
        limitations=['one original capture per scene; flows are not independent sites','retrospective test reused during development','generic semantic rules cover 12 types, unknown bodies retained as unknown-header features','train-source copy references include internal validation tails, not exact optimizer-token provenance'])
    (a.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    result={'scenes':{}}
    for scene in ['normal','flood']:
        train=datasets[scene]['train_source'];real=datasets[scene]['test'];syn=synthetics[scene]
        print('BEGIN',scene,flush=True)
        r=dict(distributions=distribution_report(real,syn,a.bootstrap),points=point_report(train,real,syn),matched_point_budget=matched_point_coverage(real,syn,a.bootstrap),copying=copying_report(train,real,syn),discriminators={})
        for width in [32,16,64]:
            rw,sw=window_rows(real,width),window_rows(syn,width)
            (a.out/f'{scene}_windows_{width}.json').write_text(json.dumps(dict(real=rw,synthetic=sw),ensure_ascii=False,allow_nan=False))
            d=discriminator(rw,sw,a.permutations if width==32 else 0,controls=width==32);r['discriminators'][str(width)]=d
            print('DISCRIMINATOR',scene,width,d.get('models',{}).get('rf',{}).get('score'),flush=True)
        r['dcr']=distance_to_training(window_rows(train),window_rows(real),window_rows(syn))
        shadow=datasets[scene]['unused']
        if shadow:
            r['unused_split_audit']=dict(distributions=distribution_report(shadow,syn,min(100,a.bootstrap)),
                discriminator=discriminator(window_rows(shadow),window_rows(syn),permutations=0,controls=False),
                note='all streams absent from recorded train/validation/test split; same original capture, not independent site proof')
        result['scenes'][scene]=r
        (a.out/'fidelity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    result['utility']=utility_report(datasets['normal']['train_source'],datasets['flood']['train_source'],datasets['normal']['test'],datasets['flood']['test'],synthetics['normal'],synthetics['flood'])
    result['elapsed_s']=time.monotonic()-started
    (a.out/'fidelity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    assert all(file_sha256(p)==sha for p,sha in source_hashes.items())
    print('DONE',round(result['elapsed_s'],1),'seconds; inputs unchanged',flush=True)

if __name__=='__main__':main()
