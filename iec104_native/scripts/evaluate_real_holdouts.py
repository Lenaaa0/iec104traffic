"""Evaluate original held-out capture bytes, not only the filtered feature cache."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import tarfile
import tempfile
from iec104_native.evaluation.quality import evaluate_quality
from iec104_native.evaluation.semantic import read_flows,file_sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    archive=Path('datasets/sandi-2024/raw-iec104.tgz')
    tshark=Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
    env=dict(os.environ);env['LD_LIBRARY_PATH']=str(tshark.parent.parent/'lib/x86_64-linux-gnu')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    result={}
    with tempfile.TemporaryDirectory(prefix='iec104-reference-') as directory,tarfile.open(archive) as tar:
        for scene,member,cache in [('normal','raw/iec104/attack-free-data/capture104-attackfree.pcap','iec104_native/output/sandi2/sandi2.data.gz'),
                                   ('flood','raw/iec104/attack-data/capture104-floodattack.pcap','iec104_native/output/sandi_flood/flood.data.gz')]:
            layouts,groups,_=pickle.load(gzip.open(cache,'rb'));test=groups[2];ids=[sid for sid,_,_ in test]
            original=Path(directory)/(scene+'.pcap')
            with tar.extractfile(member) as src,original.open('wb') as dst:shutil.copyfileobj(src,dst)
            selected=args.out/(scene+'-real-test.pcap');filt=' || '.join(f'tcp.stream == {int(s)}' for s in ids)
            subprocess.run([str(tshark),'-n','-r',str(original),'-Y',filt,'-w',str(selected)],env=env,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            flows,_,_=read_flows(selected,{2404})
            observed=set()
            for flow in flows:
                ends=flow['endpoints'];server=next(e for e in ends if e[1]==2404);client=next(e for e in ends if e[1]!=2404)
                observed.add((int(client[0].split('.')[-1]),client[1],int(server[0].split('.')[-1])))
            expected={tuple(ep) for _,ep,_ in test}
            if observed!=expected:raise RuntimeError(f'{scene}: original stream IDs/endpoints do not match cached split')
            quality=evaluate_quality(selected,capture_mode='unknown',tshark=str(tshark))
            result[scene]=dict(source_archive=str(archive),member=member,full_source_sha256=file_sha256(original),cache_sha256=file_sha256(cache),
                               selected_stream_ids=ids,endpoint_mapping_verified=True,report=quality)
            (args.out/(scene+'.quality.json')).write_text(json.dumps(result[scene],ensure_ascii=False,indent=2,allow_nan=False))
            print(scene,quality['protocol']['semantic'],quality['protocol']['interaction']['rate_percent'],flush=True)
    (args.out/'summary.json').write_text(json.dumps({k:{'semantic':v['report']['protocol']['semantic'],'interaction':v['report']['protocol']['interaction'],
                                                       'coverage':v['report']['protocol']['coverage'],'wire':v['report']['protocol']['transport_integrity']['summary']} for k,v in result.items()},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
