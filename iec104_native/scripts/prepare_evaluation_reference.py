"""Freeze raw-PCAP reference subsets using recorded stream split IDs."""
import argparse,gzip,json,os,pickle,shutil,subprocess,tarfile,tempfile
from pathlib import Path
from iec104_native.evaluation.semantic import file_sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    archive=Path('datasets/sandi-2024/raw-iec104.tgz');exe=Path(os.environ['PYTHONUSERBASE'])/'opt/tshark/usr/bin/tshark'
    env=dict(os.environ);env['LD_LIBRARY_PATH']=str(exe.parent.parent/'lib/x86_64-linux-gnu')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    manifest={'source_archive':str(archive),'subsets':{}}
    with tempfile.TemporaryDirectory(prefix='iec104-eval-reference-') as tmp,tarfile.open(archive) as tar:
        for scene,member,cache in [('normal','raw/iec104/attack-free-data/capture104-attackfree.pcap','iec104_native/output/sandi2/sandi2.data.gz'),('flood','raw/iec104/attack-data/capture104-floodattack.pcap','iec104_native/output/sandi_flood/flood.data.gz')]:
            layouts,groups,_=pickle.load(gzip.open(cache,'rb'));assigned={sid for g in groups for sid,_,_ in g}
            if scene=='flood':train_layouts,train_groups,_=pickle.load(gzip.open('iec104_native/output/sandi_flood/flood_shared_v2.data.gz','rb'))
            else:train_layouts,train_groups=layouts,groups
            train=[sid for sid,ep,rows in train_groups[0] if (scene!='normal' or ep[-1]==6) and any(r is not None and any(f[0]=='I' for f in train_layouts[r[0]][1]) for r in rows)]
            test=[sid for sid,_,_ in groups[2]];assert not set(train)&set(test)
            source=Path(tmp)/(scene+'.pcap')
            with tar.extractfile(member) as src,source.open('wb') as dst:shutil.copyfileobj(src,dst)
            src_hash=file_sha256(source)
            for label,ids in [('train_source',train),('test',test),('unused',None)]:
                if ids is None:
                    filt='tcp.port == 2404 && !('+ ' || '.join(f'tcp.stream == {int(s)}' for s in sorted(assigned,key=int))+')'
                else:filt=' || '.join(f'tcp.stream == {int(s)}' for s in ids)
                dest=a.out/f'{scene}-{label}.pcap'
                subprocess.run([str(exe),'-n','-r',str(source),'-Y',filt,'-F','pcap','-w',str(dest)],env=env,check=True,capture_output=True)
                manifest['subsets'][f'{scene}_{label}']=dict(path=str(dest),sha256=file_sha256(dest),source_member=member,source_sha256=src_hash,
                    original_stream_ids=ids,excluded_assigned_ids=sorted(assigned,key=int) if ids is None else None,
                    role='unused split-crossing audit; not an independent site/capture' if ids is None else 'training-source flows include internal validation tails; copy/utility diagnostic only' if label=='train_source' else 'original temporal test; already used in engineering, not blind')
                print(scene,label,dest.stat().st_size,flush=True)
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
