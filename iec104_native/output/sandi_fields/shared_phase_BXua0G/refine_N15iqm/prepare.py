"""Count only independent within-field transitions. Previous2 is the penultimate observation."""
import csv, hashlib, itertools, json, os, pickle, subprocess, sys, tempfile
from pathlib import Path
from collections import Counter, defaultdict

old,phase,dest=map(Path,sys.argv[1:])
sys.path.insert(0,str(old))
from prepare_fields import WIRESHARK,sources,code
manifest=json.loads((old/'manifest.json').read_text())
truth=pickle.loads((phase/'history.pkl').read_bytes())
dataset={}
for_scene=('numix','siq')
env=dict(os.environ)
env['LD_LIBRARY_PATH']=str(WIRESHARK/'lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
with tempfile.TemporaryDirectory() as tmp:
    for scene,path,_ in itertools.islice(sources(Path(tmp)),2):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[scene]['sha256']
        state={}; cells=defaultdict(Counter)
        cmd=[str(WIRESHARK/'bin/tshark'),'-nr',str(path),'-T','fields','-E','occurrence=a','-e','tcp.stream']
        for field in for_scene:cmd+=['-e','iec60870_asdu.'+field]
        with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,text=True) as proc:
            for stream,*columns in csv.reader(proc.stdout,delimiter='\t'):
                if not manifest[scene]['stream_split'].get(stream):continue
                for f,col in zip(for_scene,columns):
                    if not col:continue
                    key=stream,f
                    u,x,age=state.get(key,(256,256,0))
                    for token in col.split(','):
                        y=code(f,token)
                        cells[key][u,x,min(5,age.bit_length()-1) if age else 6,y]+=1
                        u,x,age=x,y,age+1 if x==y else 1
                    state[key]=u,x,age
            if proc.wait():raise RuntimeError('tshark failed')
        assert set(cells)=={k for k in truth[scene] if k[1] in for_scene}
        for key,ctr in cells.items():
            proj=Counter()
            for (u,x,b,y),n in ctr.items():proj[x,b,y]+=n
            assert proj==truth[scene][key][0]
        dataset[scene]=dict(cells)
with (dest/'pairs.pkl').open('wb') as fp:pickle.dump(dataset,fp)
