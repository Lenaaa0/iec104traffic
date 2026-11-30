"""Decode passive IEC-104 event observables; retain anonymous per-flow histograms only."""
import csv,hashlib,itertools,json,os,pickle,random,subprocess,sys,tempfile
import xml.etree.ElementTree as ET
from collections import Counter,defaultdict
from pathlib import Path

FIELDS=('causetx','numix','sq','nega','test')
NAMES=['iec60870_asdu.'+f for f in FIELDS]
def value(v):return int(v,0)
def digest(p):
    m=hashlib.sha256()
    with Path(p).open('rb') as fp:
        for block in iter(lambda:fp.read(1<<20),b''):m.update(block)
    return m.hexdigest()
def clock_ns(v):
    sec,_,frac=v.partition('.')
    return int(sec)*10**9+int((frac+'000000000')[:9])
def decode(path,wi,check=True):
    env=dict(os.environ);env['LD_LIBRARY_PATH']=str(wi/'lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    base=[str(wi/'bin/tshark'),'-nr',str(path)]
    cmd=base+['-T','fields','-E','occurrence=a']
    for f in ['frame.number','frame.time_relative','tcp.stream',*NAMES]:cmd+=['-e',f]
    start={};last={};headers=defaultdict(Counter);bins=defaultdict(Counter)
    examples={'multi':[],'single':[]};examined=Counter();rng=random.Random(938)
    with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,text=True) as proc:
        for frame,t,stream,*cols in csv.reader(proc.stdout,delimiter='\t'):
            if not stream:continue
            ns=clock_ns(t); start.setdefault(stream,ns)
            if ns<last.get(stream,ns):raise ValueError("Non-monotone capture")
            last[stream]=ns
            if not any(cols):continue
            values=[list(map(value,x.split(','))) if x else [] for x in cols]
            if len({len(x) for x in values})!=1:raise ValueError(f"Incomplete mandatory ASDU fields at frame {frame}")
            tuples=list(zip(*values));headers[stream].update(tuples);bins[stream][(ns-start[stream])//10**9]+=len(tuples)
            group='multi' if len(tuples)>1 else 'single'
            examined[group]+=1; pool=examples[group]
            if len(pool)<12:pool.append((frame,tuples))
            else:
                k=rng.randrange(examined[group])
                if k<len(pool):pool[k]=(frame,tuples)
        if proc.wait():raise RuntimeError("TShark decode failed")
    samples=dict(examples['single']+examples['multi'])
    if check and samples:
        display='frame.number in {'+' '.join(samples)+'}'
        root=ET.fromstring(subprocess.check_output(base+['-Y',display,'-T','pdml'],env=env))
        checked=set()
        for packet in root.findall('packet'):
            frame=packet.find(".//field[@name='frame.number']").get('show')
            rows=[]
            for proto in packet.findall(".//proto[@name='iec60870_asdu']"):
                cols=[proto.find(".//field[@name='%s']"%name) for name in NAMES]
                if any(x is None for x in cols):raise ValueError('Missing nested header')
                rows.append(tuple(value(x.get('show')) for x in cols))
            assert rows==samples[frame],(frame,rows,samples[frame]);checked.add(frame)
        assert checked==set(samples)
    result={}
    for s in start:
        complete=(last[s]-start[s])//10**9
        wh=Counter(bins[s][i] for i in range(complete))
        n=sum(headers[s].values())
        assert n==sum(bins[s].values())
        assert sum(wh.values())==complete
        result[s]=dict(header=headers[s],n=n,windows=wh,partial=bins[s][complete])
        assert sum(k*v for k,v in wh.items())+result[s]['partial']==n
    return result,dict(tcp_flows=len(result),asdus=sum(x['n'] for x in result.values()),frames=dict(examined),
                       nested_pdml_frames=len(samples) if check else 0)
def main():
    old,dest=map(Path,sys.argv[1:])
    sys.path.insert(0,str(old))
    from prepare_fields import WIRESHARK,sources
    manifest=json.loads((old/'manifest.json').read_text())
    archived=pickle.loads((old/'counts.pkl').read_bytes())
    ref={}; audit={}
    with tempfile.TemporaryDirectory() as tmp:
        for s,path,origin in itertools.islice(sources(Path(tmp)),2):
            assert digest(path)==manifest[s]['sha256']
            data,a=decode(path,WIRESHARK)
            ref[s]={p:{} for p in ('train','validation','test','excluded')}
            for i,r in data.items():
                part=manifest[s]['stream_split'].get(i) or 'excluded'
                ref[s][part][i]=r
                if part!='excluded':
                    for j,f in enumerate(FIELDS):
                        actual=Counter()
                        for tpl,n in r['header'].items():actual[tpl[j]]+=n
                        old_marg=Counter()
                        for (x,y),n in archived[s].get((i,f),{}).items():old_marg[y]+=n
                        assert actual==old_marg,(s,i,f)
            audit[s]=dict(origin=origin,sha256=digest(path),**a)
    with (dest/'reference.pkl').open('wb') as fp:pickle.dump(ref,fp)
    (dest/'decode_audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__': main()
