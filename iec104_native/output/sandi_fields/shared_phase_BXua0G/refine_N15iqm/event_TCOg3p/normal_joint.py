"""Normal-only, anonymized ASDU-header diagnostic model. Input is an event count."""
import bisect,csv,itertools,json,os,pickle,random,subprocess,sys,tempfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from reference import NAMES,value,digest

def state_rows(counts):
    rows={}
    for pair,obs in counts.items():
        events=list(obs);p=np.array([obs[e] for e in events]);p/=p.sum()
        rows[pair]=dict(zip(events,p))
    return rows

class NormalJoint:
    def __init__(self,spec,base,mode):
        self.spec=spec;self.mode=mode
        with np.load(base,allow_pickle=False) as bank:
            name='site_normal_numix'
            self.base=bank[name+'_base'];self.special=dict(zip(map(tuple,bank[name+'_contexts']),bank[name+'_rows']))
        self.width=self.base.shape[1];self.cache={}
    def table(self,g,u,x,age):
        key=(g,u,x,age)
        if key in self.cache:return self.cache[key]
        pooled=self.spec['pooled']; strata=self.spec['groups'][g]; weights=self.spec['reliability'][g]
        ctx=(u,x)
        # Back off from two-event to one-event to unconditional when necessary.
        choices=(ctx,(-2,x),(-2,-2)) if x>=0 else ((-1,-1),(-2,-2))
        c=next(c for c in choices if c in pooled)
        row=pooled[c];local=strata.get(c,{})
        lam=weights.get(c,0) if self.mode=='strata' else 0.
        ids=list(row);p=np.array([(1-lam)*row[i]+lam*local.get(i,0.) for i in ids])
        # Weak PEFT preference over the candidate number-of-object values.
        tu=self.spec['tuples']
        a=256 if u<0 else tu[u][1];b=256 if x<0 else tu[x][1]
        pnum=self.special.get((a,b,age),self.base[-1 if b==256 else age*self.width+b])
        p*=np.array([pnum[tu[i][1]]**0.1 for i in ids]);p/=p.sum()
        cdf=p.cumsum();cdf[-1]=1
        self.cache[key]=(ids,cdf.tolist())
        return self.cache[key]
    def draw(self,n,seed):
        g=random.Random(seed+'/normal-regime').randrange(3) if self.mode=='strata' else 0
        r=random.Random(seed).random;tu=self.spec['tuples'];u=x=-1;age=0;result=[]
        for _ in range(n):
            ids,cdf=self.table(g,u,x,min(5,age.bit_length()-1) if age else 6)
            y=ids[bisect.bisect_right(cdf,r())];result.append(tu[y])
            age=age+1 if x>=0 and tu[x][1]==tu[y][1] else 1
            u,x=x,y
        return result

def build(old,dest):
    sys.path.insert(0,str(old))
    from prepare_fields import WIRESHARK,sources
    ref=pickle.loads((dest/'reference.pkl').read_bytes())['site_normal']['train']
    flowids=set(ref); seqs=defaultdict(list);indices={}; tuples=[]
    env=dict(os.environ);env['LD_LIBRARY_PATH']=str(WIRESHARK/'lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
    with tempfile.TemporaryDirectory() as tmp:
        src=sources(Path(tmp));s,p,_=next(src)
        cmd=[str(WIRESHARK/'bin/tshark'),'-nr',str(p),'-T','fields','-E','occurrence=a']
        for k in ['tcp.stream',*NAMES]:cmd+=['-e',k]
        with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,text=True) as proc:
            for i,*cols in csv.reader(proc.stdout,delimiter='\t'):
                if i not in flowids or not cols[0]:continue
                values=[list(map(value,v.split(','))) for v in cols]
                assert len({len(v) for v in values})==1
                for tpl in zip(*values):
                    if tpl not in indices:indices[tpl]=len(tuples);tuples.append(tpl)
                    seqs[i].append(indices[tpl])
            if proc.wait():raise RuntimeError('normal decode failed')
        src.close()
    cuts=json.loads((dest/'flow_protocol.json').read_text())['cuts']
    pooled=defaultdict(Counter);group=[defaultdict(Counter) for _ in range(3)];raw=[Counter() for _ in range(3)]
    for i,seq in seqs.items():
        assert Counter(tuples[v] for v in seq)==ref[i]['header']
        nums=[tuples[v][1] for v in seq];r=sum(a!=b for a,b in zip(nums,nums[1:]))/(len(nums)-1)
        g=sum(r>v for v in cuts);u=x=-1
        freq=defaultdict(Counter)
        for y in seq:
            for c in [(u,x),(-2,x),(-2,-2)]:freq[c][y]+=1
            u,x=x,y
        for c,obs in freq.items():
            den=len(seq) if c!=(-1,-1) else 1
            for y,n in obs.items():
                pooled[c][y]+=n/den;group[g][c][y]+=n/den;raw[g][c]+=n
    spec=dict(tuples=tuples,pooled=state_rows(pooled),groups=[state_rows(x) for x in group],
              reliability=[{c:n/(n+32) for c,n in h.items()} for h in raw],cuts=cuts)
    (dest/'normal_header.pkl').write_bytes(pickle.dumps(spec))
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
