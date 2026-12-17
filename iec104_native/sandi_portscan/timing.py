"""Microsecond scan timing fitted only from the declared training split.

The neural port sampler remains in use. Renewal scheduling supplies round boundaries; the current model keeps
its learned within-round microsecond gap distribution.
"""
import hashlib,json,random
from pathlib import Path


class ScanTiming:
    def __init__(self,path):
        self.path=Path(path);payload=self.path.read_bytes();self.sha256=hashlib.sha256(payload).hexdigest()
        self.burst=[];self.idle=[];self.sizes=[]
        for line in payload.decode().splitlines():
            item=json.loads(line);tokens=item['tokens'];boundaries=item['boundaries'];size=0
            for j,pos in enumerate(boundaries):
                end=boundaries[j+1] if j+1<len(boundaries) else len(tokens)
                if end-pos!=7 or tokens[pos]!=256:raise ValueError('Scan timing requires four-byte microsecond training schema')
                gap=int.from_bytes(bytes(tokens[pos+1:pos+5]),'big')
                if gap>=1_000_000:
                    self.idle.append(gap)
                    if size:self.sizes.append(size)
                    size=0
                elif j:self.burst.append(gap)
                size+=1
            if size:self.sizes.append(size)
        if not self.burst or not self.sizes:raise ValueError('Empty scan timing training data')

    def sample(self,count,seed,cap=(1<<32)-1):
        rng=random.Random(seed);result=[]
        while len(result)<count:
            size=min(count-len(result),rng.choice(self.sizes))
            for j in range(size):
                gap=0 if not result else rng.choice(self.idle) if j==0 and self.idle else rng.choice(self.burst)
                result.append(min(cap,gap))
        return result

    def metadata(self):
        return dict(source=str(self.path),sha256=self.sha256,burst_observations=len(self.burst),idle_observations=len(self.idle),training_segment_sizes=len(self.sizes),
                    method='training_renewal_boundaries_neural_burst_gaps',scope='training row boundaries may censor scan rounds; no test data used')
