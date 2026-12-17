"""Train-only quantile coding of gaps; preserve the three-token field position."""
from bisect import bisect_right

BINS=128
MAX_GAP=(1<<24)-1


def gap_bin(gap, boundaries):
    return max(0,min(BINS-1,bisect_right(boundaries,max(0,gap))-1))


def gap_value(index,boundaries,jitter=.5,maximum=MAX_GAP):
    lo=min(boundaries[index],maximum);hi=min(boundaries[index+1],maximum)
    return max(0,min(maximum,round(lo+(hi-lo)*jitter)))


def build_profiles(layouts,group,scene,max_records=8,holdout_tail=False):
    """Use exactly the optimization-side blocks, never the validation suffix."""
    import numpy as np
    from collections import defaultdict
    values=defaultdict(list)
    for _,endpoint,rows in group:
        if not any(r is not None and any(f[0]=='I' for f in layouts[r[0]][1]) for r in rows):continue
        blocks=[];block=[]
        for row in rows:
            if row is None or not layouts[row[0]][1] or any(f[0]=='U' for f in layouts[row[0]][1]):
                if block:blocks.append(block);block=[]
                continue
            block.append(row)
            if len(block)==max_records:blocks.append(block);block=[]
        if block:blocks.append(block)
        if holdout_tail and len(blocks)>1:blocks=blocks[:max(1,int(len(blocks)*.8))]
        key=f'{scene}:{endpoint[-1]}'
        values[key].extend(min(MAX_GAP,max(0,r[1])) for b in blocks for r in b)
    return {key:np.quantile(v,np.linspace(0,1,BINS+1)).tolist() for key,v in values.items() if v}
