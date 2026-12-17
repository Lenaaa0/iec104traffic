"""Split audits for existing offline datasets. Only reads counts and row boundaries."""
import json
from pathlib import Path

SPLITS = ('train', 'validation', 'test')


def grouped_ranges(lengths):
    """Half-open, source-local indices. Never split a group to pad a holdout."""
    ends = [0]
    for n in lengths:
        if type(n) is not int or n<=0:
            raise ValueError('Group lengths must be positive integers')
        ends.append(ends[-1]+n)
    n = len(lengths)
    if n < 3:
        return dict(status='insufficient_groups', groups=n, records=ends[-1], ranges=None)
    # Minimize total boundary error with at least one group per partition.
    first = best = None
    for j in range(2,n):
        i = j-1
        candidate = (abs(ends[i]-.7*ends[-1]),i)
        first = candidate if first is None else min(first,candidate)
        score = (first[0]+abs(ends[j]-.85*ends[-1]),first[1],j)
        best = score if best is None else min(best,score)
    _,i,j = best
    ranges = {s:dict(group_range=[a,b],record_range=[ends[a],ends[b]],records=ends[b]-ends[a])
              for s,a,b in zip(SPLITS,(0,i,j),(i,j,n))}
    return dict(status='grouped',groups=n,records=ends[-1],ranges=ranges)


def historical_splits(folder):
    """Recover cuts only when all or neither of the old cuts split a group."""
    folder=Path(folder)
    sources=json.loads((folder/'manifest.json').read_text())['sources']
    counts={name:[] for name in sources}
    for k,split in enumerate(SPLITS):
        with (folder/(split+'.jsonl')).open() as inp:
            for name,meta in sources.items():
                n=meta['probes']
                edges=[0,int(.7*n),int(.85*n),n]
                left=edges[k+1]-edges[k]
                lengths=[]
                while left>0:
                    row=json.loads(inp.readline())
                    size=len(row['boundaries'])
                    if not 0<size<=left:
                        raise ValueError('Historical row outside declared source')
                    lengths.append(size)
                    left-=size
                counts[name].append(lengths)
            if next(inp,None) is not None:
                raise ValueError('Unmapped records in historical corpus')
    audit={}
    for name,parts in counts.items():
        excess=sum(map(len,parts))-sources[name]['rounds']
        item=dict(crossing_cuts=excess,old_split_counts=[sum(v) for v in parts])
        if excess not in (0,2) or not all(parts):
            item['grouped']=dict(status='need_original_boundaries',ranges=None)
        else:
            sizes=[]
            for part in parts:
                if excess and sizes:
                    sizes[-1]+=part[0]
                    sizes.extend(part[1:])
                else:
                    sizes.extend(part)
            item['grouped']=grouped_ranges(sizes)
        audit[name]=item
    return dict(sources=audit, indices='zero-based half-open; per source, in temporal order',
                scope='Alternative split manifest only. Existing corpus and model unchanged. Same source is not an independent experiment.')
