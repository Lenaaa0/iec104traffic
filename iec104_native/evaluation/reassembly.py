"""Interval-based TCP reassembly with first-arrival provenance; no per-byte dict."""
from bisect import bisect_right


def assemble(f,direction):
    from .semantic import issue
    segs=f['segments'][direction]
    events=[];f.setdefault('gap_events_by_direction',{})[direction]=events
    if not segs:
        gap=0
        if f['isn'][direction] is not None and f['fin_seq'][direction] is not None:gap=(f['fin_seq'][direction]-f['isn'][direction]-1)%2**32
        if gap:events.append((min(f['packet_numbers'])+.5,direction))
        ds=[issue('tcp_gap',f'整个方向缺失{gap}字节',f['packet_numbers'],f['id'],status='unknown')] if gap else []
        return [],ds,dict(unique_bytes=0,decoded_bytes=0,duplicate_bytes=0,gap_bytes=gap,conflict_bytes=0)
    anchor=segs[0][0];ordered=[]
    for seq,data,num,ts in segs:ordered.append((((seq-anchor+2**31)%2**32)-2**31,data,num,ts))
    ordered.sort(key=lambda x:(x[0],x[2]));runs=[];duplicates=0;conflicts=[];gaps=0
    for off,data,num,ts in ordered:
        end=off+len(data)
        if not runs or off>runs[-1]['start']+len(runs[-1]['data']):
            if runs:gaps+=off-runs[-1]['start']-len(runs[-1]['data'])
            runs.append(dict(start=off,data=bytearray(data),spans=[(off,end,num,ts)]));continue
        r=runs[-1];rend=r['start']+len(r['data']);overlap=max(0,min(end,rend)-off)
        if overlap:
            duplicates+=overlap
            if r['data'][off-r['start']:off-r['start']+overlap]!=data[:overlap]:
                # A conflict makes the overlapping fragment untrusted. Mark a range,
                # not millions of per-byte flags; count is conservative range bytes.
                conflicts.append((off,off+overlap))
            spans=[]
            for a,b,n,t in r['spans']:
                if b<=off or a>=off+overlap or n<=num:spans.append((a,b,n,t));continue
                if a<off:spans.append((a,off,n,t))
                spans.append((max(a,off),min(b,off+overlap),num,ts))
                if b>off+overlap:spans.append((off+overlap,b,n,t))
            r['spans']=spans
        if end>rend:
            r['data'].extend(data[overlap:]);r['spans'].append((rend,end,num,ts))
    merged=[]
    for a,b in sorted(conflicts):
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    conflict_ends=[b for a,b in merged]
    first=runs[0]['start'];last=runs[-1]['start']+len(runs[-1]['data']);head_gap=False
    if f['isn'][direction] is not None:
        begin=((f['isn'][direction]+1-anchor+2**31)%2**32)-2**31
        missing=max(0,first-begin);gaps+=missing;head_gap=bool(missing)
    if f['fin_seq'][direction] is not None:
        end=((f['fin_seq'][direction]-anchor+2**31)%2**32)-2**31;gaps+=max(0,end-last)
    if head_gap:events.append((min(f['packet_numbers'])+.5,direction))
    for r in runs[:-1]:events.append((max(n for a,b,n,t in r['spans'])+.5,direction))
    if f['fin_seq'][direction] is not None and end>last:events.append((max(n for a,b,n,t in runs[-1]['spans'])+.5,direction))
    if merged:
        for r in runs:
            for a,b,n,t in r['spans']:
                if any(a<y and b>x for x,y in merged):events.append((n-.5,direction))
    diagnostics=[];messages=[];decoded=0;ready=0
    if gaps:diagnostics.append(issue('tcp_gap',f'TCP序列空间缺失{gaps}字节',f['packet_numbers'],f['id'],status='unknown'))
    if merged:diagnostics.append(issue('tcp_overlap_conflict','重叠片段存在不同内容，相关范围保守标为未知',f['packet_numbers'],f['id'],status='unknown'))
    for run_index,r in enumerate(runs):
        data=r['data'];off=0;uncertain=bool(run_index or head_gap)
        ends=[s[1] for s in r['spans']]
        while off<len(data):
            if data[off]!=104 or off+2>len(data) or not 4<=data[off+1]<=253 or off+2+data[off+1]>len(data):
                frames=[n for a,b,n,t in r['spans'] if b>r['start']+off]
                diagnostics.append(issue('unframed_payload',f'{len(data)-off}字节无法完整划分APDU',frames,f['id'],status='unknown',byte_count=len(data)-off));break
            size=2+data[off+1];start=r['start']+off;end=start+size
            provenance=[];i=bisect_right(ends,start)
            while i<len(r['spans']) and r['spans'][i][0]<end:provenance.append(r['spans'][i]);i+=1
            frames=sorted({n for a,b,n,t in provenance});ready=max(ready,max(frames))
            j=bisect_right(conflict_ends,start);conflict=j<len(merged) and merged[j][0]<end
            messages.append(dict(flow=f['id'],direction=direction,packet_numbers=frames,ready=ready,offset=start,
                                 time=max(t for a,b,n,t in provenance),raw=bytes(data[off:off+size]),
                                 sequence_unknown=uncertain,transport_unknown=conflict))
            off+=size;decoded+=size;uncertain=False
    return messages,diagnostics,dict(unique_bytes=sum(len(r['data']) for r in runs),decoded_bytes=decoded,
        duplicate_bytes=duplicates,gap_bytes=gaps,conflict_bytes=sum(b-a for a,b in merged))
