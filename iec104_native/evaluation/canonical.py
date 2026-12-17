"""Independent APDU feature adapter. Does not import generator codecs."""
from pathlib import Path
import hashlib
from collections import Counter
from .semantic import read_flows,reassemble,asdu_check,SPECS


def pcap_runs(path,namespace,flood=False):
    flows,packets,total_flows=read_flows(path,{2404})
    runs=[];counts=Counter();flow_meta=[]
    for f in flows:
        messages=[];diags=[]
        for d in (0,1):
            ms,ds,cs=reassemble(f,d);messages+=ms;diags+=ds
        messages.sort(key=lambda m:(m['ready'],m['direction'],m['offset']))
        gap_events=sorted(e for es in f.get('gap_events_by_direction',{}).values() for e in es)
        cursor=0;seq=[];last_time=None
        group=f'{namespace}:{f["id"]}'
        def finish():
            if seq:runs.append((group,list(seq)))
        for m in messages:
            while cursor<len(gap_events) and gap_events[cursor][0]<m['ready']:
                finish();seq=[];last_time=None;cursor+=1;counts['gap_boundaries']+=1
            raw=m['raw'];kind='I' if not raw[2]&1 else 'S' if raw[2]&3==1 else 'U'
            counts['all_decoded_apdus']+=1
            server=f['endpoints'][m['direction']][1]==2404
            if kind=='U':
                counts['U_'+str(raw[2])]+=1;continue
            if flood and (not server or kind!='I'):continue
            if m['transport_unknown']:
                counts['untrusted_apdus']+=1;finish();seq=[];last_time=None;continue
            event=dict(kind=kind,server=server,bytes=len(raw),time=m['time'],gap_us=0 if last_time is None else round((m['time']-last_time)*1e6),
                       asdu_sha256=hashlib.sha256(raw[6:]).hexdigest() if kind=='I' else None,
                       type_id=None,cot=None,ca=None,oa=None,sq=0,object_count=0,objects=[],supported=True)
            last_time=m['time']
            if kind=='I':
                errors,unknown,a=asdu_check(raw[6:])
                if a is None:
                    counts['unparsed_asdu_headers']+=1;finish();seq=[];last_time=None;continue
                event.update(type_id=a['type_id'],cot=a['cot'],ca=a['ca'],oa=a['oa'],sq=raw[7]>>7,
                             object_count=raw[7]&127,objects=a['objects'],supported=a['type_id'] in SPECS)
                counts['unsupported_body_apdus']+=not event['supported'];counts['intrinsic_invalid_apdus']+=bool(errors)
                counts[f'type_{a["type_id"]}']+=1
            seq.append(event);counts['selected_apdus']+=1
        finish()
        flow_meta.append(dict(group=group,endpoints=f['endpoints'],tcp_start=f['syn'] is not None,tcp_close=f['closed'],gap_diagnostics=len(diags)))
    return runs,dict(path=str(Path(path).resolve()),packets=packets,tcp_flows=total_flows,candidate_flows=len(flows),counts=dict(counts),flows=flow_meta,
                     view='normal: I/S APDUs; flood: server I APDUs; U/control observations separately counted; windows never cross known capture gaps')


def normalize_legacy(runs):
    """Only for unit tests and historic-cache comparisons, not primary v2 input."""
    out=[]
    for group,seq in runs:
        events=[];time=0
        for layout,gap,values in seq:
            time+=gap/1e6;it=iter(values)
            for j,f in enumerate(layout[1]):
                if f[0]=='S':events.append(dict(kind='S',server=layout[0],bytes=6,time=time,gap_us=gap if j==0 else 0,type_id=None,cot=None,ca=None,oa=None,sq=0,object_count=0,objects=[],supported=True));continue
                tid=f[1];objects=[]
                for addr,q,flags in f[-1]:
                    value=next(it) if tid!=103 else None
                    if tid==100:value=None
                    elif tid in (9,34):value/=32768
                    elif tid in (1,30):q=int(value)&0xf0;value=int(value)&1
                    objects.append(dict(ioa=addr,value=value,quality=q,nonfinite=False))
                width=SPECS[tid][0]
                events.append(dict(kind='I',server=layout[0],bytes=12+(3 if f[2] else 3*len(objects))+width*len(objects),time=time,gap_us=gap if j==0 else 0,
                                   type_id=tid,cot=f[3]&63,ca=f[5],oa=f[4],sq=f[2],object_count=len(objects),objects=objects,supported=True))
        out.append((group,events))
    return out
