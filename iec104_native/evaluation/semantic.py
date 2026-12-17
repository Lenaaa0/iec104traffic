"""PCAP semantic evaluator, bounded IEC104 profile v1. No generator imports.

Rates are percentages; unknown evidence is never a pass. See docs/PCAP_SEMANTIC.md.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct

VERSION = 'iec104-semantic-v3'
from .registry import RULES, INTERACTION_FAMILIES, inventory, SOURCES
# element width, quality offset, CP56 offset; None means not present.
SPECS = {1:(1,0,None),3:(1,0,None),9:(3,2,None),11:(3,2,None),
         13:(5,4,None),30:(8,0,1),31:(8,0,1),34:(10,2,3),
         35:(10,2,3),36:(12,4,5),100:(1,None,None),103:(7,None,0),
         5:(2,1,None),21:(2,None,None),32:(9,1,2)}
MONITOR_CAUSES = {1,2,3,5,11,12,*range(20,37)}
ERROR_CAUSES = {44,45,46,47}
U_PAIRS = {7:11,19:35,67:131}


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def percent(a, b):
    return round(100*a/b, 6) if b else None


def metric(statuses):
    c = Counter(statuses)
    known = c['pass'] + c['fail']
    return dict(passed=c['pass'], failed=c['fail'], unknown=c['unknown'], total=sum(c.values()),
                rate_percent=percent(c['pass'], known), coverage_percent=percent(known, sum(c.values())),
                confirmed_pass_percent=percent(c['pass'],sum(c.values())),
                possible_pass_upper_percent=percent(c['pass']+c['unknown'],sum(c.values())))


def issue(rule, detail, frames, flow, **extra):
    return dict(rule=rule, detail=detail, packet_numbers=sorted(set(frames)), flow=flow, **extra)


def asdu_check(raw):
    """Audit implemented intrinsic rules; never infer a site/device contract."""
    errors, unknown, checks = [], [], []
    def check(rule, ok, detail):
        checks.append(dict(rule=rule,status='pass' if ok else 'fail',detail=detail))
        if not ok:errors.append((rule,detail))
    check('asdu_header',len(raw)>=6,'ASDU公共头至少6字节')
    if len(raw)<6:return errors,unknown,None
    tid,vsq,cause,oa=raw[:4];cot=cause&63;pn=bool(cause&64);test=bool(cause&128)
    ca=int.from_bytes(raw[4:6],'little')
    meta=dict(type_id=tid,cot=cot,negative=pn,test=test,oa=oa,ca=ca,sq=bool(vsq&128),declared_objects=vsq&127,body=raw[6:],checks=checks,objects=[])
    if tid not in SPECS:
        unknown.append(('unsupported_type',f'未实现TypeID={tid}完整语义'))
        checks.append(dict(rule='type_support',status='unknown',detail=unknown[-1][1]))
        return errors,unknown,meta
    check('type_support',True,'TypeID有已实现元素规则')
    n,sq=vsq&127,bool(vsq&128);width,quality,time_at=SPECS[tid]
    check('object_count',n>0,'本支持类型要求至少一个信息对象')
    if tid in (100,103):check('system_command_vsq',n==1 and not sq,'系统命令单对象且SQ=0')
    expected=6+(3 if sq else 3*n)+n*width
    check('object_length',len(raw)==expected,f'预期ASDU长{expected}，实际{len(raw)}')
    allowed=({6,7,8,9,10} if tid==100 else {6,7} if tid==103 else MONITOR_CAUSES)|ERROR_CAUSES
    check('type_cot',cot in allowed,f'TypeID={tid}/COT={cot}原因族检查；并非完整设备兼容表')
    rejection = cot in ERROR_CAUSES or (pn and cot in (7,9))
    meta['rejection_echo']=rejection
    if cot not in ERROR_CAUSES:check('common_address',ca!=0,'公共地址0未使用')
    if tid in (100,103) and cot in (6,8):check('negative_request',not pn,'请求不能标成否定确认')
    if len(raw)!=expected:return errors,unknown,meta
    pos,base=6,None
    for i in range(n):
        if not sq or i==0:base=int.from_bytes(raw[pos:pos+3],'little');pos+=3
        addr=base+i if sq else base
        if sq:check('ioa_overflow',addr<=0xffffff,f'对象{i}连续IOA不能越过24位')
        body=raw[pos:pos+width];pos+=width
        if tid in (100,103) and not rejection:check('system_command_ioa',addr==0,'系统命令IOA=0')
        if tid==100 and not rejection:check('qoi',20<=body[0]<=36,'QOI应为20..36')
        if quality is not None:
            reserved=0x0c if tid in (3,31) else 0x0e
            check('quality_reserved',not body[quality]&reserved,f'对象{i}品质/状态保留位')
        value=None;nonfinite=False
        if tid in (1,30):value=body[0]&1
        elif tid in (3,31):value=body[0]&3
        elif tid in (9,21,34):value=struct.unpack('<h',body[:2])[0]/32768
        elif tid in (5,32):value=(body[0]&127)-(128 if body[0]&64 else 0)
        elif tid in (11,35):value=struct.unpack('<h',body[:2])[0]
        elif tid in (13,36):
            import math
            value=struct.unpack('<f',body[:4])[0];nonfinite=not math.isfinite(value)
            if nonfinite:value=None
        obj=dict(ioa=addr,value=value,nonfinite=nonfinite,quality=body[quality] if quality is not None else None)
        if tid in (5,32):obj['transient']=bool(body[0]&128)
        if time_at is not None and not (tid==103 and rejection):
            t=body[time_at:time_at+7];ms,minute,hour,day,month,year=struct.unpack('<H5B',t)
            check('time_reserved',not(minute&64 or hour&96 or month&240 or year&128),f'对象{i}CP56保留位')
            obj['timestamp_marked_invalid']=bool(minute&128)
            if not minute&128:
                valid=True
                try:
                    if ms>=60000 or year>99:raise ValueError()
                    datetime(2000+year,month&15,day&31,hour&31,minute&63,ms//1000)
                except ValueError:valid=False
                check('time_value',valid,f'对象{i}CP56日历/时分秒')
        meta['objects'].append(obj)
    return errors,unknown,meta


def tcp_payload(ip,tcp):
    """Exclude Ethernet padding and obey declared network-layer length."""
    from scapy.all import IP
    raw=bytes(ip)
    if isinstance(ip,IP):
        offset=int(ip.ihl if ip.ihl is not None else 5)*4
        end=int(ip.len if ip.len is not None else len(raw))
    else:
        offset=len(raw)-len(bytes(tcp))
        end=40+int(ip.plen or 0)
    start=offset+int(tcp.dataofs if tcp.dataofs is not None else 5)*4
    return raw[start:max(start,min(end,len(raw)))]


def read_flows(path, ports, max_flow_bytes=64*1024**2, max_capture_bytes=256*1024**2):
    from scapy.all import IP, IPv6, TCP, PcapReader
    flows, active = [], {}
    packets = 0;retained_bytes=0
    with PcapReader(str(path)) as capture:
        for number, p in enumerate(capture, 1):
            packets += 1
            if TCP not in p or (IP not in p and IPv6 not in p): continue
            ip = p[IP] if IP in p else p[IPv6]
            t = p[TCP]; a,b = (ip.src,int(t.sport)),(ip.dst,int(t.dport))
            key = tuple(sorted((a,b))); direction = int(a != key[0])
            syn = bool(int(t.flags) & 2 and not int(t.flags) & 16)
            f = active.get(key)
            if f is None or syn and (f['closed'] or (f['syn'] is None and f['packet_numbers']) or (f['syn'] is not None and f['syn'] != (direction,int(t.seq)))):
                f = dict(id=len(flows)+1,endpoints=key,segments=[[],[]],syn=None,syn_frames=[],
                         closed=False,fin=set(),time_breaks=[],last_time=None,isn=[None,None],fin_seq=[None,None],packet_numbers=[],retained_bytes=0,uninspected_bytes=0,selected=any(x[1] in ports for x in key))
                active[key]=f; flows.append(f)
            if syn:
                f['syn']=(direction,int(t.seq)); f['syn_frames'].append(number)
            if int(t.flags)&2: f['isn'][direction]=int(t.seq)
            if int(t.flags)&1:
                f['fin'].add(direction);f['fin_seq'][direction]=(int(t.seq)+len(tcp_payload(ip,t)))%2**32
            if int(t.flags)&4 or len(f['fin'])==2: f['closed']=True
            f['packet_numbers'].append(number)
            current_time=float(p.time)
            if f['last_time'] is not None and current_time<f['last_time']:f['time_breaks'].append(number)
            f['last_time']=current_time
            f['end_time']=max(f.get('end_time',current_time),current_time)
            if not f['selected']:continue
            data=tcp_payload(ip,t)
            if data:
                if f['retained_bytes']+len(data)>max_flow_bytes or retained_bytes+len(data)>max_capture_bytes:
                    f['uninspected_bytes']+=len(data);continue
                f['retained_bytes']+=len(data);retained_bytes+=len(data)
                f['segments'][direction].append((int(t.seq)+bool(int(t.flags)&2),data,number,float(p.time)))
    return [f for f in flows if f['selected']], packets, len(flows)


def reassemble(f,direction):
    from .reassembly import assemble
    return assemble(f,direction)


def unwrap_ack(last_absolute,sent_absolute,nr):
    """Smallest nondecreasing ACK consistent with the complete sent history."""
    candidate=last_absolute+(nr-last_absolute)%32768
    return candidate,candidate<=sent_absolute


def evaluate_messages(f, messages, transport_uncertain, profile=None):
    profile=profile or {}
    messages.sort(key=lambda m:(m['ready'],m['direction'],m['offset']))
    ns=[0,0] if f['syn'] is not None else [None,None]
    nr=[None,None];sequence_gap=[False,False];receive_gap=[False,False];issues=[]
    for index,m in enumerate(messages,1):
        m['message']=index; m['errors']=[];m['unknown']=[];m['checks']=[]
        raw=m['raw'];ctrl=raw[2:6];kind='I' if not ctrl[0]&1 else 'S' if ctrl[0]&3==1 else 'U'
        m.update(kind=kind,ns=None,nr=None,u=None,asdu=None)
        def bad(rule, detail):
            m['errors'].append((rule,detail))
        def checked(rule,ok,detail):
            m['checks'].append(dict(rule=rule,status='pass' if ok else 'fail',detail=detail))
            if not ok:bad(rule,detail)
        if m['sequence_unknown']:
            sequence_gap[m['direction']]=True;receive_gap[m['direction']]=True;ns[m['direction']]=None;nr[m['direction']]=None
        if m['transport_unknown']:m['unknown'].append(('tcp_overlap_conflict','消息包含冲突字节'))
        if kind=='I':
            m['ns']=int.from_bytes(ctrl[:2],'little')>>1;m['nr']=int.from_bytes(ctrl[2:],'little')>>1
            checked('apci_reserved',not ctrl[2]&1,'I帧接收序号保留位')
            errors,unknown,meta=asdu_check(raw[6:]);m['errors']+=errors;m['unknown']+=unknown;m['asdu']=meta
            m['checks'].extend(meta['checks'] if meta else [dict(rule=k,status='fail',detail=v) for k,v in errors])
            d=m['direction']
            if sequence_gap[d]:
                m['unknown'].append(('sequence_gap','前文缺字节，无法判定发送连续性'))
                m['checks'].append(dict(rule='send_sequence',status='unknown',detail='前文缺字节'))
            elif ns[d] is not None:checked('send_sequence',m['ns']==ns[d],f'期望N(S)={ns[d]}，实际{m["ns"]}')
            # Resynchronize after each observation: subsequent correct transitions can pass.
            ns[d]=(m['ns']+1)%32768;sequence_gap[d]=False
        elif kind=='S':
            m['nr']=int.from_bytes(ctrl[2:],'little')>>1
            checked('s_control',len(raw)==6 and ctrl[:2]==b'\x01\x00' and not ctrl[2]&1,'S帧长度/保留位')
        else:
            m['u']=ctrl[0]
            checked('u_control',len(raw)==6 and ctrl[0] in {*U_PAIRS,*U_PAIRS.values()} and ctrl[1:]==b'\0\0\0','U帧功能码/保留位/长度')
        d=m['direction']
        if m['nr'] is not None:
            if receive_gap[d]:
                m['unknown'].append(('receive_sequence_gap','缺口后无法判定前后确认关系'))
                m['checks'].append(dict(rule='receive_sequence_backward',status='unknown',detail='前文缺字节'))
                receive_gap[d]=False
            if nr[d] is not None:
                step=(m['nr']-nr[d])%32768
                if step>=16384:
                    m['unknown'].append(('receive_sequence_ambiguous','大幅模序变化需对端完整发送历史才能判定'))
                    m['checks'].append(dict(rule='receive_sequence_backward',status='unknown',detail='半序空间不能单向判前进/倒退'))
                else:checked('receive_sequence_backward',True,'同向N(R)局部序关系')
            nr[d]=m['nr']
        if m['transport_unknown']:
            for c in m['checks']:c['status']='unknown'
        m['status']='unknown' if m['transport_unknown'] else 'fail' if m['errors'] else 'unknown' if m['unknown'] else 'pass'
        for status,items in [('fail',m['errors']),('unknown',m['unknown'])]:
            for rule,detail in items:issues.append(issue(rule,detail,m['packet_numbers'],f['id'],message=index,status='unknown' if m['transport_unknown'] else status,part='semantic'))
    obligations=[];pending_u={};pending_app={};pending_cancel={};state=None;broadcast=False;ambiguous_app=set()
    # Complete capture supports absence claims; a closed capture with gaps does not.
    has_both=all(f['segments']); complete=f['syn'] is not None and len(f['fin'])==2 and not transport_uncertain
    started=f['syn'] is not None
    if started:state=False
    sent=[0 if started else None,0 if started else None]
    sent_absolute=[0,0] if started else [None,None]
    ack_absolute=[0,0]
    def obligation(family,m,status,rule,detail,related=()):
        variant=({7:'STARTDT',11:'STARTDT',19:'STOPDT',35:'STOPDT',67:'TESTFR',131:'TESTFR'}.get(m.get('u')) if family=='link_transaction' else family)
        o=dict(family=family,variant=variant,status=status,rule=rule,detail=detail,flow=f['id'],
               packet_numbers=sorted(set(m['packet_numbers']+list(related))),start_time=m['time'])
        obligations.append(o)
        if status!='pass':issues.append(dict(o,part='interaction'))
        return o
    def finish(o,status,rule,detail,m):
        o.update(status=status,rule=rule,detail=detail)
        o['packet_numbers']=sorted(set(o['packet_numbers']+m['packet_numbers']))
        elapsed=m['time']-o['start_time']
        crossed=any(min(o['packet_numbers'])<frame<=max(m['packet_numbers']) for frame in f.get('time_breaks',[]))
        o['response_observed']=True
        o['duration_s']=elapsed if elapsed>=0 and not crossed else None
        o['duration_status']='observed' if o['duration_s'] is not None else 'unknown_capture_clock_order'
    gap_events=sorted(e for events in f.get('gap_events_by_direction',{}).values() for e in events)
    gap_cursor=0
    for m in messages:
        d=m['direction'];p=1-d
        while gap_cursor<len(gap_events) and gap_events[gap_cursor][0]<m['ready']:
            _,gap_direction=gap_events[gap_cursor];gap_cursor+=1;state=None;sent[gap_direction]=None;sent_absolute[gap_direction]=None
            for o in list(pending_u.values())+[e['o'] for e in pending_app.values()]+[e['o'] for e in pending_cancel.values()]:
                o.update(status='unknown',rule='transaction_crosses_capture_gap',detail='事务跨过捕获缺口，不能确认完整性')
            pending_u.clear();pending_app.clear();pending_cancel.clear()
        if m['transport_unknown']:
            obligation('transfer_state',m,'unknown','untrusted_message','冲突字节不能建立交互状态')
            continue
        if m['kind']=='U' and m['errors']:
            obligation('link_transaction',m,'fail','malformed_u_message','非法U控制消息不能算交互通过')
        if m['nr'] is not None:
            if not has_both or sent[p] is None:
                status='unknown'
            elif sent_absolute[p] is not None:
                candidate,valid=unwrap_ack(ack_absolute[d],sent_absolute[p],m['nr'])
                status='pass' if valid else 'fail'
                if valid:ack_absolute[d]=candidate
                if any(k=='receive_sequence_ambiguous' for k,v in m['unknown']):
                    m['unknown']=[(k,v) for k,v in m['unknown'] if k!='receive_sequence_ambiguous']
                    for c in m['checks']:
                        if c['rule']=='receive_sequence_backward' and c['status']=='unknown':c.update(status=status,detail='由完整对端发送计数判定ACK展开')
                    if not valid:m['errors'].append(('receive_sequence_backward','不存在不倒退且不超过已发数据的ACK展开'))
                    m['status']='fail' if m['errors'] else 'unknown' if m['unknown'] else 'pass'
            else:
                status='pass' if (sent[p]-m['nr'])%32768<16384 else 'unknown'
            obligation('acknowledgement',m,status,'ack_bounds','确认序号与已观察对端发送范围核对')
        if m['kind']=='U' and not m['errors']:
            u=m['u']
            if u in U_PAIRS:
                key=(d,u)
                if key in pending_u:
                    finish(pending_u.pop(key),'fail','overlapping_u_request','前一请求未完成时重复发起',m)
                o=obligation('link_transaction',m,'unknown','pending_u','尚未观察到匹配确认')
                pending_u[key]=o
            else:
                request=next((a for a,b in U_PAIRS.items() if b==u),None)
                o=pending_u.pop((p,request),None)
                if o:
                    finish(o,'pass','u_matched','请求与确认匹配',m)
                    if u==11:state=True
                    if u==35:state=False
                else:
                    obligation('link_transaction',m,'fail' if started and not transport_uncertain and has_both else 'unknown','orphan_u_confirmation','确认未找到前置请求')
        if m['kind']!='I':continue
        if not has_both or state is None:s='unknown'
        else:s='pass' if state else 'fail'
        obligation('transfer_state',m,s,'transfer_state','I帧发送时数据传输是否已启用')
        if sent_absolute[d] is not None:
            sent_absolute[d]=sent_absolute[d]+1 if m['ns']==sent_absolute[d]%32768 else None
        sent[d]=(m['ns']+1)%32768
        a=m['asdu']
        if not a:continue
        tid,cot=a['type_id'],a['cot']
        if any(c['status']!='pass' for c in a.get('checks',[])):
            obligation('application_message',m,'unknown','untrusted_asdu','非法或不支持的ASDU不能建立应用事务')
            continue
        if a['ca']==65535 and tid in (100,103):
            broadcast=True
            obligation('application_message',m,'unknown','broadcast_mapping','广播请求的设备响应映射需要现场配置')
            continue
        if tid not in (100,103):
            if 20<=cot<=36:
                key=(p,100,a['ca'],a['oa'],a['test'],cot)
                entry=pending_app.get(key)
                s='pass' if entry and entry['confirmed'] and entry['qoi']==cot else 'fail' if started and has_both and not transport_uncertain and key not in ambiguous_app else 'unknown'
                obligation('interrogation_data',m,s,'gi_data_context','召唤数据需要对应已确认的召唤事务/QOI')
            continue
        family='interrogation' if tid==100 else 'clock_sync'
        key=(d if cot in (6,8) else p,tid,a['ca'],a['oa'],a['test'])+((a['body'][-1],) if tid==100 else ())
        if cot==8 and tid==100:
            if key in pending_cancel:finish(pending_cancel.pop(key)['o'],'fail','overlapping_deactivation','重复去激活请求',m)
            pending_cancel[key]=dict(o=obligation('deactivation',m,'unknown','pending_deactivation','等待去激活确认'),body=a['body'])
            continue
        if cot==9 and tid==100:
            cancel=pending_cancel.pop(key,None)
            if cancel is None:
                obligation('deactivation',m,'fail' if started and has_both and not transport_uncertain else 'unknown','orphan_deactivation','去激活确认没有请求')
            else:
                match=cancel['body']==a['body']
                finish(cancel['o'],'pass' if match else 'fail','deactivation_match','去激活请求/确认内容匹配',m)
                if match and not a['negative'] and key in pending_app:
                    finish(pending_app.pop(key)['o'],'pass','transaction_cancelled','事务由合法去激活完成',m)
            continue
        if cot==6:
            if key in pending_app:
                ambiguous_app.add(key)
                finish(pending_app.pop(key)['o'],'fail' if profile.get('strict_same_key_outstanding',False) else 'unknown','overlapping_transaction','同键请求重叠；无唯一事务标识，按配置判定',m)
            o=obligation(family,m,'unknown','pending_transaction','请求尚未完成')
            pending_app[key]=dict(o=o,body=a['body'],confirmed=False,qoi=a['body'][-1] if a['body'] else None)
        elif cot in (7,10) or cot in ERROR_CAUSES:
            entry=pending_app.get(key)
            if not entry:
                obligation(family,m,'fail' if started and has_both and not transport_uncertain and not broadcast and key not in ambiguous_app else 'unknown','orphan_response','响应未找到对应请求（类型/CA/OA/TEST）');continue
            o=entry['o'];match=(a['body']==entry['body']) if tid!=103 or profile.get('clock_response','device_time')=='echo' else a['body'][:3]==entry['body'][:3]
            if not match:
                finish(o,'fail','response_mismatch','响应对象/限定词/时间与请求不匹配',m);pending_app.pop(key);continue
            if cot in ERROR_CAUSES or cot==7 and a['negative']:
                finish(o,'pass','negative_response','合法否定/错误响应完成事务',m);pending_app.pop(key)
            elif cot==7:
                if entry['confirmed']:finish(o,'fail','duplicate_confirmation','重复激活确认',m);pending_app.pop(key)
                elif tid==103:
                    o['timestamp_echo_equal']=a['body']==entry['body']
                    finish(o,'pass','clock_matched','对时请求/确认对应；时间回显按配置处理',m);pending_app.pop(key)
                else:entry['confirmed']=True; o['packet_numbers']+=m['packet_numbers']
            else:
                finish(o,'pass' if entry['confirmed'] else 'fail','gi_termination','总召唤结束前是否已有确认',m);pending_app.pop(key)
        else:
            obligation(family,m,'unknown','unsupported_transaction_variant','本版本尚未实现该事务变体')
    for o in list(pending_u.values())+[e['o'] for e in pending_app.values()]+[e['o'] for e in pending_cancel.values()]:
        timeout=profile.get('transaction_timeout_s')
        clock_ok=not any(frame>min(o['packet_numbers']) for frame in f.get('time_breaks',[]))
        expired=timeout is not None and clock_ok and started and has_both and not transport_uncertain and f.get('last_time',o['start_time'])-o['start_time']>timeout
        o.update(status='fail' if (complete and has_both or expired) else 'unknown',rule='transaction_timeout' if expired else 'unfinished_transaction',
                 detail='超过明确配置的事务时限' if expired else '完整连接结束仍未完成事务' if complete and has_both else '缺少对端/会话结束证据，不能断言事务失败')
    # Rebuild interaction diagnostics after pending objects have been finalized.
    issues=[]
    for m in messages:
        for status,items in [('fail',m['errors']),('unknown',m['unknown'])]:
            for rule,detail in items:issues.append(issue(rule,detail,m['packet_numbers'],f['id'],message=m['message'],status='unknown' if m['transport_unknown'] else status,part='semantic'))
    issues.extend(dict(o,part='interaction') for o in obligations if o['status']!='pass')
    return issues,obligations


def evaluate_pcap(path, ports=(2404,), *, profile=None, capture_mode='unknown', max_flow_bytes=64*1024**2, max_capture_bytes=256*1024**2):
    from .profiles import validate_profile,evaluate_profile
    profile=validate_profile(profile)
    if max_flow_bytes<=0 or max_capture_bytes<=0:raise ValueError('byte limits must be positive')
    path=Path(path);before=path.stat();flows,packet_count,tcp_count=read_flows(path,set(ports),max_flow_bytes,max_capture_bytes)
    all_messages=[];all_obligations=[];diagnostics=[];flow_reports=[];totals=Counter()
    for f in flows:
        messages=[];counts=Counter();diags=[]
        for d in (0,1):
            ms,ds,cs=reassemble(f,d);messages+=ms;diags+=ds;counts.update(cs)
        if f.get('uninspected_bytes'):
            counts['uninspected_bytes']+=f['uninspected_bytes']
            diags.append(issue('resource_limit',f"{f['uninspected_bytes']}载荷字节超过配置内存限额，未检查",f['packet_numbers'],f['id'],status='unknown'))
        uncertain=bool(diags)
        issues,obligations=evaluate_messages(f,messages,uncertain,profile)
        all_messages+=messages;all_obligations+=obligations;diagnostics+=diags+issues;totals.update(counts)
        flow_reports.append(dict(flow=f['id'],endpoints=f['endpoints'],first_packet=f['packet_numbers'][0],
                                 packet_count=len(f['packet_numbers']),bidirectional_payload=all(f['segments']),
                                 tcp_start_observed=f['syn'] is not None,tcp_close_observed=f['closed'],
                                 semantic=metric(m['status'] for m in messages),business_semantic=metric(m['status'] for m in messages if m['kind']=='I'),transport=dict(counts),interaction=metric(o['status'] for o in obligations)))
    semantic=metric(m['status'] for m in all_messages)
    semantic['confirmed_pass_scope']='identified APDUs only; unframed/missing bytes are separate and their message count is not invented'
    families={k:metric(o['status'] for o in all_obligations if o['family']==k) for k in sorted(set(INTERACTION_FAMILIES)|{o['family'] for o in all_obligations})}
    interaction=metric(o['status'] for o in all_obligations)
    # Family-macro score avoids thousands of ACK checks hiding one broken transaction.
    known_rates=[v['rate_percent'] for v in families.values() if v['rate_percent'] is not None]
    interaction['micro_rate_percent']=interaction['rate_percent']
    interaction['rate_percent']=round(sum(known_rates)/len(known_rates),6) if known_rates else None
    interaction['aggregation']='equal mean over evaluable interaction families; unknown families disclosed'
    interaction['families']=families
    interaction['unobserved_families']=[k for k,v in families.items() if v['total']==0]
    interaction['unknown_only_families']=[k for k,v in families.items() if v['total']>0 and v['rate_percent'] is None]
    interaction['observed_family_count']=sum(v['total']>0 for v in families.values())
    interaction['variants']={k:metric(o['status'] for o in all_obligations if o.get('variant')==k) for k in ('STARTDT','STOPDT','TESTFR','interrogation','clock_sync','deactivation')}
    byte_coverage=percent(totals['decoded_bytes'],totals['unique_bytes']+totals['uninspected_bytes'])
    from .transport import inspect_wire
    wire=inspect_wire(path,capture_mode)
    message_types=Counter(m['kind'] for m in all_messages)
    asdu_types=Counter(str(m['asdu']['type_id']) for m in all_messages if m['asdu'])
    supported=sum(1 for m in all_messages if m.get('asdu') and m['asdu']['type_id'] in SPECS)
    business=message_types['I']
    eligible=bool(business) and semantic['coverage_percent']==100 and supported==business and byte_coverage==100 and not totals['gap_bytes'] and not totals['conflict_bytes'] and wire['clean']
    check_rows=[c for m in all_messages for c in m['checks']]
    rules={key:dict(metric(c['status'] for c in check_rows if c['rule']==key),**description) for key,description in inventory().items()}
    sequence=metric(c['status'] for c in check_rows if RULES.get(c['rule'],('',))[0]=='sequence')
    intrinsic=metric(c['status'] for c in check_rows if RULES.get(c['rule'],('',))[0]=='message')
    business_messages=[m for m in all_messages if m['kind']=='I']
    public_messages=[]
    for m in all_messages:
        item={k:v for k,v in m.items() if k in ('flow','message','direction','packet_numbers','kind','ns','nr','u','status','time','checks')}
        if m['asdu']:
            item['asdu']={k:v for k,v in m['asdu'].items() if k not in ('body','checks')}
        public_messages.append(item)
    all_apdu_flows=[v['semantic']['rate_percent'] for v in flow_reports if v['semantic']['rate_percent'] is not None]
    assessed_flows=[v['business_semantic']['rate_percent'] for v in flow_reports if v['business_semantic']['rate_percent'] is not None]
    business_metric=metric(m['status'] for m in business_messages)
    profile_result=evaluate_profile(all_messages,all_obligations,profile)
    from .site_contract import evaluate_site_contract
    site_result=evaluate_site_contract(public_messages,profile.get('site_contract'),file_sha256(path))
    readiness='insufficient_evidence' if not eligible else 'clean' if not semantic['failed'] else 'threshold_pass_with_errors' if semantic['rate_percent']>90 and (business_metric['rate_percent'] or 0)>90 else 'below_threshold'
    input_hash=file_sha256(path);after=path.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
        raise ValueError('PCAP changed during evaluation; use a closed snapshot')
    return dict(rule_version=VERSION,evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                selection=dict(ports=list(ports),excluded_tcp_flows=tcp_count-len(flows),
                               candidate_packet_count=sum(len(f['packet_numbers']) for f in flows),
                               candidate_packet_percent=percent(sum(len(f['packet_numbers']) for f in flows),packet_count),max_flow_bytes=max_flow_bytes,max_capture_bytes=max_capture_bytes),input=str(path.resolve()),sha256=input_hash,
                profile=dict(cot_bytes=2,ca_bytes=2,ioa_bytes=3,supported_types=sorted(SPECS),
                             limitations=['bounded cause-family checks, not exhaustive IEC conformity certification',
                                          'no physical-process, site point-table or authorization inference',
                                          'application transactions implemented for TypeID 100/103 only',
                                          'no universal TypeID/COT matrix asserted; device profile is optional',
                                          'IPv4 fragment/IPv6 extension reassembly is not implemented'],
                             clock_response=profile.get('clock_response','device_time')),
                rule_inventory=rules,rule_sources=SOURCES,
                rule_exercise_percent=percent(sum(v['total']>0 for v in rules.values()),len(rules)),
                rule_evidence=metric(c['status'] for c in check_rows),
                semantic_components=dict(intrinsic_checks=intrinsic,sequence_checks=sequence,business_messages=business_metric),
                flow_macro_semantic_percent=sum(assessed_flows)/len(assessed_flows) if assessed_flows else None,
                flow_macro_all_apdu_percent=sum(all_apdu_flows)/len(all_apdu_flows) if all_apdu_flows else None,
                flow_all_semantic_clean_percent=percent(sum(f['semantic']['total']>0 and f['semantic']['failed']==0 and f['semantic']['unknown']==0 and f['transport']['gap_bytes']==0 and f['transport']['conflict_bytes']==0 and f['transport']['unique_bytes']==f['transport']['decoded_bytes'] for f in flow_reports),len(flow_reports)),
                transport_integrity=wire,external_profile=profile_result,site_semantics=site_result,
                packet_count=packet_count,tcp_flows=tcp_count,iec104_candidate_flows=len(flows),
                semantic=semantic,interaction=interaction,message_types=dict(message_types),asdu_types=dict(asdu_types),
                coverage=dict(observed_sequence_span_capture_percent=percent(totals['unique_bytes'],totals['unique_bytes']+totals['gap_bytes']),
                              type_support_percent=percent(supported,business),business_messages=business,
                              sequence_check_instances=sequence['total'],observed_types=sorted(asdu_types),
                              semantic_percent=semantic['coverage_percent'],interaction_percent=interaction['coverage_percent'],
                              payload_decoded_percent=byte_coverage,**dict(totals)),
                acceptance=dict(eligible=eligible,semantic_over_90=eligible and semantic['rate_percent']>90 and (business_metric['rate_percent'] or 0)>90,
                                all_apdu_rate_over_90=bool(semantic['rate_percent'] is not None and semantic['rate_percent']>90),
                                business_rate_over_90=bool(business_metric['rate_percent'] is not None and business_metric['rate_percent']>90),
                                status=readiness,status_scope='primary semantics only; not overall traffic quality',
                                flow_macro_over_90=bool(assessed_flows) and sum(assessed_flows)/len(assessed_flows)>90,
                                zero_semantic_errors=bool(semantic['total']) and not semantic['failed'] and not semantic['unknown'],
                                configured_profile_met=profile_result['all_requirements_met'],
                                configured_expectations_met=not profile_result['missing_expected_types'] and not profile_result['missing_required_transactions'] if profile_result['configured'] else None,
                                reason='requires I-frame and all-APDU rates both >90%, full type/message/payload coverage and clean wire evidence; interaction and configured expectations remain separate'),
                flows=flow_reports,messages=public_messages,interaction_instances=all_obligations,diagnostics=diagnostics,
                errors=[x for x in diagnostics if x.get('status')=='fail'],
                unknowns=[x for x in diagnostics if x.get('status')=='unknown'])


def main():
    ap=argparse.ArgumentParser(description='Read-only IEC104 two-part semantic scoring')
    ap.add_argument('pcap',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ports',type=int,nargs='+',default=[2404])
    ap.add_argument('--capture-mode',choices=['unknown','synthetic'],default='unknown')
    ap.add_argument('--profile',type=Path)
    ap.add_argument('--max-flow-bytes',type=int,default=64*1024**2)
    ap.add_argument('--max-capture-bytes',type=int,default=256*1024**2)
    args=ap.parse_args()
    if args.out.resolve()==args.pcap.resolve():ap.error('--out must differ from input PCAP')
    profile=json.loads(args.profile.read_text()) if args.profile else None
    r=evaluate_pcap(args.pcap,args.ports,profile=profile,capture_mode=args.capture_mode,max_flow_bytes=args.max_flow_bytes,max_capture_bytes=args.max_capture_bytes)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ['rule_version','semantic','interaction','coverage','acceptance']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
