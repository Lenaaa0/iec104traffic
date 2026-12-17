"""Wire integrity independent of the generator, with explicit offload uncertainty."""
from collections import Counter
import struct


def checksum(data):
    if len(data)%2:data+=b'\0'
    total=sum(struct.unpack('!%dH'%(len(data)//2),data))
    while total>>16:total=(total&65535)+(total>>16)
    return (~total)&65535


def inspect_wire(path, mode='unknown'):
    from scapy.all import IP,IPv6,TCP,PcapReader
    from .semantic import metric
    if mode not in ('unknown','synthetic'):raise ValueError('capture mode must be unknown or synthetic')
    checks=[];packets=Counter();last=None
    def add(rule,ok,index,detail,uncertain=False):
        status='pass' if ok else 'unknown' if uncertain else 'fail'
        checks.append(dict(rule=rule,status=status,packet_numbers=[index],part='transport',detail=detail))
    with PcapReader(str(path)) as reader:
        for index,p in enumerate(reader,1):
            # Scapy stores the original decimal timestamp, including ns PCAPs.
            packets['total']+=1;ts=p.time
            if last is not None:add('capture_time_order',ts>=last,index,'capture timestamps nondecreasing',mode!='synthetic')
            last=ts
            if getattr(p,'wirelen',len(bytes(p)))>len(bytes(p)):
                add('snaplen_truncation',False,index,'captured frame shorter than on-wire length',True)
            if IP not in p and IPv6 not in p:
                packets['non_ip']+=1;continue
            if IP in p:
                ip=p[IP];raw=bytes(ip);ihl=int(ip.ihl if ip.ihl is not None else 5)*4;total=int(ip.len if ip.len is not None else len(raw))
                add('ip_length',ihl>=20 and ihl<=total<=len(raw),index,'IPv4 header/total length')
                add('ip_checksum',checksum(raw[:ihl])==0,index,'IPv4 header checksum',mode!='synthetic')
                if int(ip.frag) or int(ip.flags)&1:
                    packets['fragmented_ip']+=1
                    add('fragmented_ip',False,index,'IP fragment reassembly not implemented in this evaluator',True);continue
                if TCP not in ip:packets['non_tcp_ip']+=1;continue
                tcp_bytes=raw[ihl:total]
                import socket
                pseudo=socket.inet_aton(ip.src)+socket.inet_aton(ip.dst)+struct.pack('!BBH',0,6,len(tcp_bytes))
            else:
                ip=p[IPv6]
                if TCP not in ip:packets['non_tcp_ip']+=1;continue
                # Extension headers need a separate IPv6 reassembly/pseudoheader audit.
                if int(ip.nh)!=6:
                    add('ipv6_extension',False,index,'IPv6 extension-header validation not implemented',True);continue
                raw=bytes(ip);plen=int(ip.plen if ip.plen is not None else len(raw)-40)
                add('ipv6_payload_length',20<=plen<=len(raw)-40,index,'IPv6 direct TCP payload length')
                tcp_bytes=raw[40:40+plen]
                import socket
                pseudo=socket.inet_pton(socket.AF_INET6,ip.src)+socket.inet_pton(socket.AF_INET6,ip.dst)+struct.pack('!I3xB',len(tcp_bytes),6)
            packets['tcp']+=1
            good=len(tcp_bytes)>=20 and 20<=(tcp_bytes[12]>>4)*4<=len(tcp_bytes)
            add('tcp_header_length',good,index,'TCP data offset bounds')
            if good:add('tcp_checksum',checksum(pseudo+tcp_bytes)==0,index,'TCP pseudoheader checksum; invalid may be capture offload',mode!='synthetic')
    by_rule={r:metric(c['status'] for c in checks if c['rule']==r) for r in sorted({c['rule'] for c in checks})}
    summary=metric(c['status'] for c in checks)
    return dict(capture_mode=mode,summary=summary,by_rule=by_rule,packet_counts=dict(packets),
                findings=[c for c in checks if c['status']!='pass'],
                clean=bool(checks) and summary['failed']==0 and summary['unknown']==0,
                note='wire integrity is separate from IEC semantic score; default does not assume checksum offload absent')
