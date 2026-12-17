"""Generate and read back normal offline flows from categorical ChatGLM2 predictions."""
import gc
import gzip
import json
import pickle
import random
import struct
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from scapy.all import IP,TCP,PcapReader,wrpcap
from iec104_generation.flow_validator import verify_ip_checksum,verify_tcp_checksum
from iec104_generation.tcp_flow_builder import TcpFlowBuilder,TcpEndpoint
from iec104_native.sandi_flow.generate import CLIENT,SERVER
from iec104_native.packet_instruction import PacketRequest,checked_request
from iec104_generation.trafficllm_backend import ChatGLM2Backend
from .codec import FORM,points,serialize,parse_segment
from .learn import Backbone,head,OUT

def draw_fields(layout, fields, rng, memory, index, limit):
    values=[];lags=[]
    for key in points(layout):
        fmt,_,timed=FORM[key[2]]
        if fmt:
            q,m,slope,noise,_=fields['values'][key]
            prev=memory.get(key)
            if prev and index-prev[0]<=limit and key[2] in (9,13,34,36):
                value=m+slope*(prev[1]-m)+rng.choice(noise)
                value=min(q[-1],max(q[0],value))
            else:value=rng.choice(q)
            if fmt!='f':value=round(value)
            values.append(value);memory[key]=(index,value)
        if timed:lags.append(rng.choice(fields['lags'][key]))
    return values,lags

class Generator:
    def __init__(self):
        self.bb=Backbone()
        self.layouts=pickle.load(gzip.open(OUT/"layouts.gz","rb"))
        self.fields=pickle.load(gzip.open(OUT/'fields.gz','rb'))

    def select(self,stage):
        self.table,self.interpolation=({},0.)
        if stage=="final":
            self.table,self.interpolation=pickle.load(gzip.open(OUT/"continuation.gz","rb"))
            stage="expanded"
        ckpt=torch.load(OUT/(stage+'.pt'),weights_only=False)
        self.codes=ckpt['codes'];self.context=ckpt['context']
        self.head=head(len(self.codes)).eval()
        self.head.load_state_dict(ckpt['weights'])
        # The file wrapper establishes and closes TCP/STARTDT. Omit source U
        # exchanges from sampling: a pending test/confirmation needs peer state.
        self.forbidden=[i for i,c in enumerate(self.codes) if not i or
                        any(f[0]=='U' for f in self.layouts[c][1])]

    @torch.inference_mode()
    def sequences(self, lengths, rng, endpoints=None):
        outputs=[[] for _ in lengths]
        ctx=torch.zeros((len(lengths),1),dtype=torch.long,device='cuda')
        allowed=None
        if endpoints is not None:
            sets=self.fields["seen_layouts"]
            allowed=torch.tensor([[code in sets[ep[-1]] for code in self.codes]
                                  for ep in endpoints],dtype=torch.bool,device="cuda")
        for i in range(max(lengths)):
            logits=self.head(self.bb.features(ctx)[:,-1])
            logits[:,self.forbidden]=-torch.inf
            probs=logits.softmax(-1)
            if self.interpolation:
                from .continuation import distribution
                for k,history in enumerate(ctx.tolist()):
                    counts=distribution(history,self.table)
                    if counts is None:continue
                    freq,total=counts
                    indices=list(freq)
                    probs[k]*=1-self.interpolation
                    probs[k,indices]+=torch.tensor(list(freq.values()),device="cuda")*(self.interpolation/total)
                probs[:,self.forbidden]=0
            if allowed is not None:
                probs.masked_fill_(~allowed,0)
            sampled=torch.multinomial(probs,1,generator=rng)
            for k,x in enumerate(sampled.flatten().tolist()):
                if i<lengths[k]:outputs[k].append(self.codes[x])
            ctx=torch.cat((ctx,sampled),dim=1)[:,-self.context:]
        return outputs

    def assemble(self, codes, ep, base, rng):
        def events():
            memory = {}
            for i, code in enumerate(codes):
                layout = self.layouts[code]
                gap = rng.choice(self.fields["gaps"][code])
                values, lags = draw_fields(layout, self.fields, rng, memory, i, self.context)
                yield layout, gap, values, lags

        return assemble_events(events(), ep, base)


def assemble_events(events, ep, base, wire=None, rng=None):
    """Encode supplied application events into a complete TCP/STARTDT capture."""
    c,port,s=ep
    flow=TcpFlowBuilder(TcpEndpoint(f"192.0.2.{c}",port),TcpEndpoint(f"198.51.100.{s}",2404),base_timestamp=base,
                        wire=wire, rng=rng)
    flow.handshake()
    flow.send_data_at(CLIENT,bytes.fromhex("680407000000"),.004)
    flow.send_data_at(SERVER,bytes.fromhex("68040b000000"),.005)
    offset=5000; times=[];expected=[];sent=[0,0];types=Counter();multi=0
    gaps=[];revisit=[];last={};changes=[]
    for layout,gap,values,lags in events:
        server,frames=layout; ctrl=[]
        gaps.append(gap);offset+=gap
        when=round(base*1e6)+offset
        for f in frames:
            if f[0]=='I':
                ctrl.append(struct.pack('<HH',2*(sent[server]%32768),2*(sent[not server]%32768)))
                sent[server]+=1;types[f[1]]+=1
            else:ctrl.append(struct.pack('<HH',1,2*(sent[not server]%32768)))
        vi=iter(values)
        for k in points(layout):
            if not FORM[k[2]][0]:continue
            val=next(vi)
            if k[2] in (34,36):
                if k in last:
                    ot,ov=last[k];revisit.append((when-ot)/1000);changes.append(abs(val-ov))
                last[k]=(when,val)
        multi+=int(len(frames)>1)
        raw=serialize(layout,values,lags,ctrl,when//1000)
        flow.send_data_at(SERVER if server else CLIENT,raw,offset/1e6)
        times.append(when/1e6);expected.append(raw)
    flow.teardown()
    packets=flow.packets
    for packet,t in zip(packets[5:-3],times):packet.time=t
    return packets,expected,dict(types=types,multi=multi,gaps_us=gaps,revisit_ms=revisit,abs_changes=changes)

def validate(path,budgets,expected):
    groups={}
    with PcapReader(str(path)) as reader:
        for p in reader:
            ip,tcp=p[IP],p[TCP]
            if not verify_ip_checksum(bytes(ip))[0] or not verify_tcp_checksum(bytes(p),ip.src,ip.dst)[0]:
                raise ValueError("checksum")
            key=tuple(sorted(((ip.src,tcp.sport),(ip.dst,tcp.dport))))
            groups.setdefault(key,[]).append(p)
    if list(map(len,groups.values()))!=budgets:raise ValueError("budget")
    for group,want in zip(groups.values(),expected):
        actual=[bytes(p[TCP].payload) for p in group[5:-3]]
        if actual!=want:raise ValueError("APDU bytes")
        if any(b.time<a.time for a,b in zip(group,group[1:])):raise ValueError("timestamps")
        sent=[0,0]
        for p in group[5:-3]:
            d=p[TCP].sport==2404
            layout,_,_,controls=parse_segment(bytes(p[TCP].payload),d,int(p.time*1000))
            for f,c in zip(layout[1],controls):
                tx,rx=struct.unpack('<HH',c)
                if rx!=2*(sent[not d]%32768):raise ValueError("N(R)")
                if f[0]=='I':
                    if tx!=2*(sent[d]%32768):raise ValueError("N(S)")
                    sent[d]+=1

def write(model,budgets,seed,path,report_path,stage,instruction=None,station=None):
    rng=random.Random(seed)
    gpu_rng=torch.Generator(device='cuda').manual_seed(seed)
    pool=[ep for ep in model.fields["endpoints"] if station is None or ep[-1]==station]
    if not pool:raise ValueError(f"No training endpoints for station {station}")
    endpoints=[rng.choice(pool) for _ in budgets]
    blocks=model.sequences([b-8 for b in budgets],gpu_rng,endpoints if stage in ("final","peft","field-peft") else None)
    all_packets=[]; expected=[];stats=[];base=1700000000.;used=set();assigned=[]
    for i,block in enumerate(blocks):
        c,port,s=endpoints[i]
        while (c,port,s) in used or port==2404:port=1024+(port-1023)%64512
        used.add((c,port,s))
        assigned.append((c,port,s))
        packets,raw,summary=model.assemble(block,(c,port,s),base,rng)
        base=float(packets[-1].time)+1
        expected.append(raw);stats.append(summary);all_packets.extend(packets)
    path=Path(path);report_path=Path(report_path)
    if path.resolve()==report_path.resolve():raise ValueError("Output path collision")
    path.parent.mkdir(parents=True,exist_ok=True);report_path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as d:
        tmp=Path(d)/'pending.pcap';wrpcap(str(tmp),all_packets);validate(tmp,budgets,expected);tmp.replace(path)
    report=dict(stage=stage,seed=seed,instruction=instruction,budgets=budgets,endpoints=assigned,stats=stats,verified=True)
    report_path.write_text(json.dumps(report))
    return report

def generate(args):
    if args.instruction is not None:
        reader=ChatGLM2Backend(args.model_path,args.instruction_peft,device=args.device,dtype=args.dtype,max_new_tokens=64)
        req,_=checked_request(args.instruction,reader);del reader;gc.collect()
    else:req=PacketRequest(args.sessions,args.packets,'total')
    model=Generator();model.select('final')
    write(model,req.budgets(),args.seed,args.out,args.report or Path(args.out).with_suffix('.report.json'),
          'final',args.instruction,getattr(args,"sandi_station",None))
