"""Generate an offline normal monitoring flow autoregressively with one SANDI prefix."""
import argparse
import gc
import json
import struct
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from iec104_generation.tcp_flow_builder import TcpEndpoint, TcpFlowBuilder
from iec104_generation.schema import Direction
from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.packet_instruction import PacketRequest, checked_request
from .schema import FORMATS, HEADER_PROMPT, WIDTH, prompt, valid, valid_header

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"iec104_native/output/sandi_flow_v1"
CLIENT=Direction.CONTROL_TO_MONITOR
SERVER=Direction.MONITOR_TO_CONTROL

def sample(model, text, accepts, attempts):
    for _ in range(8):
        response=model.generate(text)
        try:
            value=json.loads(response)
        except ValueError:
            value=None
        ok=accepts(value)
        attempts.append(dict(output=response,accepted=ok))
        if ok:
            return value
    raise ValueError(f"模型连续8次未给出合法记录。最后输出 {response!r}")

def encode_time(timestamp):
    t=datetime.fromtimestamp(timestamp,timezone.utc)
    return struct.pack("<H5B",1000*t.second+t.microsecond//1000,t.minute,t.hour,
                       t.day | t.isoweekday()<<5,t.month,t.year%100)

def encode(row, sent, timestamp):
    if row[2]=="S":
        return b"\x68\x04"+struct.pack("<HH",1,(sent%32768)<<1)
    _,_,_,tid,cot,ca,objects=row
    body=bytearray(struct.pack("<HHBBBBH",(sent%32768)<<1,0,tid,len(objects),cot,0,ca))
    for address,value,quality in objects:
        body.extend(address.to_bytes(3,"little"))
        body.extend(struct.pack(FORMATS[tid],value))
        body.append(quality)
        body.extend(encode_time(timestamp))
    return bytes((104,len(body)))+body

def make_flow(model, budget, base, used):
    attempts=[]
    endpoint=sample(model,HEADER_PROMPT,lambda x:valid_header(x) and tuple(x) not in used,attempts)
    used.add(tuple(endpoint))
    client,port,server=endpoint
    flow=TcpFlowBuilder(TcpEndpoint(f"192.0.2.{client}",port),TcpEndpoint(f"198.51.100.{server}",2404),
                        base_timestamp=base)
    flow.handshake()
    flow.send_data_at(CLIENT,b"\x68\x04\x07\x00\x00\x00",0.004)
    flow.send_data_at(SERVER,b"\x68\x04\x0b\x00\x00\x00",0.005)
    rows=[]
    offset=.006
    sent=0
    event_times=[]
    while len(rows)<budget-8:
        block=sample(model,prompt(endpoint,rows),
                     lambda x:isinstance(x,list) and len(x)==WIDTH and all(valid(row) for row in x),attempts)
        for row in block[:budget-8-len(rows)]:
            offset+=row[0]/1000
            event_times.append(base+offset)
            apdu=encode(row,sent,base+offset)
            flow.send_data_at(SERVER if row[1]=="R" else CLIENT,apdu,offset)
            sent+=int(row[2]=="I")
            rows.append(row)
    flow.teardown()
    packets=flow.packets
    # The existing TCP builder advances its internal clock by 200 us per send.
    # Retain equally timestamped records when the model emits a zero interval.
    for packet,timestamp in zip(packets[5:-3],event_times):
        packet.time=timestamp
    return packets,dict(endpoint=endpoint,events=rows,attempts=attempts)

def generate(args):
    import torch
    from scapy.all import wrpcap
    from .verify import verify_capture
    torch.manual_seed(args.seed)
    settings=dict(model_path=args.model_path,device=args.device,dtype=args.dtype)
    if args.instruction is not None:
        reader=ChatGLM2Backend(**settings,peft_path=args.instruction_peft,max_new_tokens=64)
        request,_=checked_request(args.instruction,reader)
        del reader
        gc.collect()
    else:
        request=PacketRequest(args.sessions,32 if args.packets is None else args.packets,"total")
    budgets=request.budgets()
    model=ChatGLM2Backend(**settings,peft_path=args.flow_peft,do_sample=True,top_p=.85,
                          temperature=.75,max_new_tokens=200)
    all_packets=[]
    traces=[]
    used=set()
    base=1700000000.0
    for budget in budgets:
        packets,trace=make_flow(model,budget,base,used)
        base=float(packets[-1].time)+1
        all_packets.extend(packets)
        traces.append(trace)
    out=Path(args.out)
    report=Path(args.report) if args.report else out.with_suffix(".report.json")
    if report.resolve()==out.resolve():
        raise ValueError("PCAP 和报告需要不同的文件")
    out.parent.mkdir(parents=True,exist_ok=True)
    report.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        p=Path(tmp)/"flow.pcap"
        wrpcap(str(p),all_packets)
        verify_capture(p,budgets,traces)
        p.replace(out)
    result=dict(instruction=args.instruction,seed=args.seed,packets_per_flow=budgets,
                unified_prefix=str(args.flow_peft),sessions=traces,
                fields=dict(endpoint=["client_host","client_port","server_host"],
                            event=["delta_ms","direction","frame","type_id","cot","ca","objects"],
                            object=["ioa","value","quality"]),readback_verified=True)
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(out, budgets, "model calls",sum(len(t["attempts"]) for t in traces))

def add_options(p):
    p.add_argument("--flow-peft",default=str(OUT/"unified_prefix"))
    p.add_argument("--packets",type=int,help="整个离线 PCAP 的总包数")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_options(p)
    p.add_argument("--instruction")
    p.add_argument("--sessions",type=int,default=1)
    p.add_argument("--seed",type=int,default=927)
    p.add_argument("--model-path",default=str(ROOT/"models/chatglm2/chatglm2-6b"))
    p.add_argument("--instruction-peft",default=str(ROOT/"iec104_native/output/instruction_v1/instruction_peft"))
    p.add_argument("--out",default=str(OUT/"flow.pcap"))
    p.add_argument("--report")
    p.add_argument("--device",default="cuda")
    p.add_argument("--dtype",default="float16")
    generate(p.parse_args())

if __name__=="__main__":
    main()
