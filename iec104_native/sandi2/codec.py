"""Field codec for the eight ASDU types in the public SANDI normal capture."""
import math
import struct
from datetime import datetime, timezone, timedelta

# Element format (value/descriptor, quality octet, CP56Time2a).
FORM = {1:("B",False,False),9:("h",True,False),13:("f",True,False),
        30:("B",False,True),34:("h",True,True),36:("f",True,True),
        100:("B",False,False),103:("",False,True)}
UTC=timezone.utc

def clock_decode(data):
    ms,minute,hour,day,month,year=struct.unpack("<H5B",data)
    t=datetime(2000+(year&127),month&15,day&31,hour&31,minute&63,ms//1000,(ms%1000)*1000,tzinfo=UTC)
    # Preserve flags and weekday for exact audit.
    return round(t.timestamp()*1000), (minute&192,hour&224,day>>5,month&240,year&128)

def clock_encode(ms, flags, source_day=False):
    d=datetime.fromtimestamp(ms//1000,UTC)
    minute,hour,weekday,month,year=flags
    return struct.pack("<H5B",d.second*1000+ms%1000,d.minute|minute,d.hour|hour,
                       d.day|((weekday if source_day else d.isoweekday())<<5),d.month|month,(d.year%100)|year)

def parse_segment(data, server, capture_ms):
    """Return the packet layout, numeric values, device-clock offsets and control words."""
    layout=[]; values=[]; clocks=[]; controls=[]
    off=0
    while off<len(data):
        if data[off]!=104 or off+6>len(data):raise ValueError("header")
        end=off+2+data[off+1]
        if end>len(data) or end<off+6:raise ValueError("length")
        raw=data[off:end]; off=end
        controls.append(raw[2:6])
        if raw[2]&1:
            if len(raw)!=6:raise ValueError("control length")
            layout.append(("S",) if raw[2]&3==1 else ("U",raw[2]))
            continue
        tid,vsq,cot,oa,ca=struct.unpack_from("<BBBBH",raw,6)
        fmt,quality,timed=FORM[tid]
        sq=vsq>>7
        pos=12; objs=[]
        for i in range(vsq&127):
            if i==0 or not sq:
                addr=int.from_bytes(raw[pos:pos+3],"little");pos+=3
            else:addr+=1
            if fmt:
                value=struct.unpack_from("<"+fmt,raw,pos)[0];pos+=struct.calcsize(fmt)
                if not math.isfinite(value):raise ValueError("nonfinite")
                values.append(value)
            q=raw[pos] if quality else 0
            pos+=int(quality)
            flags=()
            if timed:
                wall,flags=clock_decode(raw[pos:pos+7]);pos+=7
                clocks.append(wall-capture_ms)
            objs.append((addr,q,flags))
        if pos!=len(raw):raise ValueError("element length")
        layout.append(("I",tid,sq,cot,oa,ca,tuple(objs)))
    return (server,tuple(layout)),values,clocks,controls

def serialize(layout, values, clocks, controls, capture_ms, audit=False):
    data=bytearray()
    values=iter(values); clocks=iter(clocks)
    for frame,ctrl in zip(layout[1],controls):
        body=bytearray(ctrl)
        if frame[0]=="I":
            _,tid,sq,cot,oa,ca,objs=frame
            fmt,quality,timed=FORM[tid]
            body.extend(struct.pack("<BBBBH",tid,len(objs)|(sq<<7),cot,oa,ca))
            for i,(addr,q,flags) in enumerate(objs):
                if not sq or i==0:body.extend(addr.to_bytes(3,"little"))
                if fmt:body.extend(struct.pack("<"+fmt,next(values)))
                if quality:body.append(q)
                if timed:body.extend(clock_encode(capture_ms+next(clocks),flags,audit))
        data.extend((104,len(body)));data.extend(body)
    return bytes(data)

def points(layout):
    for f in layout[1]:
        if f[0]=="I":
            for addr,q,flags in f[-1]:
                yield (layout[0],f[5],f[1],addr)

def normal_v1(layout):
    if len(layout[1])!=1:return False
    f=layout[1][0]
    if f[0]=="S":return not layout[0]
    return f[0]=="I" and layout[0] and f[1] in (34,36) and f[2]==0 and len(f[-1])<=3

class SegmentBuffer:
    """Reassemble a contiguous run ending at an APDU boundary; retain its wire cuts."""
    def __init__(self):
        self.buffer=bytearray()
        self.cuts=[]
        self.expected=None

    def feed(self, seq, payload):
        if self.expected is not None and self.expected!=seq:
            self.buffer.clear()
            self.cuts.clear()
        self.expected=(seq+len(payload))%(2**32)
        self.buffer.extend(payload)
        self.cuts.append(len(payload))
        pos=0
        while pos<len(self.buffer):
            if self.buffer[pos]!=104:
                self.buffer.clear()
                self.cuts.clear()
                raise ValueError("partial or missing APDU start")
            if pos+1==len(self.buffer):return None
            length=self.buffer[pos+1]
            if not 4<=length<=253:
                self.buffer.clear()
                self.cuts.clear()
                raise ValueError("invalid APDU length")
            pos+=2+length
            if pos>len(self.buffer):return None
        completed=(bytes(self.buffer),tuple(self.cuts))
        self.buffer.clear()
        self.cuts.clear()
        return completed
