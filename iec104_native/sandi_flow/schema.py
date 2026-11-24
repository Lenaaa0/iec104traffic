"""SANDI normal monitoring streams. The language model writes two ordered records per turn."""
import json
import math
import struct

HEADER_PROMPT = "Start a normal IEC104 TCP flow. Output JSON [client_host,client_port,server_host]."
WIDTH = 2
HISTORY = 4
FORMATS = {34: "<h", 36: "<f"}

def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def prompt(header, history):
    return ("Continue this normal IEC104 flow with two ordered records. "
            "Each row: [gap_ms,direction,frame]; for I frames append type,cause,ca,objects. "
            "Objects: [ioa,value,quality]. Output JSON only.\nEndpoint: " +
            compact(header) + "\nHistory: " + compact(history[-HISTORY:]))

def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi

def valid_header(h):
    return (type(h) is list and len(h) == 3 and integer(h[0],1,254)
            and integer(h[1],1024,65535) and h[1] != 2404 and integer(h[2],1,254))

def valid(row):
    if type(row) is not list or len(row) not in (3,7) or not integer(row[0],0,60000):
        return False
    if row[2] == "S":
        return len(row)==3 and row[1]=="C"
    if len(row)!=7 or row[1:3]!=["R","I"] or not integer(row[3],34,36) or row[3] not in FORMATS:
        return False
    if not integer(row[4],1,20) or row[4] not in (1,2,3,5,20) or not integer(row[5],1,65534):
        return False
    if type(row[6]) is not list or not 1 <= len(row[6]) <= 3:
        return False
    for obj in row[6]:
        if type(obj) is not list or len(obj)!=3:
            return False
        ioa, value, quality = obj
        if not integer(ioa,0,0xffffff) or not integer(quality,0,255) or quality & 0x0e:
            return False
        if row[3]==34 and not integer(value,-32768,32767):
            return False
        if type(value) not in (int,float) or abs(value)>3.4028234e38 or not math.isfinite(value):
            return False
    return True

def decode(data, gap, from_server):
    """Keep one complete telemetry/ack APDU per record. Other records cut the window."""
    if len(data)<6 or data[0]!=104 or data[1]+2!=len(data):
        return None
    if not from_server and data[2:4]==b'\x01\x00' and len(data)==6:
        return [gap,"C","S"]
    if not from_server or data[2]&1 or len(data)<12:
        return None
    tid, count, cause, origin = data[6:10]
    if tid not in FORMATS or not 1<=count<=3 or origin!=0:
        return None
    fmt=FORMATS[tid]
    size=struct.calcsize(fmt)
    if len(data)!=12+count*(3+size+1+7):
        return None
    objects=[]
    for k in range(count):
        i=12+k*(3+size+1+7)
        value=struct.unpack_from(fmt,data,i+3)[0]
        if tid==36:
            value=float(format(value,".6g"))
        objects.append([int.from_bytes(data[i:i+3],"little"),value,data[i+3+size]])
    row=[gap,"R","I",tid,cause,int.from_bytes(data[10:12],"little"),objects]
    return row if valid(row) else None
