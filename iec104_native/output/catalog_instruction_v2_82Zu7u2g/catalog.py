"""Inspect existing offline files and match declared capture metadata."""
import hashlib
import struct
from fractions import Fraction
from pathlib import Path

def inspect_capture(path, scene):
    digest=hashlib.sha256()
    magic_units={
        bytes.fromhex('d4c3b2a1'):('<',10**6), bytes.fromhex('a1b2c3d4'):('>',10**6),
        bytes.fromhex('4d3cb2a1'):('<',10**9), bytes.fromhex('a1b23c4d'):('>',10**9)
    }
    count=0
    with path.open('rb') as fh:
        header=fh.read(24)
        digest.update(header)
        endian,units=magic_units[header[:4]]
        earliest=latest=None
        while record:=fh.read(16):
            sec,frac,size,_=struct.unpack(endian+'IIII',record)
            data=fh.read(size)
            if len(data)!=size or frac>=units:
                raise ValueError(f'invalid record in {path}')
            digest.update(record)
            digest.update(data)
            stamp=sec*units+frac
            earliest=stamp if earliest is None else min(earliest,stamp)
            latest=stamp if latest is None else max(latest,stamp)
            count+=1
    span=Fraction(latest-earliest,units) if count else Fraction(0)
    rate=Fraction(count-1)/span if span else None
    return dict(path=str(path),scenario=scene,packets=count,sha256=digest.hexdigest(),
                span_s=str(span),mean_rate=str(rate) if rate is not None else None,
                mean_pps_display=round(float(rate),4) if rate is not None else None)

def catalog():
    root=Path('iec104_native/output/sandi_fields')
    files=sorted(root.glob('shared_telemetry*/*.pcap'))
    rows=[]
    for path in files:
        if '-flood-conditioned-' in path.name:
            rows.append(inspect_capture(path,'flood'))
        elif '-normal-' in path.name:
            rows.append(inspect_capture(path,'normal'))
    scene_root=root.parent/'sandi_flood'
    for path in sorted(scene_root.glob('*.pcap')):
        words=path.stem.replace('_','-').split('-')
        tags={'normal','flood'}.intersection(words)
        if len(tags)==1:
            rows.append(inspect_capture(path,tags.pop()))
    return rows

def lookup(query,rows):
    if query is None: return dict(status='clarification_required')
    supported={'scenario','rate_pps','duration_s','packets'}
    if not isinstance(query,dict) or query.get('scenario') not in ('normal','flood'):
        return dict(status='invalid_model_output')
    if query.keys()-supported: return dict(status='unindexed_fields')
    for key in query.keys()-{'scenario'}:
        if type(query[key]) is not int or query[key]<=0: return dict(status='invalid_model_output')
    result=[]
    for row in rows:
        if row['scenario']!=query['scenario']: continue
        if 'packets' in query and query['packets']!=row['packets']: continue
        if 'rate_pps' in query and (not row['mean_rate'] or query['rate_pps']!=Fraction(row['mean_rate'])): continue
        if 'duration_s' in query and query['duration_s']!=Fraction(row['span_s']): continue
        result.append(row)
    return dict(status='matched' if result else 'no_matching_capture',matches=result)
