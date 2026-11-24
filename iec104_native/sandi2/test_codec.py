import struct
from .codec import SegmentBuffer,parse_segment,serialize
def test_segmented_and_coalesced_normal_apdus():
    raw=bytes.fromhex("680401000200")*2
    b=SegmentBuffer()
    assert b.feed(65530,raw[:4]) is None
    assert b.feed(65534,raw[4:8]) is None
    got,cuts=b.feed(65538,raw[8:])
    assert cuts==(4,4,4)
    lay,values,clocks,controls=parse_segment(got,False,0)
    assert serialize(lay,values,clocks,controls,0)==raw
def test_sequence_gap_clears_partial():
    b=SegmentBuffer()
    assert b.feed(0,b"\x68") is None
    raw=bytes.fromhex("680401000200")
    assert b.feed(25,raw)==(raw,(len(raw),))
def test_sequence_address_multi_object():
    raw=bytes.fromhex("6810000000000182140001000f00000100")
    raw=bytes((104,len(raw)-2))+raw[2:]
    lay,vals,clocks,ctrl=parse_segment(raw,True,0)
    assert [o[0] for o in lay[1][0][-1]]==[15,16]
    assert serialize(lay,vals,clocks,ctrl,0,True)==raw
