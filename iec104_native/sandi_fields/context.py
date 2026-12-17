"""Causal transaction and measurement inputs for field continuation."""
import math

from iec104_native.sandi_peft.data import History
from iec104_native.sandi2.fields import entries

REPRESENTATIONS = ("legacy", "absolute", "delta")
ANALOG = (9, 13, 34, 36)

def physical_key(key):
    return key[0],key[1],{9:9,34:9,13:13,36:13}.get(key[2],key[2]),key[3]


class EventContext:
    def __init__(self, representation):
        self.representation = representation
        self.transactions = History(None)
        self.values = {}
        self.physical = {}
        self.last_direction = None
        self.last_server_i_time = None

    def prefix(self):
        if self.representation == "legacy":
            return ()
        tx = self.transactions
        if tx.gi:
            _, phase, start, count, _ = tx.gi
            age = round(16 * math.log1p((tx.time_us - start) / 1000))
        else:
            phase = count = age = 0
        return phase, min(age, 255), min(count, 255), int(tx.clock is not None)

    def anchor(self, key):
        if self.representation == "delta" and key[2] in ANALOG:
            i, value = self.values.get(key, (-100, 0))
            if self.transactions.index - i <= 32:
                return value
        return 0

    def has_anchor(self,key):
        return self.representation == "delta" and key[2] in ANALOG and key in self.values and self.transactions.index-self.values[key][0] <= 32

    def ingest(self, layout, gap, values, clocks):
        tx = self.transactions
        tx.time_us += max(0, gap)
        self.last_direction = layout[0]
        if layout[0] and any(f[0] == "I" for f in layout[1]):self.last_server_i_time = tx.time_us
        if self.representation == "legacy":
            return
        quality=[o[1] for f in layout[1] if f[0]=='I' for o in f[-1]]
        physical_updates={}
        for (key,value,_),q in zip(entries(layout,values,clocks),quality):
            if key[2] in ANALOG and not q&128:
                physical_updates[physical_key(key)]=value
        for pk,value in physical_updates.items():
            previous=self.physical.get(pk)
            scale=1000 if pk[2]==13 else 1
            delta=(round(value*scale)-round(previous[2]*scale))/scale if previous else None
            self.physical[pk]=(tx.index,tx.time_us,value,delta)
        for key, value, _ in entries(layout, values, clocks):
            if key[2] in ANALOG:
                self.values[key] = tx.index, value
        tx.update_transactions(layout, [0] * 8)
        tx.index += 1


def rebase_history(history, current):
    """Re-encode retained events with visible numeric anchors after a KV reset.

    A retained first value must be absolute. Merely retaining already encoded
    delta tokens can leave their anchor outside the model's visible window.
    Transaction state/time is inherited, since it is an explicit input.
    """
    from copy import deepcopy
    from .events import START,encode
    result=EventContext(current.representation)
    result.gap_profile=getattr(current,'gap_profile',None)
    result.last_direction=current.last_direction
    result.last_server_i_time=current.last_server_i_time
    if hasattr(current,'gap_jitter'):result.gap_jitter=current.gap_jitter
    result.transactions=deepcopy(history[0][1] if history else current.transactions)
    records=[]
    for event,_ in history:
        layout,gap,values,clocks=event
        records.append([START,*result.prefix(),*encode(layout,gap,values,result)])
        result.ingest(layout,gap,values,clocks)
    result.physical=deepcopy(current.physical)
    return result,records
