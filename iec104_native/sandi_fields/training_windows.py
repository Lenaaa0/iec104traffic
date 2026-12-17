"""Encode a self-contained numeric history in every training window.

Old token slicing inherited deltas from measurements outside the model input.
Keep the externally known transaction state, but make each point's first value
absolute, exactly as a fresh generated sequence does. No records are discarded
because they contain many objects; the trainer may score long records in chunks.
"""
from copy import deepcopy
from .context import EventContext
from .events import SCENE_NORMAL, STATION, START, encode, usable


def training_windows(layouts, group, scene=0, max_records=16, representation='delta', gap_profiles=None):
    result=[]
    for _,endpoint,rows in group:
        full=EventContext(representation);context=None;tokens=[];count=0
        for row in rows:
            if row is None or not usable(layouts[row[0]]):
                if tokens:result.append(tokens)
                full=EventContext(representation);context=None;tokens=[];count=0
                continue
            if context is None:
                context=EventContext(representation)
                context.gap_profile=(gap_profiles or {}).get(f'{scene}:{endpoint[-1]}')
                context.transactions=deepcopy(full.transactions)
                tokens=[SCENE_NORMAL+scene,STATION+endpoint[-1]]
            code,gap,values,clocks=row;layout=layouts[code]
            tokens.extend([START,*context.prefix(),*encode(layout,gap,values,context)])
            context.ingest(layout,gap,values,clocks);full.ingest(layout,gap,values,clocks)
            count+=1
            if count>=max_records:
                result.append(tokens);tokens=[];context=None;count=0
        if tokens:result.append(tokens)
    return result
