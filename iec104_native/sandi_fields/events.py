"""Encode each protocol field separately into a small numeric vocabulary."""
import struct
from collections import Counter
from array import array

from iec104_native.sandi2.codec import FORM
from iec104_native.sandi_peft.data import read, usable
from iec104_native.sandi_peft.generate import advance
from .context import EventContext,physical_key
from .gap_codec import gap_bin, gap_value, BINS

TYPES = tuple(sorted(FORM))
BYTE = tuple(range(256))
START = 256
STATION = 257
SCENE_NORMAL = 264
SCENE_FLOOD = 265
VOCAB = SCENE_FLOOD + 1
FLOAT_SCALE = 1000
CONTEXT = 512
MAX_GAP = (1 << 24) - 1


def number(value, width):
    yield from int(value).to_bytes(width, "big")


def encode(layout, gap, values, context=None):
    server, frames = layout
    values = iter(values)
    profile = getattr(context, "gap_profile", None)
    yield from number(gap_bin(gap, profile) if profile else min(MAX_GAP, max(0, gap)), 3)
    yield int(server)
    yield len(frames)
    for frame in frames:
        if frame[0] == "S":
            yield 0
            continue
        _, tid, sq, cot, oa, ca, objects = frame
        fmt, quality, timed = FORM[tid]
        yield from (tid, cot, oa, sq)
        yield from number(ca, 2)
        yield len(objects)
        for index, (ioa, q, flags) in enumerate(objects):
            if index == 0 or not sq:
                yield from number(ioa, 3)
            if fmt == "B":
                yield next(values)
            elif fmt in ("h", "f"):
                value = next(values)
                anchor = context.anchor((server, ca, tid, ioa)) if context else 0
                scale = FLOAT_SCALE if fmt == "f" else 1
                signed = round(value * scale) - round(anchor * scale)
                yield int(signed < 0)
                yield from number(abs(signed), 3 if fmt == "f" else 2)
            if quality:
                yield q


def field_number(width, maximum=None):
    value = 0
    for i in reversed(range(width)):
        limit = 255 if maximum is None else min(255, (maximum - (value << (8 * (i + 1)))) >> (8 * i))
        value = value * 256 + (yield BYTE[:limit + 1])
    return value


def field_choices(values, width):
    value = 0
    options = tuple(sorted(set(values)))
    for i in reversed(range(width)):
        token = yield tuple(sorted({(choice >> (i * 8)) & 255 for choice in options}))
        options = tuple(choice for choice in options if ((choice >> (i * 8)) & 255) == token)
        value = (value << 8) + token
    return value


def select_record(context=None, station=None, guard_state=None, remaining=0, gi_time=None, gap_cap=2_000_000,
                  single_object=False, server_only=False, source_shapes=False, planned=None, support=None, gap_bounds=None, gap_override=None,
                  gap_histogram=None, value_mix=None):
    """Yield per-field syntactic domains and assemble the sampled fields."""
    if planned is not None:
        layout, planned_gap = planned.layout, min(gap_cap, max(0, planned.gap_us))
        forced = structure_tokens(layout, planned_gap, context)
        neural_gap = getattr(planned, "neural_gap", False)
        if neural_gap: forced[:3] = [None, None, None]
        grammar = select_record(context, station, guard_state, remaining, gi_time, gap_cap,
                                single_object, server_only, source_shapes, support=support, gap_bounds=gap_bounds if neural_gap else None, gap_override=None if neural_gap else planned_gap,
                                gap_histogram=getattr(planned,'gap_histogram',None) if neural_gap else None)
        domain = next(grammar)
        for fixed in forced:
            if fixed is not None and fixed not in domain:
                raise ValueError(f"Planned field {fixed} is outside grammar domain {domain}")
            token = yield (fixed,) if fixed is not None else domain
            try:
                domain = grammar.send(token)
            except StopIteration as done:
                result = done.value
                return result[0], result[1] if neural_gap else planned_gap, result[2], result[3]
        raise ValueError("Incomplete planned field sequence")
    gap_limit = min(gap_cap, gi_time[0]) if gi_time else gap_cap
    gap_lower = max(0, gap_bounds[0]) if gap_bounds else 0
    if gap_bounds:gap_limit = min(gap_limit, gap_bounds[1])
    if gap_lower > gap_limit:raise ValueError("Time support conflicts with explicit cap")
    profile = getattr(context, "gap_profile", None)
    if profile:
        yield (0,)
        yield (0,)
        choices = tuple(i for i in range(BINS) if profile[i] <= gap_limit and profile[i+1] >= gap_lower)
        if not choices:raise ValueError("No gap bin intersects training support")
        observed = {}
        if gap_histogram:
            observed = {i:[g for g in gap_histogram.get(i,()) if gap_lower<=g<=gap_limit] for i in choices}
            observed = {i:g for i,g in observed.items() if g}
        if observed:
            index = yield WeightedDomain(tuple(observed),[len(v) for v in observed.values()],mix=.85)
        else:
            index = yield choices
        lo=max(gap_lower,min(profile[index],gap_limit));hi=min(gap_limit,profile[index+1])
        gap=max(gap_lower,min(gap_limit,round(lo+(hi-lo)*getattr(context,"gap_jitter",.5))))
        if observed:
            pool=observed[index]
            gap=pool[min(len(pool)-1,int(getattr(context,"gap_jitter",.5)*len(pool)))]
    else:
        gap = yield from field_range(3, gap_lower, gap_limit)
    if gap_override is not None:gap=gap_override
    force_gi = bool(gi_time and gap + gi_time[1] >= gap_limit)
    if server_only:
        directions = (1,)
    else:
        directions = (0, 1) if station is None else tuple(
            d for d in (0, 1) if station.candidates(bool(d), guard_state, remaining, force_gi))
    server = bool((yield directions))
    count = yield (tuple(sorted(station.frame_counts[server])) if station is not None else tuple(range(1, 9)))
    frames, values, lags = [], [], []
    for _ in range(count):
        headers = station.candidates(server, guard_state, remaining, force_gi) if station else None
        if headers is not None:
            if not headers:
                raise ValueError("No station header can advance the transaction")
            tids = tuple(sorted({h[0] for h in headers}))
        else:
            tids = (0, *TYPES) if server else (0, 100, 103)
        if server_only:
            tids = tuple(t for t in tids if t != 0)
        tid = yield tids
        if tid == 0:
            frames.append(("S",))
            continue
        fmt, quality, timed = FORM[tid]
        if headers is not None:
            headers = [h for h in headers if h[0] == tid]
            causes = tuple(sorted({h[1] for h in headers}))
        elif tid == 100:
            causes = (7, 10) if server else (6,)
        elif tid == 103:
            causes = (7,) if server else (6,)
        elif tid in (9, 13):
            causes = (20,)
        elif tid == 1:
            causes = (3, 20)
        else:
            causes = (3,)
        cot = yield causes
        oa = yield (tuple(sorted({h[2] for h in headers if h[1] == cot})) if headers else BYTE)
        if source_shapes and station:
            eligible_ca = {h[3] for h in headers if h[1:3] == (cot, oa)}
            sq_options = tuple(sorted({key[-1] for key in station.object_counts
                                       if key[:4] == (server, tid, cot, oa) and key[4] in eligible_ca}))
        else:
            sq_options = (0,) if tid in (100, 103) else (0, 1)
        sq = yield sq_options
        if headers:
            ca = yield from field_choices((h[3] for h in headers if h[1:3] == (cot, oa)
                                          and (not source_shapes or (server, tid, cot, oa, h[3], sq) in station.object_counts)), 2)
        else:
            ca = yield from field_number(2)
        header = server, tid, cot, oa, ca
        consecutive = station.consecutive[header] if station else None
        if guard_state is not None and (tid in (100, 103) or cot == 20):
            guard_state = advance(guard_state, [header])
            force_gi = False
        element = (struct.calcsize(fmt) if fmt else 0) + quality + 7 * timed
        limit = (243 - 3) // element if sq else 243 // (3 + element)
        if consecutive and sq:
            limit = min(limit, max(consecutive.values()))
        if single_object and tid not in (100, 103):
            n = yield (1,)
        else:
            options = (1,) if tid in (100, 103) else tuple(range(1, min(127, limit) + 1))
            if source_shapes and station:
                options = tuple(n for n in options if n in station.object_counts[(*header, sq)])
            n = yield options
        objects = []
        current_values = {}
        for index in range(n):
            if tid in (100, 103):
                ioa = yield from field_number(3, 0)
            elif index == 0 or not sq:
                if consecutive:
                    ioa = yield from field_choices((addr for addr, length in consecutive.items()
                                                     if (not sq or length >= n)
                                                     and (not source_shapes or sq or (*header, sq) in station.duplicate_ioas
                                                          or addr not in {o[0] for o in objects})), 3)
                else:
                    ioa = yield from field_number(3, 0xffffff - (n - 1 if sq else 0))
            else:
                ioa += 1
            key = (server, ca, tid, ioa)
            process=getattr(context,"normal_process",None)
            local=process.numeric_prior(key,context,cot) if process is not None else None
            candidate_weights=local or (support.weights(key,context,current_values,gap) if support else None)
            candidates = tuple(candidate_weights) if candidate_weights else None
            if fmt == "B":
                choices = {1: (0, 1, 16, 17, 32, 33, 64, 65, 128, 129), 30: (0, 1, 128, 129), 100: (20,)}
                allowed = tuple(v for v in choices[tid] if candidates is None or v in candidates)
                if not allowed:raise ValueError("No supported discrete field value")
                values.append((yield WeightedDomain(allowed,[candidate_weights.get(v,0) for v in allowed]) if candidate_weights else allowed))
            elif fmt in ("h", "f"):
                scale = FLOAT_SCALE if fmt == "f" else 1
                anchor = round((context.anchor(key) if context else 0) * scale)
                if candidates:
                    candidates=tuple(v for v in candidates if abs(v-anchor) <= (0xffff if fmt=='h' else 0xffffff) and (fmt!='h' or -32768<=v<=32767))
                    if not candidates:raise ValueError("Numeric support outside codec range")
                    signs=tuple(sorted({int(v<anchor) for v in candidates}))
                    mix=.85 if local else (value_mix if value_mix is not None else .5)
                    negative=yield WeightedDomain(signs,[sum(candidate_weights[v] for v in candidates if int(v<anchor)==sign) for sign in signs],mix=mix)
                    offsets={abs(v-anchor):candidate_weights[v] for v in candidates if int(v<anchor)==negative}
                    magnitude=yield from weighted_field_choices(offsets,2 if fmt=='h' else 3,mix=mix)
                else:
                    negative = yield (0, 1)
                    if fmt == "h":limit = (32768 + anchor) if negative else (32767 - anchor)
                    else:limit = min(0xffffff, 0xffffff + (anchor if negative else -anchor))
                    magnitude = yield from field_number(2 if fmt == "h" else 3, limit)
                value = anchor + (-magnitude if negative else magnitude)
                values.append(value if fmt == "h" else value / scale)
            if fmt in ("h","f"):
                current_values[physical_key(key)]=round(values[-1]*(FLOAT_SCALE if fmt=="f" else 1))
            if quality:
                allowed=tuple(q for q in BYTE if not q & 0x0e)
                if support and key in support.quality:allowed=tuple(q for q in allowed if q in support.quality[key])
                q=yield WeightedDomain(allowed,[support.quality_counts[key][v] for v in allowed]) if support and key in support.quality_counts else allowed
            else:q=0
            objects.append((ioa, q, (0, 0, 0, 0, 0) if timed else ()))
            if timed:
                lags.append(0)
        frames.append(("I", tid, sq, cot, oa, ca, tuple(objects)))
    return (server, tuple(frames)), gap, values, lags


def runs(layouts, group, representation="legacy", scene=0):
    types = set()
    result = []
    scene_token = SCENE_NORMAL + (scene & 1)
    for _, endpoint, rows in group:
        context = EventContext(representation)
        tokens = array("H", [scene_token, STATION + endpoint[-1]])
        boundaries = [2]
        for row in rows:
            if row is None or not usable(layouts[row[0]]):
                if len(boundaries) > 1:
                    result.append((tokens, boundaries))
                tokens = array("H", [scene_token, STATION + endpoint[-1]])
                boundaries = [2]
                context = EventContext(representation)
                continue
            code, gap, values, clocks = row
            layout = layouts[code]
            types.update(f[1] for f in layout[1] if f[0] == "I")
            tokens.append(START)
            tokens.extend(context.prefix())
            tokens.extend(encode(layout, gap, values, context))
            context.ingest(layout, gap, values, clocks)
            boundaries.append(len(tokens))
        if len(boundaries) > 1:
            result.append((tokens, boundaries))
    return result, types


def structure_tokens(layout, gap, context=None):
    """Fixed structural positions, with neural value/quality positions left open."""
    profile = getattr(context, "gap_profile", None)
    result = list(number(gap_bin(gap, profile) if profile else gap, 3))
    server, frames = layout
    result.extend([int(server), len(frames)])
    for f in frames:
        if f[0] == "S":
            result.append(0)
            continue
        _, tid, sq, cot, oa, ca, objects = f
        result.extend([tid, cot, oa, sq, *number(ca, 2), len(objects)])
        fmt, quality, _ = FORM[tid]
        for i, (ioa, _, _) in enumerate(objects):
            if i == 0 or not sq:
                result.extend(number(ioa, 3))
            if fmt == "B": result.append(None)
            elif fmt in ("h", "f"): result.extend([None] * (3 if fmt == "h" else 4))
            if quality: result.append(None)
    return result


def field_range(width,lower,upper):
    """Integer interval domains without enumerating every candidate value."""
    value=0
    for i in reversed(range(width)):
        stride=256**i;base=value*256*stride
        lo=max(0,(lower-base)//stride);hi=min(255,(upper-base)//stride)
        value=value*256+(yield tuple(range(lo,hi+1)))
    return value


class WeightedDomain(tuple):
    """Same legal token IDs with a train-only conditional frequency prior."""
    def __new__(cls,values,weights,mix=.5):
        obj=super().__new__(cls,values)
        obj.mix=mix
        total=sum(weights)
        if total<=0:raise ValueError("Empty empirical probability mass")
        obj.prior=tuple(w/total for w in weights)
        return obj


def weighted_field_choices(counts,width,mix=.5):
    options=dict(counts);value=0
    for i in reversed(range(width)):
        histogram=Counter()
        for choice,count in options.items():histogram[(choice>>(i*8))&255]+=count
        domain=tuple(sorted(histogram));token=yield WeightedDomain(domain,[histogram[t] for t in domain],mix=mix)
        options={choice:n for choice,n in options.items() if (choice>>(i*8))&255==token}
        value=(value<<8)+token
    return value
