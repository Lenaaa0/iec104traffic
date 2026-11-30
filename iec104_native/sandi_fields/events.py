"""Encode each protocol field separately into a small numeric vocabulary."""
import struct
from array import array

from iec104_native.sandi2.codec import FORM
from iec104_native.sandi_peft.data import read, usable
from iec104_native.sandi_peft.generate import advance
from .context import EventContext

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
    yield from number(min(MAX_GAP, max(0, gap)), 3)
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
                  single_object=False, server_only=False):
    """Yield per-field syntactic domains and assemble the sampled fields."""
    gap_limit = min(gap_cap, gi_time[0]) if gi_time else gap_cap
    gap = yield from field_number(3, gap_limit)
    force_gi = bool(gi_time and gap + gi_time[1] >= gap_limit)
    if server_only:
        directions = (1,)
    else:
        directions = (0, 1) if station is None else tuple(
            d for d in (0, 1) if station.candidates(bool(d), guard_state, remaining, force_gi))
    server = bool((yield directions))
    count = yield tuple(range(1, 9))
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
        sq = yield ((0,) if tid in (100, 103) else (0, 1))
        if headers:
            ca = yield from field_choices((h[3] for h in headers if h[1:3] == (cot, oa)), 2)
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
            n = yield ((1,) if tid in (100, 103) else tuple(range(1, min(127, limit) + 1)))
        objects = []
        for index in range(n):
            if tid in (100, 103):
                ioa = yield from field_number(3, 0)
            elif index == 0 or not sq:
                if consecutive:
                    ioa = yield from field_choices((addr for addr, length in consecutive.items()
                                                     if not sq or length >= n), 3)
                else:
                    ioa = yield from field_number(3, 0xffffff - (n - 1 if sq else 0))
            else:
                ioa += 1
            if fmt == "B":
                choices = {1: (0, 1, 16, 17, 32, 33, 64, 65, 128, 129), 30: (0, 1, 128, 129), 100: (20,)}
                values.append((yield choices[tid]))
            elif fmt in ("h", "f"):
                negative = yield (0, 1)
                scale = FLOAT_SCALE if fmt == "f" else 1
                anchor = round((context.anchor((server, ca, tid, ioa)) if context else 0) * scale)
                if fmt == "h":
                    limit = (32768 + anchor) if negative else (32767 - anchor)
                else:
                    limit = min(0xffffff, 0xffffff + (anchor if negative else -anchor))
                magnitude = yield from field_number(2 if fmt == "h" else 3, limit)
                value = anchor + (-magnitude if negative else magnitude)
                values.append(value if fmt == "h" else value / scale)
            q = (yield tuple(q for q in BYTE if not q & 0x0e)) if quality else 0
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
