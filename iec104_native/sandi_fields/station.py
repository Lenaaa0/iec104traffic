"""Field domains built from the training partition and optional transaction state."""
from collections import defaultdict

from iec104_native.sandi_peft.generate import advance

SUPERVISORY = (0, 0, 0, 0)


class StationPoints:
    def __init__(self):
        self.points = defaultdict(set)
        self.consecutive = {}
        self.interrogations = set()
        self.clocks = set()
        self.max_frames = 1
        self.frame_counts = defaultdict(set)
        self.supervisory_directions = set()
        self.object_counts = defaultdict(set)
        self.duplicate_ioas = set()

    def observe(self, layout):
        direction, frames = layout
        self.max_frames = max(self.max_frames, len(frames))
        self.frame_counts[direction].add(len(frames))
        for frame in frames:
            if frame[0] == "S":
                self.supervisory_directions.add(direction)
            if frame[0] == "I":
                _, tid, sq, cot, oa, ca, objects = frame
                shape = direction, tid, cot, oa, ca, sq
                self.object_counts[shape].add(len(objects))
                if len({o[0] for o in objects}) != len(objects):
                    self.duplicate_ioas.add(shape)
                self.points[direction, tid, cot, oa, ca].update(ioa for ioa, _, _ in objects)

    def finish(self):
        for header, addresses in self.points.items():
            lengths = {}
            for address in sorted(addresses, reverse=True):
                lengths[address] = 1 + lengths.get(address + 1, 0)
            self.consecutive[header] = lengths
        for direction, tid, cot, oa, ca in self.points:
            if direction or cot != 6:
                continue
            if tid == 100 and (True, 100, 7, oa, ca) in self.points and (True, 100, 10, oa, ca) in self.points:
                if any(src and cause == 20 and address == ca for src, _, cause, _, address in self.points):
                    self.interrogations.add((oa, ca))
            if tid == 103 and (True, 103, 7, oa, ca) in self.points:
                self.clocks.add((oa, ca))

    def candidates(self, direction, guard_state, remaining, force_gi=False):
        if guard_state is None:
            return (*((SUPERVISORY,) if direction in self.supervisory_directions else ()),
                    *(h[1:] for h in self.points if h[0] == direction))
        candidates = []
        if direction in self.supervisory_directions and not force_gi and required(guard_state) <= remaining:
            candidates.append(SUPERVISORY)
        for server, tid, cot, oa, ca in self.points:
            if server != direction:
                continue
            if not server and cot == 6:
                eligible = self.interrogations if tid == 100 else self.clocks
                if (oa, ca) not in eligible:
                    continue
            if tid in (100, 103) or cot == 20:
                state = advance(guard_state, [(server, tid, cot, oa, ca)])
            else:
                state = guard_state
            if force_gi and (state is None or state[1] == guard_state[1]):
                continue
            if state is not None and required(state) <= remaining:
                candidates.append((tid, cot, oa, ca))
        return tuple(candidates)


def required(state):
    _, phase, clock = state
    return (4 - phase if phase else 0) + int(clock is not None)
