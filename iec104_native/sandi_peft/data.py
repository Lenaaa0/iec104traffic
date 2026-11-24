"""Structured event representation shared by training and rollout."""
import gzip
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from iec104_native.sandi2.codec import FORM, points
from iec104_native.sandi2.learn import OUT as BASELINE

OUT = BASELINE.with_name("sandi_peft")
CONTEXT = 64
ANALOG = (9, 13, 34, 36)
VALUE_MID = 96
VALUE_BINS = 2 * VALUE_MID + 1
GAP_BINS = 128
DESCRIPTORS = (0, 1, 128, 129, 20)
MEASUREMENT_INPUTS = 17
TRANSACTION_INPUTS = 8


def value_bin(value):
    return max(0, min(VALUE_BINS - 1, round(math.asinh(value) * 12) + VALUE_MID))


def gap_bin(us):
    return min(GAP_BINS - 1, round(math.log1p(max(0, us) / 20) * 10))


def values_in(layout):
    return tuple(key for key in points(layout) if FORM[key[2]][0])


def read():
    with gzip.open(BASELINE / "sandi2.data.gz", "rb") as stream:
        return pickle.load(stream)


def usable(layout):
    return bool(layout[1]) and all(frame[0] != "U" for frame in layout[1])


class Schema:
    def __init__(self, layouts, train):
        self.numeric_width = MEASUREMENT_INPUTS + TRANSACTION_INPUTS
        self.layouts = [None]
        self.keys = [None]
        self.servers = [0]
        counts = Counter()
        levels = defaultdict(list)
        changes = defaultdict(list)
        self.allowed = defaultdict(set)
        self.endpoints = []
        self.types = Counter()
        for _, endpoint, rows in train:
            server = endpoint[-1]
            self.endpoints.append(endpoint)
            if server not in self.servers:
                self.servers.append(server)
            memory = {}
            for index, row in enumerate(rows):
                if row is None or not usable(layouts[row[0]]):
                    memory.clear()
                    continue
                layout = layouts[row[0]]
                counts[layout] += 1
                self.allowed[server].add(layout)
                self.types.update(f[1] for f in layout[1] if f[0] == "I")
                for key, value in zip(values_in(layout), row[2]):
                    levels[key].append(value)
                    previous = memory.get(key)
                    if previous and 0 < index - previous[0] <= CONTEXT and key[2] in ANALOG:
                        delta = abs(value - previous[1])
                        if delta:
                            changes[key].append(delta)
                    memory[key] = (index, value)
        self.layouts += [layout for layout, _ in counts.most_common()]
        self.keys += list(levels)
        self.layout_ids = {layout: i for i, layout in enumerate(self.layouts)}
        self.point_ids = {key: i for i, key in enumerate(self.keys)}
        self.allowed = {s: sorted(self.layout_ids[x] for x in allow) for s, allow in self.allowed.items()}
        self.norms = {}
        self.point_types = [0] + [key[2] for key in self.keys[1:]]
        for key, vals in levels.items():
            lo, center, hi = np.quantile(vals, [.05, .5, .95]).tolist()
            floor = 1.0 if FORM[key[2]][0] == "h" else .01
            scale = max(floor, (hi - lo) / 3)
            delta = float(np.quantile(changes[key], .5)) if changes[key] else scale
            self.norms[key] = (center, scale, max(floor, delta), min(vals), max(vals))

    def norm(self, key):
        return self.norms.get(key, (0, 1, 1, -32768, 32767))

    def encode(self, key, value, previous):
        if key[2] not in ANALOG:
            return DESCRIPTORS.index(value)
        center, scale, delta, _, _ = self.norm(key)
        return value_bin((value - center) / scale if previous is None else (value - previous) / delta)

    def decode(self, key, token, previous):
        if key[2] not in ANALOG:
            return DESCRIPTORS[token]
        center, scale, delta, lo, hi = self.norm(key)
        offset = math.sinh((token - VALUE_MID) / 12)
        val = center + scale * offset if previous is None else previous + delta * offset
        val = min(hi, max(lo, val))
        return round(val) if FORM[key[2]][0] == "h" else val


class History:
    def __init__(self, schema):
        self.schema = schema
        self.previous = {}
        self.index = 0
        self.time_us = 0
        self.gi = None
        self.clock = None

    def points(self, keys):
        features, previous = [], []
        for pos, key in enumerate(keys):
            last = self.previous.get(key)
            center, scale, _, _, _ = self.schema.norm(key)
            repeated = last is not None and self.index - last[0] <= CONTEXT
            value = last[2] if repeated else None
            analog = key[2] in ANALOG
            features.append((pos / 32, float(repeated),
                             max(-8, min(8, (value - center) / scale)) if repeated else 0,
                             math.log1p(self.index - last[0]) / 4 if repeated else 0,
                             math.log1p(self.time_us - last[1]) / 12 if repeated else 0,
                             float(repeated and analog)))
            previous.append(value if analog else None)
        return features, previous

    def ingest(self, layout, gap, values, keys=None):
        if keys is None:
            keys = values_in(layout)
        self.time_us += max(0, gap)
        summary = np.zeros(getattr(self.schema, "numeric_width", MEASUREMENT_INPUTS), dtype=np.float32)
        summary[0] = gap_bin(gap) / 128
        for i, (key, val) in enumerate(zip(keys, values)):
            center, scale, _, _, _ = self.schema.norm(key)
            normalized = max(-8, min(8, (val - center) / scale)) if key[2] in ANALOG else val / 128
            if i < 8:
                summary[1 + i] = normalized
            summary[9 + i % 8] += normalized
            self.previous[key] = (self.index, self.time_us, val)
        summary[9:MEASUREMENT_INPUTS] /= max(1, math.ceil(len(values) / 8))
        if len(summary) > MEASUREMENT_INPUTS:
            self.update_transactions(layout, summary[MEASUREMENT_INPUTS:])
        self.index += 1
        return summary

    def update_transactions(self, layout, features):
        server, frames = layout
        for frame in frames:
            if frame[0] != "I":
                continue
            tid, cause, address = frame[1], frame[3] & 63, (frame[4], frame[5])
            if tid == 100 and not server and cause == 6:
                self.gi = [address, 1, self.time_us, 0, self.time_us]
            elif tid == 100 and server and self.gi and address == self.gi[0]:
                if cause == 7:
                    self.gi[1] = 2
                elif cause == 10:
                    self.gi = None
            elif server and cause == 20 and self.gi and address[1] == self.gi[0][1]:
                self.gi[1] = 3
                self.gi[3] += 1
                self.gi[4] = self.time_us
            elif tid == 103:
                if not server and cause == 6:
                    self.clock = (address, self.time_us)
                elif server and cause == 7 and self.clock and address == self.clock[0]:
                    self.clock = None
        if self.gi:
            _, phase, start, count, last = self.gi
            features[:6] = (phase == 1, phase == 2, phase == 3,
                            math.log1p(self.time_us - start) / 12,
                            math.log1p(count) / 4,
                            math.log1p(self.time_us - last) / 12)
        if self.clock:
            features[6:] = (1, math.log1p(self.time_us - self.clock[1]) / 12)


def sequences(schema, layouts, group):
    cached_keys = [values_in(layout) for layout in layouts]
    cached_ids = [schema.layout_ids.get(layout, 0) for layout in layouts]
    valid = [usable(layout) for layout in layouts]
    result = []
    for stream, endpoint, rows in group:
        station = schema.servers.index(endpoint[-1]) if endpoint[-1] in schema.servers else 0
        history = History(schema)
        current = []
        for row in rows:
            if row is None or not valid[row[0]]:
                if current:
                    result.append((stream, station, current))
                history = History(schema)
                current = []
                continue
            code, gap, values, _ = row
            keys = cached_keys[code]
            features, previous = history.points(keys)
            targets = [schema.encode(k, value, old) for k, value, old in zip(keys, values, previous)]
            summary = history.ingest(layouts[code], gap, values, keys)
            current.append((cached_ids[code], gap_bin(gap), summary,
                            [schema.point_ids.get(k, 0) for k in keys], features, targets, row))
        if current:
            result.append((stream, station, current))
    return result


def windows(data, stride):
    return [(station, run, start, min(start + stride, len(run)))
            for _, station, run in data for start in range(0, len(run), stride)]


def batch(windows, device):
    size, width = len(windows), max(end - start for _, _, start, end in windows)
    codes = np.zeros((size, width), np.int64)
    summary = np.zeros((size, width, len(windows[0][1][0][2])), np.float32)
    stations = np.zeros(size, np.int64)
    layouts = np.full((size, width), -100, np.int64)
    gaps = np.full_like(layouts, -100)
    positions, points, features, values = [], [], [], []
    for i, (station, run, start, end) in enumerate(windows):
        stations[i] = station
        for col, idx in enumerate(range(start, end)):
            if idx:
                codes[i, col] = run[idx - 1][0]
                summary[i, col] = run[idx - 1][2]
            code, gap, _, ids, attrs, targets, _ = run[idx]
            layouts[i, col] = code or -100
            if idx:
                gaps[i, col] = gap
            positions.extend([i * width + col] * len(ids))
            points.extend(ids)
            features.extend(attrs)
            values.extend(targets)
    def put(x, dtype=None):
        return torch.as_tensor(x, dtype=dtype, device=device)

    return (put(codes), put(summary), put(stations), put(layouts), put(gaps),
            put(positions, torch.long), put(points, torch.long),
            put(features, torch.float32).reshape(-1, 6), put(values, torch.long))
