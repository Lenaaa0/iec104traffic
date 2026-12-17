"""Read normal SANDI event groups into target-channel trajectory chunks.

Only source rows are read.  The existing normal/flood/scene files are not
modified.  Times are milliseconds relative to the first IEC-104 I frame in
the flow, matching the pcap-side convention used by the tamper encoder.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
import math
import pickle
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from iec104_native.sandi2.codec import FORM
from iec104_native.sandi_peft.data import usable

ROOT = Path(__file__).resolve().parents[2]
NORMAL_DATA = ROOT / "iec104_native/output/sandi2/sandi2.data.gz"
ANALOG_TYPES = (9, 13, 34, 36)
CHUNK_SIZE = 24


@dataclass(frozen=True)
class ChannelChunk:
    source_group: int
    flow_id: str
    station: int
    type_id: int
    ca: int
    ioa: int
    flow_duration_ms: int
    samples: tuple[tuple[int, float | int], ...]

    @property
    def target(self) -> tuple[int, int, int]:
        return self.ca, self.type_id, self.ioa


def read_normal(path: Path = NORMAL_DATA):
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def _iter_occurrences(layouts, rows):
    """Yield (first_i_us, [(t_us, key, value), ...]) for one flow.

    The time origin is the first row containing an I frame, not the first
    packet or the first U/S frame.  This is the origin used by the pcap-side
    parser and the instruction corpus.
    """
    t_us = 0
    origin = None
    occurrences: list[tuple[int, tuple[bool, int, int, int], float | int]] = []
    last_t_us = 0
    for row in rows:
        if row is None:
            continue
        gap = max(0, int(row[1]))
        t_us += gap
        last_t_us = max(last_t_us, t_us)
        layout = layouts[row[0]]
        if origin is None and any(frame[0] == "I" for frame in layout[1]):
            origin = t_us
        if origin is None or not usable(layout):
            continue
        value_iter = iter(row[2])
        server = bool(layout[0])
        for frame in layout[1]:
            if frame[0] != "I":
                continue
            _, type_id, sq, cot, oa, ca, objects = frame
            fmt, quality, timed = FORM[type_id]
            for ioa, q, flags in objects:
                if not fmt:
                    continue
                value = next(value_iter)
                if not (server and type_id in ANALOG_TYPES and q == 0 and value is not None):
                    continue
                if not math.isfinite(float(value)):
                    continue
                occurrences.append((t_us, (server, ca, type_id, ioa), value))
    if origin is None:
        return None, []
    relative = [(t_us - origin, key, value) for t_us, key, value in occurrences]
    duration_ms = max(0, round((last_t_us - origin) / 1000))
    return duration_ms, relative


def chunks_for_group(layouts, group, group_index: int, chunk_size: int = CHUNK_SIZE) -> list[ChannelChunk]:
    """Return all target-channel chunks in the group, preserving flow boundaries."""
    result: list[ChannelChunk] = []
    for flow_index, (_, endpoint, rows) in enumerate(group):
        duration_ms, occurrences = _iter_occurrences(layouts, rows)
        if duration_ms is None or not occurrences:
            continue
        by_key = defaultdict(list)
        for t_us, key, value in occurrences:
            # Server flag is already filtered to True in _iter_occurrences.
            by_key[key[1:]].append((t_us, value))
        station = int(endpoint[-1])
        flow_id = f"g{group_index}_f{flow_index:03d}"
        for (ca, type_id, ioa), items in sorted(by_key.items()):
            for start in range(0, len(items), chunk_size):
                part = items[start:start + chunk_size]
                if not part:
                    continue
                samples = tuple((round(t_us / 1000), value) for t_us, value in part)
                result.append(ChannelChunk(source_group=group_index, flow_id=flow_id,
                                           station=station, type_id=type_id, ca=ca, ioa=ioa,
                                           flow_duration_ms=duration_ms, samples=samples))
    return result


def chunks_for_split(group_index: int, chunk_size: int = CHUNK_SIZE):
    layouts, groups, _ = read_normal()
    return chunks_for_group(layouts, groups[group_index], group_index, chunk_size)


def summarize(chunks: Sequence[ChannelChunk]) -> dict:
    samples_by_type = defaultdict(int)
    chunks_by_type = defaultdict(int)
    for chunk in chunks:
        chunks_by_type[chunk.type_id] += 1
        samples_by_type[chunk.type_id] += len(chunk.samples)
    durations = [chunk.samples[-1][0] - chunk.samples[0][0] for chunk in chunks]
    lengths = [len(chunk.samples) for chunk in chunks]
    return {
        "chunks": len(chunks),
        "chunks_by_type": dict(sorted(chunks_by_type.items())),
        "samples_by_type": dict(sorted(samples_by_type.items())),
        "samples": sum(samples_by_type.values()),
        "chunk_lengths": {"min": min(lengths) if lengths else 0,
                          "max": max(lengths) if lengths else 0,
                          "mean": round(sum(lengths) / len(lengths), 3) if lengths else 0},
        "chunk_span_ms": {"p10": _quantile(durations, .1), "p50": _quantile(durations, .5),
                          "p90": _quantile(durations, .9), "max": max(durations) if durations else 0},
    }


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()
    summary = {}
    for group in args.groups:
        chunks = chunks_for_split(group, args.chunk_size)
        summary[f"group{group}"] = summarize(chunks)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
