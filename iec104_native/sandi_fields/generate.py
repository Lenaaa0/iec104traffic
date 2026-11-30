"""Sample normal SANDI events field by field, then write an offline capture."""
import argparse
import gc
import json
import math
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path

import torch
import numpy as np

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.packet_instruction import PacketRequest, checked_request
from iec104_native.sandi2.codec import FORM, points
from iec104_native.sandi2.generate import assemble_events, write
from iec104_native.sandi2.fields import entries
from iec104_native.sandi_peft.generate import IDLE, advance, interactions
from iec104_native.sandi_peft.wire import summary as wire_summary
from .context import EventContext
from .events import CONTEXT, SCENE_NORMAL, START, STATION, encode, read, select_record, usable
from .model import MODEL_PATH, OUT, load
from .station import StationPoints


def structure(layout):
    return layout[0], tuple(f if f[0] == "S" else (*f[:-1], tuple((a, q) for a, q, _ in f[-1]))
                            for f in layout[1])


def readable(event):
    layout, gap, values, clocks = event
    source, frames = layout
    objects = iter(entries(layout, values, clocks))
    decoded = []
    for frame in frames:
        if frame[0] == "S":
            decoded.append({"frame": "S"})
            continue
        _, tid, sq, cot, oa, ca, info = frame
        points = []
        for _, quality, _ in info:
            key, value, _ = next(objects)
            points.append({"ioa": key[-1], "value": value, "quality": quality})
        decoded.append(dict(frame="I", type_id=tid, cot=cot, originator=oa, common_address=ca, sq=sq,
                            objects=points))
    return dict(gap_us=gap, direction="station_to_master" if source else "master_to_station", apdus=decoded)


class Generator:
    def __init__(self, model, temperature=0.75, constraints=None, prefix=(), data=None, gap_cap=None,
                 single_object=False, scene=0, server_only=False):
        self.model = model
        self.temperature = temperature
        self.constraints = constraints or ("raw" if model.representation == "legacy" else "transactions")
        if self.constraints == "timed" and model.representation == "legacy":
            raise ValueError("The timing mode requires transaction-context weights")
        self.prefix = prefix
        self.gap_cap = gap_cap
        self.single_object = single_object
        self.scene = scene
        self.server_only = server_only
        layouts, groups, _ = read() if data is None else data
        self.fields = {"endpoints": [endpoint for _, endpoint, _ in groups[0]]}
        self.known = {}
        self.known_points = {}
        self.stations = {}
        seen = set()
        for _, endpoint, rows in groups[0]:
            station = endpoint[-1]
            known = self.known.setdefault(station, set())
            points = self.known_points.setdefault(station, set())
            catalog = self.stations.setdefault(station, StationPoints())
            for row in rows:
                if row is None:
                    continue
                layout = layouts[row[0]]
                signature = station, row[0]
                if signature not in seen and usable(layout):
                    seen.add(signature)
                    known.add(structure(layout))
                    points.update(k for k, _, _ in entries(layout, row[2], row[3]))
                    catalog.observe(layout)
        for catalog in self.stations.values():
            catalog.finish()
        self.deadlines = training_deadlines(layouts, groups[0]) if self.constraints == "timed" else {}

    @staticmethod
    @lru_cache(maxsize=768)
    def indices(choices):
        return torch.tensor(choices, device="cuda")

    @torch.inference_mode()
    def sequence(self, length, rng, station):
        state = Counter()
        history = deque()
        history_size = 0
        cache = None
        position = 0
        context = EventContext(self.model.representation)
        catalog = self.stations[station] if self.constraints != "raw" else None
        transaction = IDLE if self.constraints in ("transactions", "timed") else None
        clock = {}
        events, traces = [], []
        for layout, gap, values in self.prefix:
            record = [START, *context.prefix(), *encode(layout, gap, values, context)]
            clocks = [0 for key in points(layout) if FORM[key[2]][2]]
            history.append(record)
            history_size += len(record)
            context.ingest(layout, gap, values, clocks)
        while history and history_size > CONTEXT * 3 // 4:
            history_size -= len(history.popleft())
        time_origin = context.transactions.time_us
        for i in range(length):
            prefix = [START, *context.prefix()]
            if cache is None or position >= CONTEXT:
                if position >= CONTEXT:
                    while history and history_size > CONTEXT * 3 // 4:
                        history_size -= len(history.popleft())
                cache, position = None, 0
                scene_tokens = [SCENE_NORMAL + self.scene] if getattr(self.model, "scene_conditioned", False) else []
                pending = [*scene_tokens, STATION + station, *(t for record in history for t in record), *prefix]
            else:
                pending.extend(prefix)
            record = prefix.copy()
            timing = None
            if station in self.deadlines and transaction[1]:
                deadline = self.deadlines[station]
                elapsed = context.transactions.time_us - context.transactions.gi[2]
                timing = (max(0, deadline - elapsed), (5 - transaction[1]) * max(1, deadline // 8))
            grammar = select_record(context, catalog, transaction, length - i - 1, timing,
                                    self.gap_cap if self.gap_cap is not None else 2_000_000,
                                    self.single_object, self.server_only)
            domain = next(grammar)
            while True:
                if len(domain) == 1:
                    token = domain[0]
                    state["fixed_tokens"] += 1
                else:
                    x = torch.tensor([pending], device="cuda")
                    pos = torch.arange(position, position + len(pending), device="cuda").unsqueeze(0)
                    logits, cache = self.model(x, cache, pos, use_cache=True, last=True)
                    position += len(pending)
                    pending = []
                    logits = logits[0, -1]
                    allowed = self.indices(domain)
                    choices = logits[allowed]
                    mask = logits.argmax() != allowed[choices.argmax()]
                    state["constrained_argmax"] += int(mask.item())
                    state["sampled_tokens"] += 1
                    weights = (choices / self.temperature).softmax(-1)
                    token = domain[torch.multinomial(weights, 1, generator=rng).item()]
                pending.append(token)
                record.append(token)
                try:
                    domain = grammar.send(token)
                except StopIteration as done:
                    event = done.value
                    break
            layout, gap, values, clocks = event
            if timing:
                state["gi_timing_slots"] += 1
                state["gi_timing_progress_required"] += int(gap + timing[1] >= timing[0])
            if transaction is not None:
                transaction = advance(transaction, interactions(layout))
                if transaction is None:
                    raise RuntimeError("Transaction grammar accepted an invalid continuation")
            if transaction is not None:
                when = (5000 + context.transactions.time_us - time_origin + gap) // 1000
                clocks = sync_clocks(layout, clocks, clock, when)
                event = (layout, gap, values, clocks)
            context.ingest(layout, gap, values, clocks)
            history.append(record)
            history_size += len(record)
            events.append(event)
            traces.append(dict(tokens=record, event=readable(event)))
            keys = [key for key, _, _ in entries(layout, values, clocks)]
            if any(f[0] == "I" for f in layout[1]):
                state["i_records"] += 1
                if structure(layout) not in self.known[station]:
                    state["novel_layouts"] += 1
                    state["novel_known_points"] += int(all(key in self.known_points[station] for key in keys))
            state["objects"] += len(keys)
            state["unknown_ioa"] += sum(key not in self.known_points[station] for key in keys)
        if transaction is not None and transaction != IDLE:
            raise RuntimeError("Transaction grammar left a pending request")
        return events, traces, dict(state, prefilled_records=len(self.prefix))

    def sequences(self, lengths, rng, endpoints):
        return [self.sequence(length, rng, endpoint[-1]) for length, endpoint in zip(lengths, endpoints)]

    def assemble(self, block, endpoint, base, rng):
        events, traces, stats = block
        packets, expected, summary = assemble_events(events, endpoint, base)
        return packets, expected, dict(summary, field_sampling=stats, model_events=traces,
                                       constraints=self.constraints, representation=self.model.representation)


def sync_clocks(layout, clocks, pending, when):
    """Encode the matching request time in a clock-synchronization confirmation."""
    lags = iter(clocks)
    result = []
    for frame in layout[1]:
        if frame[0] != "I" or not FORM[frame[1]][2]:
            continue
        offsets = [next(lags) for _ in frame[-1]]
        if frame[1] == 103:
            key = (frame[4], frame[5])
            if not layout[0] and frame[3] == 6:
                pending[key] = when
            else:
                offsets = [pending.pop(key) - when]
        result.extend(offsets)
    return result


def training_deadlines(layouts, train):
    """Use the training station's 99th percentile of completed GI durations."""
    sequences = defaultdict(list)
    for _, endpoint, rows in train:
        sequence = []
        for row in rows:
            if row is not None and usable(layouts[row[0]]):
                code, gap, values, clocks = row
                sequence.append((layouts[code], gap, values, clocks))
            elif sequence:
                sequences[endpoint[-1]].append(sequence)
                sequence = []
        if sequence:
            sequences[endpoint[-1]].append(sequence)
    deadlines = {}
    for station, runs in sequences.items():
        intervals = [row["duration_ms"] for row in wire_summary(runs)["completed_gi"]]
        if intervals:
            deadlines[station] = max(1, round(1000 * np.quantile(intervals, .99)))
    return deadlines


def generate(args):
    if args.instruction is None:
        request = PacketRequest(args.sessions if args.sessions is not None else 1,
                                args.packets if args.packets is not None else 500, "total")
    else:
        if args.sessions is not None or args.packets is not None:
            raise ValueError("Specify counts either in the instruction or as numerical options")
        reader = ChatGLM2Backend(str(args.model_path), str(args.instruction_peft), device="cuda",
                                 dtype="float16", max_new_tokens=64)
        request, _ = checked_request(args.instruction, reader)
        reader.unload()
        del reader
        gc.collect()
        torch.cuda.empty_cache()
    model = load(args.adapter, args.model_path)
    result = write(Generator(model, args.temperature, args.constraints), request.budgets(), args.seed, args.out,
                   args.out.with_suffix(".report.json"), "field-peft", args.instruction, args.station)
    print(json.dumps(dict(capture=str(args.out), budgets=result["budgets"],
                          stats=[s["field_sampling"] for s in result["stats"]])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "normal-500.pcap")
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--instruction-peft", type=Path, default=OUT.parent / "instruction_v1/instruction_peft")
    parser.add_argument("--instruction")
    parser.add_argument("--sessions", type=int)
    parser.add_argument("--packets", type=int)
    parser.add_argument("--station", type=int)
    parser.add_argument("--seed", type=int, default=927)
    parser.add_argument("--temperature", type=float, default=.75)
    parser.add_argument("--constraints", choices=("raw", "points", "transactions", "timed"))
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be positive")
    generate(args)
