"""Continue from generated history and encode the resulting offline events."""
import gc
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

from iec104_generation.trafficllm_backend import ChatGLM2Backend
from iec104_native.packet_instruction import PacketRequest, checked_request
from iec104_native.sandi2.codec import FORM
from iec104_native.sandi2.generate import assemble_events, write
from .data import ANALOG, CONTEXT, MEASUREMENT_INPUTS, OUT, History, values_in
from .model import load


def interactions(layout):
    server, frames = layout
    return tuple((server, f[1], f[3] & 63, f[4], f[5]) for f in frames
                 if f[0] == "I" and (f[1] in (100, 103) or f[3] & 63 == 20))


def advance(state, actions):
    """Check SANDI general interrogation and clock synchronization causality."""
    gi, stage, clock = state
    for server, tid, cause, oa, ca in actions:
        address = (oa, ca)
        if tid == 100:
            if not server and cause == 6 and gi is None:
                gi, stage = address, 1
            elif server and cause == 7 and gi == address and stage == 1:
                stage = 2
            elif server and cause == 10 and gi == address and stage == 3:
                gi, stage = None, 0
            else:
                return None
        elif tid == 103:
            if not server and cause == 6 and clock is None:
                clock = address
            elif server and cause == 7 and clock == address:
                clock = None
            else:
                return None
        elif server and cause == 20 and stage >= 2 and ca == gi[1]:
            stage = 3
        else:
            return None
    return gi, stage, clock


IDLE = (None, 0, None)


class Generator:
    def __init__(self, model, schema, prefix=()):
        self.model = model
        self.schema = schema
        self.prefix = prefix
        self.fields = {"endpoints": schema.endpoints}
        self.actions = [()] + [interactions(layout) for layout in schema.layouts[1:]]
        self.keys = [()] + [values_in(layout) for layout in schema.layouts[1:]]
        self.mask = lru_cache(maxsize=512)(self.mask)

    def mask(self, station, state, left):
        indices = []
        for code in self.schema.allowed[station]:
            next_state = advance(state, self.actions[code])
            if next_state is None:
                continue
            _, stage, clock = next_state
            minimum = (4 - stage if stage else 0) + int(clock is not None)
            if minimum <= left:
                indices.append(code)
        allowed = torch.zeros(len(self.schema.layouts), device="cuda", dtype=torch.bool)
        allowed[indices] = True
        if not indices:
            raise ValueError("No legal continuation for the current SANDI session")
        return allowed

    @torch.inference_mode()
    def sequences(self, lengths, rng, endpoints):
        streams = []
        for length, ep in zip(lengths, endpoints):
            streams.append(self.sequence(length, rng, ep[-1]))
        return streams

    def sequence(self, length, rng, station):
        codes, numeric = [0], [[0] * getattr(self.schema, "numeric_width", MEASUREMENT_INPUTS)]
        state = IDLE
        history = History(self.schema)
        clock = {}
        events = []
        stats = Counter()
        for layout, gap, values in self.prefix:
            state = advance(state, interactions(layout))
            if state is None:
                raise ValueError("Prefilled diagnostic history contains an invalid transaction")
            codes.append(self.schema.layout_ids.get(layout, 0))
            numeric.append(history.ingest(layout, gap, values).tolist())
        if state != IDLE:
            raise ValueError("Prefilled diagnostic history must end with closed transactions")
        time_origin_us = history.time_us
        station_id = torch.tensor([self.schema.servers.index(station)], device="cuda")
        station_mask = torch.zeros(len(self.schema.layouts), device="cuda", dtype=torch.bool)
        station_mask[self.schema.allowed[station]] = True

        def sample(logits):
            return torch.multinomial(logits.softmax(-1), 1, generator=rng).squeeze(-1)

        for i in range(length):
            ids = torch.tensor([codes[-CONTEXT:]], device="cuda")
            inputs = torch.tensor([numeric[-CONTEXT:]], device="cuda", dtype=torch.float32)
            hidden, _ = self.model.hidden(ids, inputs, station_id)
            hidden = hidden[:, -1]
            logits = self.model.next_layout(hidden)[0].masked_fill(~station_mask, -torch.inf)
            valid = self.mask(station, state, min(4, length - i - 1))
            stats["probability_removed_sum"] += logits.softmax(-1).masked_fill(valid, 0).sum().item()
            stats["illegal_argmax"] += int(not valid[logits.argmax()].item())
            picked = sample(logits.masked_fill(~valid, -torch.inf)).view(1)
            code = picked.item()
            layout = self.schema.layouts[code]
            state = advance(state, self.actions[code])
            cond = self.model.conditioned(hidden, picked)
            gap = round(20 * math.expm1(sample(self.model.next_gap(cond)).item() / 10))
            keys = self.keys[code]
            values = []
            if keys:
                attrs, previous = history.points(keys)
                positions = torch.zeros(len(keys), device="cuda", dtype=torch.long)
                point_ids = torch.tensor([self.schema.point_ids[key] for key in keys], device="cuda")
                features = torch.tensor(attrs, dtype=torch.float32, device="cuda")
                value_logits = self.model.field_logits(cond, positions, point_ids, features)
                for j, key in enumerate(keys):
                    if key[2] not in ANALOG:
                        first, end = {1: (0, 2), 30: (0, 4), 100: (4, 5)}[key[2]]
                        value_logits[j, :first] = -torch.inf
                        value_logits[j, end:] = -torch.inf
                tokens = sample(value_logits).tolist()
                values = [self.schema.decode(k, v, old) for k, v, old in zip(keys, tokens, previous)]

            # Derive CP56 from the event timestamp in this synthetic clock domain.
            offset_ms = (5000 + history.time_us - time_origin_us + gap) // 1000
            lags = []
            for frame in layout[1]:
                if frame[0] != "I" or not FORM[frame[1]][2]:
                    continue
                lag = 0
                if frame[1] == 103:
                    address = (frame[4], frame[5])
                    if frame[3] & 63 == 6:
                        clock[address] = offset_ms
                    else:
                        lag = clock.pop(address) - offset_ms
                lags.extend([lag] * len(frame[-1]))
            events.append((layout, gap, values, lags))
            codes.append(code)
            numeric.append(history.ingest(layout, gap, values, keys).tolist())

        if state != IDLE:
            raise ValueError("Incomplete transactions at TCP close")
        stats["events"] = length
        if self.prefix:
            stats["prefilled_events"] = len(self.prefix)
        return events, dict(stats)

    def assemble(self, block, endpoint, base, rng):
        events, guard = block
        packets, expected, summary = assemble_events(events, endpoint, base)
        return packets, expected, dict(summary, transaction_guard=guard)


def generate(args):
    if args.instruction is None:
        request = PacketRequest(args.sessions, args.packets, "total")
    else:
        backend = ChatGLM2Backend(args.model_path, args.instruction_peft, device=args.device,
                                  dtype=args.dtype, max_new_tokens=64)
        request, _ = checked_request(args.instruction, backend)
        del backend
        gc.collect()
        torch.cuda.empty_cache()

    adapter_path = args.sandi_adapter or OUT / "adapter.pt"
    model, schema = load(adapter_path, args.model_path)
    generator = Generator(model, schema)
    path = Path(args.out)
    write(generator, request.budgets(), args.seed, path, args.report or path.with_suffix(".report.json"),
          "peft", args.instruction, args.sandi_station)
