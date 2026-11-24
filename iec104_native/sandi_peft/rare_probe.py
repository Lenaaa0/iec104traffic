"""Exercise TypeID 30 after an observed burst prefix from the training partition."""
import argparse
from pathlib import Path

from iec104_native.sandi2.generate import write
from iec104_native.sandi2.learn import ROOT
from .data import CONTEXT, OUT, read, usable
from .generate import IDLE, Generator, advance, interactions
from .model import load


def prefix_for_type30():
    layouts, groups, _ = read()
    best = 0
    result = None
    for stream, ep, rows in groups[0]:
        for i, row in enumerate(rows):
            if i < CONTEXT or row is None or not any(f[:2] == ("I", 30) for f in layouts[row[0]][1]):
                continue
            for n in (CONTEXT, 32, 16):
                prefix = rows[i + 1 - n:i + 1]
                if any(r is None or not usable(layouts[r[0]]) for r in prefix):
                    continue
                events = [(layouts[code], gap, values) for code, gap, values, _ in prefix]
                state = IDLE
                for layout, _, _ in events:
                    state = advance(state, interactions(layout))
                    if state is None:
                        break
                if state == IDLE:
                    count = sum(f[:2] == ("I", 30) for layout, _, _ in events[-16:] for f in layout[1])
                    if count > best:
                        best, result = count, (stream, i, ep[-1], events)
                    break
    if result is None:
        raise ValueError("No TypeID 30 burst with a closed transaction history")
    return result


def run(args):
    stream, index, station, events = prefix_for_type30()
    print(f"Training stream {stream}, prefix through event {index}, station {station}, history {len(events)}",
          flush=True)
    model, schema = load(args.adapter, ROOT / "models/chatglm2/chatglm2-6b")
    path = args.out
    report = write(Generator(model, schema, prefix=events), [500], args.seed, path,
                   path.with_suffix(".report.json"), "peft", station=station)
    print(report["stats"][0]["types"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    parser.add_argument("--out", type=Path, default=OUT / "peft-type30-conditioned.pcap")
    parser.add_argument("--seed", type=int, default=927)
    run(parser.parse_args())
