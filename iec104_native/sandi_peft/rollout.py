"""Reproduce paired free-running comparisons and a TypeID 30 station check."""
import argparse
import gc
from pathlib import Path

import torch

from iec104_native.sandi2.generate import Generator as Baseline, write
from iec104_native.sandi2.learn import ROOT
from .data import OUT
from .generate import Generator
from .model import load


def run(args):
    model, schema = load(args.adapter, ROOT / "models/chatglm2/chatglm2-6b")
    generator = Generator(model, schema)
    for seed in args.seeds:
        tag = f"peft-{args.station}-{seed}"
        write(generator, [500], seed, args.out / f"{tag}.pcap", args.out / f"{tag}.report.json",
              "peft", station=args.station)
    if args.rare_station is not None:
        tag = f"peft-type30-station{args.rare_station}"
        write(generator, [500], args.seeds[0], args.out / f"{tag}.pcap", args.out / f"{tag}.report.json",
              "peft", station=args.rare_station)
    if args.edges:
        write(generator, [8, 17, 16], args.seeds[0], args.out / "peft-edge.pcap",
              args.out / "peft-edge.report.json", "peft", station=args.station)
    if args.peft_only:
        return
    del generator, model
    gc.collect()
    torch.cuda.empty_cache()
    baseline = Baseline()
    baseline.select("final")
    for seed in args.seeds:
        tag = f"sandi2-{args.station}-{seed}"
        write(baseline, [500], seed, args.out / f"{tag}.pcap", args.out / f"{tag}.report.json",
              "final", station=args.station)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--station", type=int, default=6)
    parser.add_argument("--rare-station", type=int)
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--peft-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--adapter", type=Path, default=OUT / "adapter.pt")
    run(parser.parse_args())
