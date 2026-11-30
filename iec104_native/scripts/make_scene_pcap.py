#!/usr/bin/env python
# coding=utf-8
"""Generate normal OR flood IEC-104 traffic with the scene-conditioned field model.

The model carries a scene token (SCENE_NORMAL / SCENE_FLOOD) so the same weight
samples each scenario's direction/cot/gap/typeid distribution from the data,
instead of relying on hard-coded flood constraints.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

from iec104_native.packet_instruction import PacketRequest
from iec104_native.sandi2.generate import write
from iec104_native.sandi_fields.generate import Generator
from iec104_native.sandi_fields.model import OUT, load

ROOT = Path(__file__).resolve().parents[2]
FLOOD_DATA = ROOT / "iec104_native/output/sandi_flood/flood.data.gz"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=("normal", "flood"), required=True)
    ap.add_argument("--adapter", type=Path, default=OUT / "scene.pt")
    ap.add_argument("--model-path", type=Path, default=ROOT / "models/chatglm2/chatglm2-6b")
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--packets", type=int, default=3000)
    ap.add_argument("--station", type=int)
    ap.add_argument("--seed", type=int, default=927)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.scenario == "flood":
        with gzip.open(FLOOD_DATA, "rb") as fh:
            data = pickle.load(fh)
        scene = 1
        station = 5 if args.station is None else args.station
    else:
        data = None
        scene = 0
        station = args.station

    model = load(args.adapter, args.model_path)
    gen = Generator(model, temperature=args.temperature, constraints="points",
                    data=data, scene=scene)
    request = PacketRequest(args.sessions, args.packets, "total")
    report_path = args.out.with_suffix(".report.json")
    result = write(gen, request.budgets(), args.seed, args.out, report_path,
                   "field-peft", None, station)
    print(json.dumps(dict(scenario=args.scenario, capture=str(args.out),
                          budgets=result["budgets"], endpoints=result["endpoints"],
                          stats=[s["field_sampling"] for s in result["stats"]]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
