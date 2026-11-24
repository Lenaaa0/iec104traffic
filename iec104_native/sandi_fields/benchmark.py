"""Run paired field-level generation experiments on the normal SANDI station."""
import argparse
import json
from pathlib import Path

from iec104_native.sandi2.generate import Generator as Sandi2, write
from iec104_native.sandi_peft.generate import Generator as PacketPEFT
from iec104_native.sandi_peft.model import load as load_packet
from iec104_native.sandi_peft.data import OUT as PACKET_OUT
from iec104_native.sandi_peft.rare_probe import prefix_for_type30
from .generate import Generator
from .model import MODEL_PATH, OUT, load


def capture(generator, out, name, limit, seed, station, stage):
    path = out / f"{name}-{seed}-{limit}.pcap"
    report = write(generator, [limit], seed, path, path.with_suffix(".report.json"), stage, station=station)
    stats = report["stats"][0]
    print(json.dumps(dict(file=path.name, types=stats["types"], fields=stats.get("field_sampling"))), flush=True)


def run(args):
    if args.model == "sandi2":
        model = Sandi2()
        model.select("final")
        capture(model, args.out, "sandi2", args.long, args.seeds[0], 6, "final")
        return
    if args.model == "packet":
        network, schema = load_packet(PACKET_OUT / "adapter.pt", MODEL_PATH)
        capture(PacketPEFT(network, schema), args.out, "packet", args.long, args.seeds[0], 6, "peft")
        return
    network = load(args.out / f"{args.model}.pt")
    if network.representation != args.model:
        raise ValueError("Checkpoint representation does not match the experiment")
    generator = Generator(network, constraints="transactions")
    for seed in args.seeds:
        capture(generator, args.out, args.model, 500, seed, 6, "field-peft")
    generator.constraints = "raw"
    capture(generator, args.out, f"{args.model}-raw", 500, args.seeds[0], 6, "field-peft")
    generator.constraints = "transactions"
    capture(generator, args.out, args.model, args.long, args.seeds[0], 6, "field-peft")
    if args.rare:
        _, _, station, events = prefix_for_type30()
        generator.prefix = events
        capture(generator, args.out, f"{args.model}-type30", 500, args.seeds[0], station, "field-peft")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("absolute", "delta", "sandi2", "packet"))
    parser.add_argument("--out", type=Path, default=OUT / "v2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[927, 928, 929])
    parser.add_argument("--long", type=int, default=1000)
    parser.add_argument("--rare", action="store_true")
    run(parser.parse_args())
