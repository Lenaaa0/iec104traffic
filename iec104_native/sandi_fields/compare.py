"""Aggregate paired captures, retain individual diagnostics, and verify with TShark."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from iec104_native.sandi_peft.data import ANALOG, values_in
from iec104_native.sandi_peft.wire import from_wire, js_distance, quantiles, reference, summary, tshark, windows
from .model import OUT


def check_capture(path, executable, budget, read_fields):
    sequences = from_wire(path)
    decoded = summary(sequences)
    observed = tshark(path, executable)
    if (list(observed["streams"].values()) != [budget] or observed["packets"] != budget
            or observed["undecoded_payload"] or observed["flagged_frames"]
            or Counter(observed["typeids"]) != +decoded["types"]):
        raise ValueError(f"TShark disagrees with independent readback for {path}: {observed}")
    stats = None
    if read_fields:
        raw = json.loads(path.with_suffix(".report.json").read_text())
        stats = raw["stats"][0]["field_sampling"]
    return sequences, observed, stats


def reference_summary(sequences):
    result = summary(sequences)
    result["gi_duration_ms"] = quantiles([x["duration_ms"] for x in result["completed_gi"]])
    return result


def per_point(sequences):
    measurements = defaultdict(lambda: ([], []))
    for seq in sequences:
        previous = {}
        elapsed = 0
        for layout, gap, values, _ in seq:
            elapsed += gap
            for key, value in zip(values_in(layout), values):
                if key[2] not in ANALOG:
                    continue
                last = previous.get(key)
                if last:
                    delays, changes = measurements[key]
                    delays.append((elapsed - last[0]) / 1000)
                    changes.append(abs(value - last[1]))
                previous[key] = elapsed, value
    return {":".join(map(str, (int(key[0]), *key[1:]))):
            dict(revisit_ms=quantiles(delays), changes=quantiles(changes), pairs=len(delays))
            for key, (delays, changes) in sorted(measurements.items())}


def compare(args):
    holdout = reference()
    holdout_full = reference_summary(holdout)
    result = {"holdout": holdout_full, "holdout64": summary(windows(holdout)), "groups": {},
              "holdout_points64": per_point(windows(holdout))}
    for family in ("absolute", "delta", "packet", "sandi2", "absolute-raw", "delta-raw", "delta-timed",
                   "delta-type30"):
        for budget in (500, args.long):
            tag = f"{family}-{budget}"
            sequences = []
            captures = []
            totals = Counter()
            for seed in args.seeds:
                path = args.directory / f"{family}-{seed}-{budget}.pcap"
                if family in ("packet", "sandi2") and budget == 500:
                    folder = args.packet_dir / "transaction" if family == "packet" else args.packet_dir
                    name = "peft" if family == "packet" else family
                    # The original seed 927 acceptance capture used a shorter name.
                    original = f"{name}-500.pcap" if seed == 927 else f"{name}-6-{seed}.pcap"
                    path = folder / original
                if not path.exists():
                    continue
                runs, verified, fields = check_capture(path, args.tshark, budget, family not in ("packet", "sandi2"))
                sequences.extend(runs)
                captures.append(dict(seed=seed, file=path.name, tshark=verified, fields=fields, gi=summary(runs)["gi"]))
                totals.update(fields or {})
            if sequences:
                full = reference_summary(sequences)
                standardized = windows(sequences)
                result["groups"][tag] = dict(captures=captures, fields=totals, full=full,
                                             window64=summary(standardized), points64=per_point(standardized),
                                             type_js_distance=js_distance(full["types"], holdout_full["types"]))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=OUT / "v2")
    parser.add_argument("--packet-dir", type=Path, default=OUT.with_name("sandi_peft"))
    parser.add_argument("--out", type=Path, default=OUT / "v2/comparison.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[927, 928, 929])
    parser.add_argument("--long", type=int, default=1000)
    parser.add_argument("--tshark", default="tshark")
    compare(parser.parse_args())
