"""Extract independent per-field transition counts from two offline captures."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pickle
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from iec104_native.scripts.sandi_p0 import WIRESHARK, sources

# One chain per field and TCP flow. No cross-field alignment is retained.
FIELDS = {"direction": 2, "typeid": 256, "causetx": 64, "sq": 2, "numix": 128,
          "nega": 2, "test": 2, "siq": 256, "qds": 256,
          "float": 65, "normval": 65, "scalval": 65}
ANALOG = {"float", "normval", "scalval"}
START = 256


def code(field, value):
    if field in ANALOG:
        x = float(value)
        if not math.isfinite(x):
            return None
        # Zero has its own bin. Signed dyadic magnitude bins cover 2^-16 to 2^14.
        if x == 0:
            return 32
        level = min(32, max(1, math.floor(math.log2(abs(x))) + 18))
        return 32 + (level if x > 0 else -level)
    return int(value, 0)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("manifest", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    manifest = json.loads(args.manifest.read_text())
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(WIRESHARK / "lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH", "")
    dataset = {}
    coverage = {}
    with tempfile.TemporaryDirectory() as temp:
        for scene, path, _ in itertools.islice(sources(Path(temp)), 2):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[scene]["sha256"]
            split = manifest[scene]["stream_split"]
            cols = ["tcp.stream", "tcp.srcport", "tcp.dstport", "iec60870_104.apdulen"]
            cols += ["iec60870_asdu." + f for f in FIELDS if f != "direction"]
            cmd = [str(WIRESHARK / "bin/tshark"), "-nr", str(path), "-T", "fields", "-E", "occurrence=a"]
            for col in cols:
                cmd += ["-e", col]
            counters = defaultdict(Counter)
            previous = {}
            totals = Counter()
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env) as proc:
                for stream, src, dst, apdus, *cells in csv.reader(proc.stdout, delimiter="\t"):
                    if not stream:
                        continue
                    part = split.get(stream) or "excluded"
                    if apdus and (src == "2404") != (dst == "2404"):
                        direction = "1" if src == "2404" else "0"
                    else:
                        direction = ""
                    for field, cell in zip(FIELDS, [direction, *cells], strict=True):
                        if not cell:
                            continue
                        key = (stream, field)
                        last = previous.get(key, START)
                        for val in cell.split(","):
                            target = code(field, val)
                            if target is None:
                                last = START
                                totals[(part, field, "nonfinite")] += 1
                                continue
                            if not 0 <= target < FIELDS[field]:
                                raise ValueError((field, target))
                            totals[(part, field, "observed")] += 1
                            if part != "excluded":
                                counters[key][last, target] += 1
                            last = target
                        previous[key] = last
                if proc.wait():
                    raise RuntimeError(f"Capture decode failed for {scene}")
            dataset[scene] = dict(counters)
            coverage[scene] = [{"split": p, "field": f, "status": s, "n": n}
                               for (p, f, s), n in sorted(totals.items())]
            print(scene, len(counters), sum(totals.values()), flush=True)
    with (args.out / "counts.pkl").open("wb") as fp:
        pickle.dump(dataset, fp)
    (args.out / "coverage.json").write_text(json.dumps(coverage, indent=2))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
