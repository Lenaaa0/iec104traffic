"""Read offline captures; retain only within-field flow statistics for fitting and scoring."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import pickle
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


def age_bin(length):
    return min(5, length.bit_length() - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.previous))
    from prepare_fields import FIELDS, START, WIRESHARK, code, sources
    manifest = json.loads((args.previous/"manifest.json").read_text())
    with (args.previous/"counts.pkl").open("rb") as fp:
        reference = pickle.load(fp)
    fields = [f for f in FIELDS if f != "typeid"]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(WIRESHARK/"lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH","")
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for scene, path, _ in itertools.islice(sources(Path(tmp)),2):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[scene]["sha256"]
            assignment = manifest[scene]["stream_split"]
            cols = ["tcp.stream","tcp.srcport","tcp.dstport","iec60870_104.apdulen"] + [
                "iec60870_asdu."+f for f in fields if f != "direction"]
            cmd = [str(WIRESHARK/"bin/tshark"),"-nr",str(path),"-T","fields","-E","occurrence=a"]
            for col in cols:
                cmd.extend(["-e",col])
            cells = defaultdict(Counter)
            lengths = defaultdict(Counter)
            state = {}
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,text=True) as proc:
                for stream, src, dst, apdu, *values in csv.reader(proc.stdout,delimiter="\t"):
                    if not assignment.get(stream):
                        continue
                    direction = str(int(src=="2404")) if apdu and (src=="2404")!=(dst=="2404") else ""
                    for field, cell in zip(fields,[direction,*values],strict=True):
                        if not cell: continue
                        key = stream, field
                        prev, age = state.get(key,(START,0))
                        for token in cell.split(","):
                            y = code(field,token)
                            if y is None:
                                if age: lengths[key][age_bin(age)] += 1
                                prev,age = START,0
                                continue
                            cells[key][prev,age_bin(age) if age else 6,y] += 1
                            if y == prev:
                                age += 1
                            else:
                                if age: lengths[key][age_bin(age)] += 1
                                prev,age = y,1
                        state[key] = prev,age
                if proc.wait(): raise RuntimeError("tshark failed")
            assert set(cells) == {k for k in reference[scene] if k[1] != "typeid"}
            for key, counts in cells.items():
                pair = Counter()
                for (x, bucket, y), n in counts.items(): pair[x,y] += n
                assert pair == reference[scene][key]
                assert sum(n for (x,y),n in pair.items() if x==START) == 1
                _,age = state[key]
                if age: lengths[key][age_bin(age)] += 1
                assert sum(lengths[key].values()) == sum(n for (x,y),n in pair.items() if x!=y)
            out[scene] = {key:(counter,lengths[key]) for key,counter in cells.items()}
            print(scene,len(cells),flush=True)
    with (args.out/"history.pkl").open("wb") as fp:
        pickle.dump(out,fp)


if __name__=="__main__": main()
