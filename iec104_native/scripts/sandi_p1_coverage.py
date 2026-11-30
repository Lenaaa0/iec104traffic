"""Read-only check of the frozen packet adapter vocabulary against existing captures."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import tempfile
from collections import Counter

import torch
from iec104_native.sandi2.codec import parse_segment
from iec104_native.sandi_peft.data import OUT, read
from iec104_native.scripts.sandi_p0 import ARCHIVE, WIRESHARK

RESULT = Path("reports/sandi_p0_2026-11-24/adapter_coverage.json")
MEMBER = "raw/iec104/attack-data/capture104-floodattack.pcap"


def layout_score(counts, layout, schema):
    counts["parsed"] += 1
    counts["in_global_vocab"] += int(layout in schema.layout_ids)


def normal_reference(schema):
    layouts, groups, _ = read()
    counts = Counter()
    for _, endpoint, rows in groups[2]:
        available = set(schema.allowed.get(endpoint[-1], ()))
        for row in rows:
            if row is None:
                continue
            layout = layouts[row[0]]
            if not any(frame[0] == "I" for frame in layout[1]):
                continue
            layout_score(counts, layout, schema)
            counts["in_station_vocab"] += int(schema.layout_ids.get(layout) in available)
    return dict(heldout_streams=len(groups[2]), **counts)


def without_site_addresses(layout):
    direction, frames = layout
    shapes = []
    for frame in frames:
        if frame[0] != "I":
            shapes.append(frame)
            continue
        kind, tid, sq, cot, _originator, _common, objects = frame
        shapes.append((kind, tid, sq, cot, tuple((q, flags) for _, q, flags in objects)))
    return direction, tuple(shapes)


def flood_reference(path, schema):
    projected_vocab = {without_site_addresses(layout) for layout in schema.layouts if layout}
    fields = ["frame.time_relative", "tcp.stream", "tcp.srcport", "tcp.dstport",
              "tcp.payload", "iec60870_asdu.typeid", "tcp.reassembled.length"]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(WIRESHARK/"lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [str(WIRESHARK/"bin/tshark"), "-nr", str(path), "-T", "fields"]
    for field in fields:
        cmd.extend(["-e", field])
    table = list(csv.reader(subprocess.check_output(cmd, env=env, text=True).splitlines(), delimiter="\t"))
    end = float(table[-1][0])
    first = {}
    for time, stream, *_ in table:
        first.setdefault(stream, float(time))
    groups = {name: Counter(frames=0, parsed=0, in_global_vocab=0) for name in ["full_capture", "heldout"]}
    streams = {name: set() for name in groups}
    for time, stream, src, dst, payload, tids, reassembled in table:
        if not tids:
            continue
        names = ["full_capture"]
        if first[stream] >= .85 * end:
            names.append("heldout")
        actual = [int(v) for v in tids.split(",")]
        for name in names:
            counts = groups[name]
            streams[name].add(stream)
            counts["frames"] += 1
            if any(tid not in schema.types for tid in actual):
                counts["outside_type_vocab"] += 1
                continue
            if reassembled or (src == "2404") == (dst == "2404"):
                counts["reassembly_or_ambiguous_direction"] += 1
                continue
            try:
                layout, *_ = parse_segment(bytes.fromhex(payload.replace(":", "")), src == "2404", 0)
                if actual != [frame[1] for frame in layout[1] if frame[0] == "I"]:
                    raise ValueError("decoder disagreement")
            except (ValueError, IndexError, KeyError, OverflowError, struct.error):
                counts["parse_failure"] += 1
                continue
            layout_score(counts, layout, schema)
            counts["matched_after_removing_site_addresses"] += int(without_site_addresses(layout) in projected_vocab)
    return {name: dict(asdu_streams=len(streams[name]), **counts) for name, counts in groups.items()}


def main():
    weight = OUT/"adapter.pt"
    schema = torch.load(weight, map_location="cpu", weights_only=False)["schema"]
    with tempfile.TemporaryDirectory() as temp, tarfile.open(ARCHIVE) as archive:
        path = Path(temp)/"capture.pcap"
        with archive.extractfile(MEMBER) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        report = dict(checkpoint=str(weight.relative_to(Path.cwd())),
                      sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                      training_types=sorted(schema.types),
                      normal_prepared_I_events=normal_reference(schema),
                      flood_tshark_ASDU_frames=flood_reference(path, schema))
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
