"""Compare previously captured IEC-104 traffic offline. Run from the repository root."""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATA = Path("datasets/sandi-2024")
ARCHIVE = DATA / "raw-iec104.tgz"
PACKET = Path("iec104_native/output/sandi_peft/transaction")
FIELDS = Path("iec104_native/output/sandi_fields/v2")
WIRESHARK = Path("/root/autodl-tmp/users/zln/.local/opt/tshark/usr")
NORMAL_TYPES = {1, 9, 13, 30, 34, 36, 100, 103}
COLUMNS = ("frame.time_relative", "tcp.stream", "tcp.srcport", "tcp.dstport",
           "iec60870_104.apdulen", "iec60870_asdu.typeid")


def sources(temp):
    with tarfile.open(ARCHIVE) as archive:
        for label, member in [
            ("site_normal", "raw/iec104/attack-free-data/capture104-attackfree.pcap"),
            ("lab_flood", "raw/iec104/attack-data/capture104-floodattack.pcap"),
        ]:
            path = temp / Path(member).name
            with archive.extractfile(member) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            yield label, path, f"{ARCHIVE}::{member}"
    for seed in (927, 928, 929):
        packet = PACKET / ("peft-500.pcap" if seed == 927 else f"peft-6-{seed}.pcap")
        delta = FIELDS / f"delta-{seed}-500.pcap"
        for label, path in [(f"peft_{seed}", packet), (f"delta_{seed}", delta)]:
            yield label, path, str(path)
    legacy = Path("output/iec104_integration/model_flood/flow.pcap")
    yield "legacy_flood", legacy, str(legacy)


def read_capture(path, tshark, env):
    args = [tshark, "-n", "-r", str(path), "-T", "fields", "-E", "occurrence=a"]
    for field in COLUMNS:
        args.extend(["-e", field])
    rows, types = [], Counter()
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True) as process:
        for time, stream, src, dst, lengths, type_ids in csv.reader(process.stdout, delimiter="\t"):
            asdus = [int(value) for value in type_ids.split(",") if value]
            types.update(asdus)
            toward = dst == "2404" and src != "2404"
            away = src == "2404" and dst != "2404"
            rows.append((float(time), int(stream) if stream else -1,
                         int(toward) - int(away), len(lengths.split(",")) if lengths else 0,
                         len(asdus)))
        if process.wait():
            raise RuntimeError(f"TShark failed on {path}")
    return np.array(rows, dtype=[("t", "f8"), ("stream", "i4"), ("direction", "i1"),
                                 ("apdu", "i4"), ("asdu", "i4")]), types


def median_gap(times):
    if len(times) > 1:
        return round(float(np.median(np.diff(times))) * 1000, 6)
    return None


def summarize(rows):
    direction = rows["direction"]
    apdu = rows["apdu"]
    app = apdu > 0
    return dict(frames=len(rows), iec_frames=int(app.sum()), apdu=int(apdu.sum()),
                asdu=int(rows["asdu"].sum()),
                to_service=int(apdu[direction == 1].sum()),
                from_service=int(apdu[direction == -1].sum()),
                unknown_direction=int(apdu[direction == 0].sum()),
                frame_gap_ms=median_gap(rows["t"]), iec_frame_gap_ms=median_gap(rows["t"][app]))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/sandi_p0_2026-11-24"))
    parser.add_argument("--tshark", default=str(WIRESHARK / "bin/tshark"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if Path(args.tshark) == WIRESHARK / "bin/tshark":
        env["LD_LIBRARY_PATH"] = str(WIRESHARK / "lib/x86_64-linux-gnu") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    files, fixed, seconds, flows, type_rows = [], [], [], [], []
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharey=True, constrained_layout=True)
    with tempfile.TemporaryDirectory() as temp:
        for label, path, origin in sources(Path(temp)):
            rows, types = read_capture(path, args.tshark, env)
            t = rows["t"]
            if np.any(np.diff(t) < 0) or t[0] != 0:
                raise ValueError(f"Expected ordered timestamps relative to capture start in {origin}")
            n = len(rows)
            stats = summarize(rows)
            assert stats["to_service"] + stats["from_service"] + stats["unknown_direction"] == stats["apdu"]
            assert sum(types.values()) == stats["asdu"]
            files.append(dict(source=label, path=origin, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              duration_s=t[-1], **stats, tcp_streams=len(set(rows["stream"]) - {-1}),
                              iec_streams=len(set(rows["stream"][rows["apdu"] > 0]) - {-1}),
                              asdu_outside_normal_types=sum(v for k, v in types.items() if k not in NORMAL_TYPES)))
            for type_id, count in sorted(types.items()):
                type_rows.append(dict(source=label, type_id=type_id, asdu=count, in_normal_types=type_id in NORMAL_TYPES))
            label_scope = ("capture_label_only" if label == "lab_flood" else
                           "normal_reference" if label == "site_normal" else "synthetic_reference")
            for start in range(0, n, 500):
                part = rows[start:start+500]
                fixed.append(dict(source=label, label_scope=label_scope, first_frame=start+1, last_frame=start+len(part),
                                  full_500=int(len(part)==500), start_s=t[start], duration_s=part["t"][-1]-t[start],
                                  **summarize(part)))
            # Half-open seconds. Include empty seconds and flag the final partial bin.
            bins = np.arange(int(t[-1]) + 2)
            cuts = np.searchsorted(t, bins)
            totals = []
            for second, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                part = rows[lo:hi]
                stat = summarize(part)
                totals.append(stat["apdu"])
                seconds.append(dict(source=label, label_scope=label_scope, start_s=second, full_second=int(second+1 <= t[-1]),
                                    observed_s=min(1.0, t[-1]-second), **stat))
            # Per-flow controls remove cross-flow interleaving and non-IEC frames.
            active = rows[(rows["apdu"] > 0) & (rows["stream"] >= 0)]
            for stream in np.unique(active["stream"]):
                part = active[active["stream"] == stream]
                flows.append(dict(source=label, stream=int(stream), span_s=np.ptp(part["t"]), **summarize(part)))
            if label in ("site_normal", "lab_flood"):
                ax = axes[int(label == "lab_flood")]
                ax.step(bins[:-2], totals[:-1], where="post", color="#18647b", linewidth=0.85)
                ax.plot(bins[-2], totals[-1], ".", color="#a84c28", label="partial final second")
                ax.axvline(0, color="gray", ls=":")
                ax.axvline(t[-1], color="gray", ls=":")
                ax.set(xlim=(-0.01*t[-1], 1.01*t[-1]), ylabel="Decoded APDUs / bin",
                       title=f"{label}   |   {t[-1]:,.2f} s")
                ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Seconds since each capture began")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylim(bottom=0)
    fig.savefig(args.out / "timeseries.png", dpi=160)
    plt.close(fig)
    for name, table in [("captures", files), ("frame_windows", fixed), ("seconds", seconds),
                        ("iec_flows", flows), ("type_counts", type_rows)]:
        write_csv(args.out / f"{name}.csv", table)


if __name__ == "__main__":
    main()
