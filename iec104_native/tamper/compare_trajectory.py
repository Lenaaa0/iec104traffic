"""Compare normal and tampered target-channel samples from two PCAPs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .pcap_channel import load_capture, target_samples


def compare(normal_path: Path, tampered_path: Path, ca: int, type_id: int, ioa: int):
    normal_flow, _, _ = load_capture(normal_path)
    tampered_flow, _, _ = load_capture(tampered_path)
    before = target_samples(normal_flow, ca, type_id, ioa)
    after = target_samples(tampered_flow, ca, type_id, ioa)
    if len(before) != len(after):
        raise ValueError(f"target sample counts differ: {len(before)} vs {len(after)}")
    rows = []
    for index, (old, new) in enumerate(zip(before, after)):
        if old.t_ms != new.t_ms:
            raise ValueError(f"sample {index} time mismatch")
        delta = float(new.value) - float(old.value)
        rows.append({"idx": index, "t_ms": old.t_ms, "normal_value": old.value,
                     "tampered_value": new.value, "delta": delta,
                     "changed": abs(delta) > 1e-9})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--tampered", type=Path, required=True)
    parser.add_argument("--ca", type=int, required=True)
    parser.add_argument("--type-id", type=int, required=True)
    parser.add_argument("--ioa", type=int, required=True)
    parser.add_argument("--start-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    rows = compare(args.normal, args.tampered, args.ca, args.type_id, args.ioa)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
    changed = [row for row in rows if row["changed"]]
    summary = {
        "samples": len(rows), "changed_samples": len(changed),
        "first_t_ms": rows[0]["t_ms"] if rows else None,
        "last_t_ms": rows[-1]["t_ms"] if rows else None,
        "max_abs_delta": max((abs(row["delta"]) for row in rows), default=0.0),
    }
    if changed:
        summary["changed_t_ms"] = [changed[0]["t_ms"], changed[-1]["t_ms"]]
        summary["mean_delta_changed"] = sum(row["delta"] for row in changed) / len(changed)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        times = [row["t_ms"] for row in rows]
        before = [row["normal_value"] for row in rows]
        after = [row["tampered_value"] for row in rows]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(times, before, label="normal", marker=".", linewidth=1)
        ax.plot(times, after, label="tampered", marker=".", linewidth=1)
        if args.start_ms is not None and args.end_ms is not None:
            ax.axvspan(args.start_ms, args.end_ms, color="red", alpha=0.12, label="condition window")
        ax.set_xlabel("time from first IEC-104 I frame (ms)")
        ax.set_ylabel("measurement")
        ax.set_title(f"CA={args.ca} TypeID={args.type_id} IOA={args.ioa}")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
