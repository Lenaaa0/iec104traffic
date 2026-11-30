"""Exercise one shared field adapter with complete, offline telemetry fixtures."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from iec104_generation.pcap_writer import write_pcap
from iec104_native.sandi2.codec import FORM
from iec104_native.sandi2.generate import assemble_events, validate


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "iec104_native/output/sandi_fields/joint_fields_20261125_YEPTxd"
CHECKPOINT_SHA256 = "3158f989bdd17878f57790566abcd5741268942c3d8a4b79e53d010ddeb48c7c"
SCENES = {
    "site_normal": "shared-peft-normal-telemetry.pcap",
    "lab_flood": "shared-peft-flood-conditioned-telemetry.pcap",
}
TELEMETRY_TYPES = (9, 13, 34, 36)
TCP_SESSION_OVERHEAD = 8


def read_fixture(scene, field_logits, start, reports):
    """Build monitoring-direction events and their acknowledgments."""
    previous = {}
    model_choices = []
    events = []

    @cache
    def pick(field, allowed, last):
        scores = field_logits(scene, field, [last])[0]
        options = scores[list(allowed)]
        choice = allowed[int(options.argmax().item())]
        return choice, float(options.exp().sum().item())

    def choose(field, allowed):
        choice, mass = pick(field, allowed, previous.get(field, start))
        previous[field] = choice
        return choice, mass

    for index in range(reports):
        first_ioa = 101 + 10 * (index % 3)
        type_id, type_mass = choose("typeid", TELEMETRY_TYPES)
        cot, cot_mass = choose("causetx", (1, 3))
        count, count_mass = choose("numix", (1, 2, 3))
        sq, sq_mass = choose("sq", (0, 1) if count > 1 else (0,))
        fmt, _, timed = FORM[type_id]
        clock_flags = (0,) * 5 if timed else 0
        objects = tuple((first_ioa + offset, 0, clock_flags) for offset in range(count))
        values = tuple(
            12.5 + offset if fmt == "f" else 4096 + 256 * offset for offset in range(count)
        )
        asdu = ("I", type_id, sq, cot, 0, 1, objects)
        clocks = (0,) * count if timed else ()
        events.append(((True, (asdu,)), 1_000_000, values, clocks))
        events.append(((False, (("S",),)), 100_000, (), ()))
        model_choices.append(dict(
            type_id=type_id, cot=cot, object_count=count, sq=sq,
            allowed_probability=dict(type_id=type_mass, cot=cot_mass, object_count=count_mass, sq=sq_mass),
        ))
    return events, model_choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Existing empty directory for the two PCAPs")
    parser.add_argument("--packets", type=int, choices=(14, 500), default=14,
                        help="Total recorded TCP packets in each telemetry session")
    args = parser.parse_args()
    if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
        parser.error("output_dir must be an existing empty directory")

    checkpoint = RUN / "joint.pt"
    with checkpoint.open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("Shared field checkpoint hash mismatch")

    sys.path.insert(0, str(RUN))
    from joint_fields import FIELDS, INIT, START, load, log_probs

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with INIT.open("rb") as base_weights:
        initial_hash = hashlib.file_digest(base_weights, "sha256").hexdigest()
    if state["fields"] != FIELDS or initial_hash != state["initial_sha256"]:
        raise ValueError("Shared field checkpoint schema or parent mismatch")
    model = load(INIT)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if state["field_chain_weights"].keys() != trainable:
        raise ValueError("Shared field checkpoint parameters do not match the model")
    model.load_state_dict(state["field_chain_weights"], strict=False)

    field_logits = partial(log_probs, model)
    reports = []
    report_count = (args.packets - TCP_SESSION_OVERHEAD) // 2
    with torch.inference_mode(), TemporaryDirectory(dir=args.output_dir) as staging:
        for scene, filename in SCENES.items():
            events, choices = read_fixture(scene, field_logits, START, report_count)
            packets, payloads, _ = assemble_events(events, (20, 49152, 10), 1700000000.0)
            if args.packets != 14:
                filename = f"{Path(filename).stem}-{args.packets}.pcap"
            pending = Path(staging) / filename
            write_pcap(packets, pending)
            validate(pending, [args.packets], [payloads])
            report = dict(scene=scene, checkpoint_sha256=checkpoint_hash, file=filename,
                          tcp_packets=len(packets))
            if args.packets == 14:
                report["telemetry"] = choices
            else:
                report["telemetry"] = {
                    field: dict(Counter(row[field] for row in choices))
                    for field in ("type_id", "cot", "object_count", "sq")
                }
            reports.append(report)
        for report in reports:
            filename = report.pop("file")
            path = args.output_dir / filename
            (Path(staging) / filename).replace(path)
            print(json.dumps(dict(path=str(path), **report)), flush=True)


if __name__ == "__main__":
    main()
