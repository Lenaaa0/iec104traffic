import json, hashlib
from pathlib import Path
from iec104_native.tamper.pcap_channel import load_capture
from iec104_native.tamper.run_tamper_all import all_occurrences

base = Path("reports/tamper_v1_2026-12-17/live_demo_v4_20261223")
normal = Path("reports/tamper_v1_2026-12-17/live_demo_shared_20261222/normal.pcap")
tampered = base / "tampered_set.pcap"
report = json.loads((base / "tampered_set.report.json").read_text())
c = report["condition"]
nf, _, _ = load_capture(normal); tf, _, _ = load_capture(tampered)
no, to = all_occurrences(nf), all_occurrences(tf)
true_global = {i for i, o in enumerate(no)
               if (o.ca, o.type_id, o.ioa) == (c["ca"], c["type_id"], c["ioa"])
               and c["start_ms"] <= o.t_ms < c["end_ms"]}
selected_global = {int(e["idx"]) for e in report["edits"]}
changed = [i for i, (a, b) in enumerate(zip(no, to)) if a.value != b.value]
changed_in_target = [i for i in changed if (no[i].ca, no[i].type_id, no[i].ioa) ==
                     (c["ca"], c["type_id"], c["ioa"])]
target_n = [(o.t_ms, o.value) for o in no if (o.ca, o.type_id, o.ioa) ==
            (c["ca"], c["type_id"], c["ioa"])]
target_t = [(o.t_ms, o.value) for o in to if (o.ca, o.type_id, o.ioa) ==
            (c["ca"], c["type_id"], c["ioa"])]
window = c["start_ms"] <= target_n[0][0] < c["end_ms"]
# per-time before/after table for target channel
target_changes = [{"t_ms": no[i].t_ms, "before": no[i].value, "after": to[i].value}
                  for i in changed_in_target]
verification = {
    "candidate_count": report["candidate_count"],
    "target_selected": report["target_selected"],
    "true_target_channel_points": len(target_n),
    "true_window_points": len(true_global),
    "selected_global": len(selected_global),
    "selection_exact": selected_global == true_global,
    "changed_occurrences_total": len(changed),
    "changed_occurrences_target_only": changed_in_target == sorted(changed),
    "changed_occurrence_count_target": len(changed_in_target),
    "all_edits_value_1234": all(float(e["value"]) == 1234.0 for e in report["edits"]),
    "packet_count": report["validation"]["packet_count"],
    "checksum_errors": report["validation"]["checksum_errors"],
    "applied_edits": report["validation"]["applied_edits"],
    "normal_sha256": hashlib.sha256(normal.read_bytes()).hexdigest(),
    "tampered_sha256": hashlib.sha256(tampered.read_bytes()).hexdigest(),
    "target_channel_full": [{"t_ms": t, "value": v} for t, v in target_n],
    "target_channel_tampered": [{"t_ms": t, "value": v} for t, v in target_t],
    "target_changes": target_changes,
    "condition": c,
}
out = base / "demo_verify.json"; out.write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: verification[k] for k in verification if k not in ("target_channel_full", "target_channel_tampered", "target_changes")}, ensure_ascii=False, indent=2))
