import json
from collections import defaultdict
from pathlib import Path


def blank():
    return {
        "conditions": 0, "target_total": 0, "target_true": 0, "target_pred": 0,
        "target_tp": 0, "target_fp": 0, "target_fn": 0,
        "final_total": 0, "final_true": 0, "final_pred": 0,
        "final_tp": 0, "final_fp": 0, "final_fn": 0,
        "time_total": 0, "time_true": 0, "time_pred": 0,
        "time_tp": 0, "time_fp": 0, "time_fn": 0,
        "value_true": 0, "value_correct": 0,
        "selection_exact": 0, "target_exact": 0, "pipeline_exact": 0, "strict_exact": 0,
    }


def add(group, r):
    g = group
    g["conditions"] += 1
    t = r["candidate_count"]
    tt = r["target_true"]; tp = r["target_pred"]; ttp = r["target_tp"]
    g["target_total"] += t; g["target_true"] += tt; g["target_pred"] += tp
    g["target_tp"] += ttp; g["target_fp"] += r["target_fp"]; g["target_fn"] += r["target_fn"]
    g["final_total"] += t; g["final_true"] += r["true"]; g["final_pred"] += r["selected"]
    g["final_tp"] += r["tp"]; g["final_fp"] += r["fp"]; g["final_fn"] += r["fn"]
    g["time_total"] += tt; g["time_true"] += r["true"]; g["time_pred"] += r["selected"]
    g["time_tp"] += r["tp"]; g["time_fp"] += r["fp"]; g["time_fn"] += r["fn"]
    g["value_true"] += r["value_true_count"]; g["value_correct"] += (r["value_true_correct"] or 0)
    g["selection_exact"] += int(r["selection_exact"]); g["target_exact"] += int(r["target_exact"])
    g["pipeline_exact"] += int(r["pipeline_exact"]); g["strict_exact"] += int(r["strict_exact"])


def summarize(g):
    n = g["conditions"]
    t = g["target_total"]
    target_tn = t - g["target_true"] - g["target_pred"] + g["target_tp"]
    final_tn = g["final_total"] - g["final_true"] - g["final_pred"] + g["final_tp"]
    time_tn = g["time_total"] - g["time_true"] - g["time_pred"] + g["time_tp"]
    def pct(a, b): return round(100 * a / b, 2) if b else None
    return {
        **g,
        "target_tn": target_tn, "final_tn": final_tn, "time_tn": time_tn,
        "target_sample_acc": pct(g["target_tp"] + target_tn, t),
        "target_precision": pct(g["target_tp"], g["target_tp"] + g["target_fp"]),
        "target_recall": pct(g["target_tp"], g["target_tp"] + g["target_fn"]),
        "final_sample_acc": pct(g["final_tp"] + final_tn, g["final_total"]),
        "final_precision": pct(g["final_tp"], g["final_tp"] + g["final_fp"]),
        "final_recall": pct(g["final_tp"], g["final_tp"] + g["final_fn"]),
        "time_sample_acc": pct(g["time_tp"] + time_tn, g["time_total"]),
        "time_precision": pct(g["time_tp"], g["time_tp"] + g["time_fp"]),
        "time_recall": pct(g["time_tp"], g["time_tp"] + g["time_fn"]),
        "value_sample_acc": pct(g["value_correct"], g["value_true"]),
        "selection_exact_pct": pct(g["selection_exact"], n),
        "target_exact_pct": pct(g["target_exact"], n),
        "pipeline_exact_pct": pct(g["pipeline_exact"], n),
        "strict_exact_pct": pct(g["strict_exact"], n),
    }


p = Path("reports/tamper_v1_2026-12-17/field_multitask_twostage_v4_select100_batch_summary.json")
r = json.loads(p.read_text())
details = r["details"]
groups = {k: blank() for k in ("all", "empty", "nonempty", "set", "add",
                                "empty_set", "empty_add", "nonempty_set", "nonempty_add")}
for c in details:
    keys = ["all"]
    keys.append("empty" if c["empty_window"] else "nonempty")
    keys.append(c["op"])
    keys.append(("empty_" if c["empty_window"] else "nonempty_") + c["op"])
    for k in keys:
        add(groups[k], c)
out = {k: summarize(v) for k, v in groups.items()}
out_path = Path("reports/tamper_v1_2026-12-17/field_multitask_twostage_v4_fulltest_metrics.json")
out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
cols = ["conditions", "target_true", "final_true", "target_sample_acc", "target_precision", "target_recall",
        "final_sample_acc", "final_precision", "final_recall", "time_sample_acc", "value_sample_acc",
        "selection_exact_pct", "target_exact_pct", "pipeline_exact_pct", "strict_exact_pct"]
print("group\t" + "\t".join(cols))
for k, v in out.items():
    print(k + "\t" + "\t".join(str(v[c]) for c in cols))
print("metrics_path", out_path)
