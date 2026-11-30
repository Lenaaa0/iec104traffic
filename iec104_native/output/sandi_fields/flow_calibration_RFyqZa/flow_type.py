"""Offline, single-field calibration of the shared adapter. No packet representation."""
import argparse
import bisect
import csv
import hashlib
import json
import math
import pickle
import random
from pathlib import Path

import numpy as np

SCENES = ["site_normal", "lab_flood"]
START = 256
REPS = 256
PRIOR_STRENGTH = 2.0
BASE_SHA = "3158f989bdd17878f57790566abcd5741268942c3d8a4b79e53d010ddeb48c7c"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def records(dataset, manifest, split):
    result = {s: {} for s in SCENES}
    for scene in SCENES:
        for (stream, field), c in dataset[scene].items():
            if field == "typeid" and manifest[scene]["stream_split"][stream] == split:
                result[scene][stream] = c
    return result


def summarize(c):
    hist = np.zeros(START, dtype=int)
    first = []
    for (x, y), count in c.items():
        hist[y] += count
        if x == START:
            first.extend([y] * count)
    assert len(first) == 1 and hist.sum() >= 1
    return hist, first[0]


def chain_ll(c, p):
    return sum(n * math.log(p[x, y]) for (x, y), n in c.items() if x != START)


def fit(train, kernels):
    # Empirical Bayes EM. A constant sequence can be explained by either component.
    # The two scenarios contribute equally to the shared prior for component membership.
    terms = {}
    for scene, streams in train.items():
        values = []
        for c in streams.values():
            hist, _ = summarize(c)
            if hist.sum() > 1:
                values.append((np.count_nonzero(hist) == 1, chain_ll(c, kernels[scene])))
        terms[scene] = values
    gates = {s: 0.5 for s in SCENES}
    for _ in range(500):
        mean_r = {}
        for s in SCENES:
            g = gates[s]
            mean_r[s] = float(np.mean([
                g / (g + (1-g)*math.exp(ll)) if constant else 0 for constant, ll in terms[s]]))
        prior = np.mean(list(mean_r.values()))
        new = {s: (len(terms[s])*mean_r[s] + PRIOR_STRENGTH*prior) /
               (len(terms[s])+PRIOR_STRENGTH) for s in SCENES}
        change = max(abs(new[s]-gates[s]) for s in SCENES)
        gates = new
        if change < 1e-12:
            break
    return gates, float(prior)


def expected_props(p, lengths):
    # Binary decomposition of the sum of transition matrix powers. Starting from
    # the beginning-of-flow distribution, return the exact expected histogram.
    powers = [p[:-1]]
    sums = [np.eye(START)]
    while 1 << len(powers) <= max(lengths):
        a, b = powers[-1], sums[-1]
        powers.append(a @ a)
        sums.append(b + a @ b)
    result = {}
    for n in sorted(set(lengths)):
        q = p[-1].copy()
        total = np.zeros(START)
        for bit in range(n.bit_length()):
            if n & (1 << bit):
                total += q @ sums[bit]
                q = q @ powers[bit]
        result[n] = total / n
        assert np.isclose(result[n].sum(), 1)
    return result


def base_nonconstant_tv(cdf, actual, n, seed):
    rng = random.Random(seed)
    sample = np.zeros(START, dtype=int)
    tvs = []
    for _ in range(REPS):
        sample.fill(0)
        x = START
        for _ in range(n):
            x = bisect.bisect_right(cdf[x], rng.random())
            sample[x] += 1
        tvs.append(np.abs(actual - sample/n).sum()/2)
    return float(np.mean(tvs)), float(np.std(tvs, ddof=1) / np.sqrt(REPS))


def evaluate(split, streams, kernels, gates):
    rows = []
    for s, group in streams.items():
        p = kernels[s]
        q = p[-1]
        g = gates[s]
        diag = np.diag(p[:-1])
        by_length = expected_props(p, [sum(c.values()) for c in group.values()])
        cumul = np.cumsum(p, axis=1)
        cumul[:, -1] = 1.0
        cdf = cumul.tolist()
        for stream, c in sorted(group.items()):
            hist, first = summarize(c)
            n = int(hist.sum())
            actual = hist / n
            single = np.count_nonzero(hist) == 1
            if single:
                tv = 1-by_length[n][first]
                se = 0.
            else:
                tv, se = base_nonconstant_tv(cdf, actual, n, f"field-TV-20261125/{split}/{s}/{stream}")
            # TV(delta_x, actual) is 1-actual[x]. Integrating over q eliminates
            # Monte Carlo error in the constant component, even on a mixed flow.
            tv_constant = 1-float(q @ actual)
            ll = chain_ll(c, p)
            old_ll = math.log(q[first]) + ll
            mix_ll = float(np.logaddexp(math.log1p(-g)+ll, math.log(g) if single and g>0 else -np.inf))
            new_ll = math.log(q[first]) + mix_ll
            all_same = float(q @ (diag ** (n-1)))
            rows.append(dict(split=split, scene=s, stream=stream, n=n, observed_single=bool(single),
                             first_probability=float(q[first]), correct_self_transition=float(diag[first]),
                             base_probability_constant=all_same, new_probability_constant=g+(1-g)*all_same,
                             base_expected_tv=float(tv), new_expected_tv=float((1-g)*tv+g*tv_constant),
                             base_tv_mc_se=se, base_nll_per_value=-old_ll/n, new_nll_per_value=-new_ll/n,
                             probability_correct_entire_flow_old=float(q[first]*diag[first]**(n-1)) if single else None,
                             probability_correct_entire_flow_new=float(q[first]*(g+(1-g)*diag[first]**(n-1))) if single else None))
    return rows


def macro(rows):
    keys = ["base_expected_tv","new_expected_tv","base_probability_constant","new_probability_constant",
            "base_nll_per_value","new_nll_per_value","first_probability"]
    return {s:{k:float(np.mean([r[k] for r in rows if r["scene"]==s])) for k in keys} for s in SCENES}


def sample_histogram(p, g, n, rng):
    """Draw one unordered TypeID histogram. Input is only scenario parameters and length."""
    if n < 1:
        raise ValueError("Positive observation count required")
    if rng.random() < g:
        result = np.zeros(START, dtype=int)
        result[rng.choice(START,p=p[-1])] = n
        return result
    cdf = p.cumsum(axis=1)
    cdf[:, -1] = 1
    result = np.zeros(START, dtype=int)
    x = START
    for u in rng.random(n):
        x = int(np.searchsorted(cdf[x], u, side="right"))
        result[x] += 1
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("previous",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    dest = args.out
    assert hashlib.sha256((args.previous/"joint.pt").read_bytes()).hexdigest() == BASE_SHA
    with np.load(dest/"kernels.npz") as bank:
        kernels = {s:bank[s+"_typeid"] for s in SCENES}
    with (args.previous/"counts.pkl").open("rb") as fp:
        data = pickle.load(fp)
    manifest = json.loads((args.previous/"manifest.json").read_text())
    write(dest/"protocol.json",dict(field="typeid",previous=BASE_SHA,strength=PRIOR_STRENGTH,
         selection="Enable jointly fitted flow mixture if validation Flood expected TV improves and normal expected TV regresses by at most 0.01 absolute. Otherwise retain baseline.",
         evaluation="Equal flows, same frozen start distribution, exact expected single-flow TV for single-type targets and 256 replicates for mixed targets. Test is previously examined."))
    train = records(data,manifest,"train")
    gates, prior = fit(train,kernels)
    val = evaluate("validation",records(data,manifest,"validation"),kernels,gates)
    v = macro(val)
    selected = (v["lab_flood"]["new_expected_tv"] < v["lab_flood"]["base_expected_tv"] and
                v["site_normal"]["new_expected_tv"] <= v["site_normal"]["base_expected_tv"] + .01)
    chosen = gates if selected else {s:0.0 for s in SCENES}
    write(dest/"field_mixture.json",dict(base_sha256=BASE_SHA,field="typeid",shared_prior=prior,
         fitted_gates=gates,selected_gates=chosen,validation_selected=bool(selected),
         train_counts={s:len(train[s]) for s in SCENES},start="frozen shared model"))
    test = evaluate("test",records(data,manifest,"test"),kernels,chosen)
    with (dest/"by_flow.csv").open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(val[0])); w.writeheader(); w.writerows(val+test)
    # Independently exercise the public sampler and save empirical results. No
    # observed first value, flow identifier or target histogram is passed to it.
    sanity = []
    for r in test:
        if r["scene"] != "lab_flood":
            continue
        s = r["scene"]
        hist, _ = summarize(data[s][r["stream"],"typeid"])
        rng = np.random.default_rng(40251 + int(r["stream"]))
        tvs, invariants = [], []
        for _ in range(2048):
            sim = sample_histogram(kernels[s],chosen[s],r["n"],rng)
            assert int(sim.sum()) == r["n"]
            tvs.append(float(np.abs(sim-hist).sum()/(2*r["n"])))
            invariants.append(int(np.count_nonzero(sim)==1))
        mean = float(np.mean(tvs))
        se = float(np.std(tvs,ddof=1)/np.sqrt(len(tvs)))
        assert abs(mean-r["new_expected_tv"]) < 5*se+1e-9
        sanity.append(dict(stream=r["stream"],repeats=len(tvs),mean_tv=mean,mc_se=se,
                           fraction_constant=float(np.mean(invariants))))
    write(dest/"comparison.json",dict(validation_candidate=v,selected=bool(selected),test=macro(test),sampling_check=sanity))
    print(json.dumps(dict(gates=gates,selected=selected,validation=v,test=macro(test),sampler=sanity),indent=2))


if __name__=="__main__":
    main()
