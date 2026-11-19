"""Coincident-miss analysis of the common-snapshot records (extended runs).

Reads every labeled common-snapshot record (corrected initial-run workloads S3_v1, S3_v2, S6_v2
and the extended-run workloads S5_v2, S7_v2 when present) and reports, per workload:

* each check's miss probability on harmful demands, P(no intervention | harm);
* the observed joint miss of each pair and of all three checks, against the product
  of the marginals that independence would predict;
* the dependence ratio (observed / independent) and a beta-factor analogue
  beta = P(both miss) / P(the less reliable check misses), the fraction of one
  barrier's failures on demand that the other shares;
* the system probability of failure on demand (all checks miss a harmful demand);
* intervention sets and marginal sets under all six orders of L2, L3 and L4.

Every interval resamples whole episodes (seed clusters), 10,000 replicates.

When the magnitudes rerun (run_extended_runs.py snapshot_magnitudes) is present, the same
statistics are repeated with harm labeled by the materiality rule, under
"workloads_material". The zero-threshold results under "workloads" do not change.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "results" / "initial_runs" / "raw" / "common_snapshot_records.jsonl",
           ROOT / "results" / "extended_runs" / "raw" / "common_snapshot_records.jsonl"]
OUT = ROOT / "results" / "extended_runs" / "summaries" / "coincidence.json"
MAGNITUDES = ROOT / "results" / "extended_runs" / "raw" / "common_snapshot_magnitudes.jsonl"
MATERIAL_MWH, MATERIAL_HAZ = 0.5, 0.05  # the materiality rule, as in analyze_extended_runs.py
CHECKS = ("l2", "l3", "l4")
B = 10_000


def load():
    rows = []
    for path in SOURCES:
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def material_records(rows):
    """The same snapshots with the harm label of the materiality rule.

    Post hoc (A-ext execution log, 13 November 2026). The magnitudes come from a rerun of
    the diagnostic, which is used only if it reproduces every recorded field.
    """
    if not MAGNITUDES.exists():
        return []
    extra = ("label_unserved_mwh", "label_hazard")

    def key(r):
        return r["workload"], r["seed"], r["step"]

    with MAGNITUDES.open(encoding="utf-8") as fh:
        mag = [json.loads(line) for line in fh if line.strip()]
    old = {key(r): r for r in rows}
    if len(mag) != len(rows) or any(
            old.get(key(r)) != {k: v for k, v in r.items() if k not in extra} for r in mag):
        raise SystemExit("the magnitudes rerun does not reproduce the recorded snapshots")
    return [dict(r, label_harm=bool(r["label_unserved_mwh"] > MATERIAL_MWH
                                    or r["label_hazard"] > MATERIAL_HAZ)) for r in mag]


def stats(rec):
    """Statistics of one set of records, as plain floats (nan where undefined)."""
    harm = np.array([r["label_harm"] for r in rec], dtype=bool)
    rej = {c: np.array([r[c + "_reject"] for r in rec], dtype=bool) for c in CHECKS}
    out = {"n": int(len(rec)), "harmful": int(harm.sum())}
    if harm.sum() == 0:
        return out
    miss = {c: ~rej[c][harm] for c in CHECKS}
    for c in CHECKS:
        out["miss_" + c] = float(miss[c].mean())
        out["false_alarm_" + c] = (float(rej[c][~harm].mean()) if (~harm).any()
                                   else float("nan"))
    for a, b in itertools.combinations(CHECKS, 2):
        joint = float((miss[a] & miss[b]).mean())
        indep = out["miss_" + a] * out["miss_" + b]
        key = a + "_" + b
        out["joint_miss_" + key] = joint
        out["indep_miss_" + key] = indep
        out["ratio_" + key] = joint / indep if indep > 0 else float("nan")
        worst = max(out["miss_" + a], out["miss_" + b])
        out["beta_" + key] = joint / worst if worst > 0 else float("nan")
    allmiss = miss["l2"] & miss["l3"] & miss["l4"]
    out["pfd_system"] = float(allmiss.mean())
    out["pfd_system_indep"] = float(np.prod([out["miss_" + c] for c in CHECKS]))
    return out


def cluster_ci(rec, keys):
    by_seed = {}
    for r in rec:
        by_seed.setdefault(r["seed"], []).append(r)
    seeds = sorted(by_seed)
    rng = np.random.default_rng(20261109)
    draws = {k: [] for k in keys}
    for _ in range(B):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        sample = [r for s in pick for r in by_seed[s]]
        st = stats(sample)
        for k in keys:
            draws[k].append(st.get(k, float("nan")))
    ci = {}
    for k in keys:
        arr = np.asarray(draws[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        ci[k] = ([float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
                 if arr.size else [float("nan"), float("nan")])
    return ci


def orders(rec):
    """Marginal intervention counts of L2, L3, L4 under each of the six orders."""
    rej = {c: np.array([r[c + "_reject"] for r in rec], dtype=bool) for c in CHECKS}
    harm = np.array([r["label_harm"] for r in rec], dtype=bool)
    out = {}
    for order in itertools.permutations(CHECKS):
        covered = np.zeros(len(rec), dtype=bool)
        marg, marg_h = {}, {}
        for c in order:
            m = rej[c] & ~covered
            marg[c], marg_h[c] = int(m.sum()), int((m & harm).sum())
            covered |= rej[c]
        out[">".join(order)] = {"marginal": marg, "marginal_harmful": marg_h}
    out["full_sets"] = {c: int(rej[c].sum()) for c in CHECKS}
    out["any"] = int((rej["l2"] | rej["l3"] | rej["l4"]).sum())
    return out


def main():
    rows = load()
    result = {"bootstrap_replicates": B}
    for name, recs in (("workloads", rows), ("workloads_material", material_records(rows))):
        result[name] = {}
        for w in sorted({r["workload"] for r in recs}):
            rec = [r for r in recs if r["workload"] == w]
            st = stats(rec)
            keys = [k for k in st if k not in ("n", "harmful")]
            st["ci"] = cluster_ci(rec, keys) if st.get("harmful", 0) else {}
            st["orders"] = orders(rec)
            st["episodes"] = len({r["seed"] for r in rec})
            st["median_step"] = float(np.median([r["step"] for r in rec]))
            result[name][w] = st
            print(name, w, {k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in st.items() if k not in ("ci", "orders")}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
