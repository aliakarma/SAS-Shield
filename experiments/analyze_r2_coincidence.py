"""Coincident-miss analysis of the common-snapshot records (revision r2).

Reads every labeled common-snapshot record (revision r1 workloads S3_v1, S3_v2, S6_v2
and the revision r2 workloads S5_v2, S7_v2 when present) and reports, per workload:

* each check's miss probability on harmful demands, P(no intervention | harm);
* the observed joint miss of each pair and of all three checks, against the product
  of the marginals that independence would predict;
* the dependence ratio (observed / independent) and a beta-factor analogue
  beta = P(both miss) / P(the less reliable check misses), the fraction of one
  barrier's failures on demand that the other shares;
* the system probability of failure on demand (all checks miss a harmful demand);
* intervention sets and marginal sets under all six orders of L2, L3 and L4.

Every interval resamples whole episodes (seed clusters), 10,000 replicates.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "results" / "revision_r1" / "raw" / "common_snapshot_records.jsonl",
           ROOT / "results" / "revision_r2" / "raw" / "common_snapshot_records_r2.jsonl"]
OUT = ROOT / "results" / "revision_r2" / "summaries" / "coincidence.json"
CHECKS = ("l2", "l3", "l4")
B = 10_000


def load():
    rows = []
    for path in SOURCES:
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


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
    workloads = sorted({r["workload"] for r in rows})
    result = {"bootstrap_replicates": B, "workloads": {}}
    for w in workloads:
        rec = [r for r in rows if r["workload"] == w]
        st = stats(rec)
        keys = [k for k in st if k not in ("n", "harmful")]
        st["ci"] = cluster_ci(rec, keys) if st.get("harmful", 0) else {}
        st["orders"] = orders(rec)
        st["episodes"] = len({r["seed"] for r in rec})
        st["median_step"] = float(np.median([r["step"] for r in rec]))
        result["workloads"][w] = st
        print(w, {k: (round(v, 3) if isinstance(v, float) else v)
                  for k, v in st.items() if k not in ("ci", "orders")}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
