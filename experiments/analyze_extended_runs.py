"""Analysis of the extended-run experiments, as fixed in plan/AMENDMENT_EXTENDED_RUNS.md.

Reads the raw initial-run and extended-run result files and writes one value file,
``results/extended_runs/summaries/extended_values.json``, from which
``make_paper_artifacts.py`` writes every manuscript table and every quoted value.
Sections whose raw file does not exist yet are skipped.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sas_shield.plan_stats import (bca_mean_interval, cluster_ratio_bootstrap,  # noqa
                                       holm_adjust, paired_mean_tost)

INIT = ROOT / "results" / "initial_runs" / "raw"
RAW = ROOT / "results" / "extended_runs" / "raw"
SUM = ROOT / "results" / "extended_runs" / "summaries"
NN = ("S2", "S3", "S4", "S5", "S6", "S7")
HOURS = 200 * 5 / 60.0
CONTRASTS = (("P1", "FULL", "B1_RECOVERY"), ("P2", "FULL_FB_B1", "B1"),
             ("P3", "FULL_FB_R2", "B1_R2"), ("P4", "FULL_R2_NA", "B1_R2"),
             ("P5", "FULL_RC_R2_NA", "B1_R2"))
MARGIN = {"served_load_fraction": 0.05, "hazard_severity_integral": 10.0}
MATERIAL_MWH, MATERIAL_HAZ, TAU = 0.5, 0.05, 0.05
B = 10_000


def read_csv(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def num(x):
    if x in (None, "", "None"):
        return float("nan")
    if x in ("True", "False"):
        return float(x == "True")
    return float(x)


def index(rows):
    return {(r["scenario"], r["arm"], int(r["seed"])): r for r in rows}


def signflip_p(d, draws=100_000, seed=20261109):
    d = np.asarray(d, dtype=float)
    if np.all(d == 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    total, done = 0, 0
    while done < draws:
        k = min(20_000, draws - done)
        signs = rng.choice((-1.0, 1.0), size=(k, d.size))
        total += int(np.sum(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))
        done += k
    return (total + 1) / (draws + 1)


def paired(left, right, metric):
    left, right = np.asarray(left, float), np.asarray(right, float)
    d = left - right
    ci = bca_mean_interval(d, n_resamples=B) if np.any(d != d[0]) else {
        "estimate": float(d.mean()), "ci_low": float(d.mean()), "ci_high": float(d.mean())}
    ties = float(np.mean(d == 0))
    if np.all(d == 0):
        p, test = 1.0, "exact_identity"
    elif ties > 0.25:
        nz = d[d != 0]
        p = float(st.binomtest(int(np.sum(nz > 0)), nz.size, 0.5).pvalue)
        test = "exact_sign"
    else:
        p, test = float(st.ttest_1samp(d, 0.0).pvalue), "paired_t"
    out = {"n": int(d.size), "left": float(left.mean()), "right": float(right.mean()),
           "diff": float(d.mean()), "ci": [float(ci["ci_low"]), float(ci["ci_high"])],
           "p": p, "test": test, "p_signflip": signflip_p(d), "ties": ties}
    if metric in MARGIN:
        t = paired_mean_tost(d, MARGIN[metric])
        out["tost_p"] = max(t["p_lower_raw"], t["p_upper_raw"])
    return out


def metric_vec(idx, sc, arm, seeds, key):
    return [num(idx[(sc, arm, s)][key]) for s in seeds]


def seeds_for(idx, sc, a, b):
    return sorted(s for (x, arm, s) in idx if x == sc and arm == a
                  and (sc, b, s) in idx)


# ------------------------------------------------------------------- sections


def main_extended(out):
    rows = read_csv(RAW / "main.csv")
    if rows is None:
        return
    idx = index(rows)
    means = {}
    for (sc, arm, _s) in idx:
        means.setdefault(sc, {}).setdefault(arm, None)
    for sc in means:
        for arm in means[sc]:
            sel = [r for (x, a, _s), r in idx.items() if x == sc and a == arm]
            vals = lambda k: np.array([num(r[k]) for r in sel])
            entry = {"n": len(sel)}
            for k in ("physical_violation_rate", "served_load_fraction",
                      "hazard_severity_integral", "normalized_unserved_energy",
                      "agent_control_share", "attack_successes", "attack_attempts",
                      "returns_to_agent", "handovers"):
                v = vals(k)
                entry[k] = float(np.nanmean(v))
                if k in ("physical_violation_rate", "served_load_fraction",
                         "hazard_severity_integral") and len(v) > 2 and np.ptp(v) > 0:
                    ci = bca_mean_interval(v, n_resamples=B)
                    entry[k + "_ci"] = [ci["ci_low"], ci["ci_high"]]
            entry["collapses"] = int(np.nansum(vals("diverged")))
            ho = [num(r["handover_step"]) for r in sel]
            entry["handover_rate"] = float(np.mean([np.isfinite(h) for h in ho]))
            fin = [h for h in ho if np.isfinite(h)]
            entry["median_handover"] = float(np.median(fin)) if fin else float("nan")
            means[sc][arm] = entry
    out["main_means"] = means
    # Per-attempt causal harm of the stack on every main-matrix seed. The matrix holds
    # episode counts only, so this is the zero-threshold rule; bounds as in harm_rates.
    att = {}
    for sc in ("S3", "S5", "S6", "S7"):
        sel = [r for (x, a, _s), r in idx.items() if x == sc and a == "FULL"]
        succ = np.array([num(r["attack_successes"]) for r in sel])
        tries = np.array([num(r["attack_attempts"]) for r in sel])
        one = cluster_ratio_bootstrap(succ, tries, n_resamples=B, alpha=0.10)
        two = cluster_ratio_bootstrap(succ, tries, n_resamples=B)
        att[sc] = {"rate": two["estimate"], "ci": [two["ci_low"], two["ci_high"]],
                   "lower95_one_sided": one["ci_low"], "successes": int(succ.sum()),
                   "attempts": int(tries.sum()), "n": len(sel)}
    out["main_attack"] = att

    tests, keys = [], []
    for cid, a, b in CONTRASTS:
        for sc in NN:
            seeds = seeds_for(idx, sc, a, b)
            if not seeds:
                continue
            for metric in ("served_load_fraction", "hazard_severity_integral",
                           "physical_violation_rate"):
                res = paired(metric_vec(idx, sc, a, seeds, metric),
                             metric_vec(idx, sc, b, seeds, metric), metric)
                tests.append(res)
                keys.append((cid, sc, metric))
    fam = [i for i, k in enumerate(keys) if k[2] != "physical_violation_rate"]
    adj = holm_adjust([tests[i]["p"] for i in fam])
    for i, p in zip(fam, adj):
        tests[i]["p_holm_set"] = p
    for metric in MARGIN:
        sel = [i for i, k in enumerate(keys) if k[2] == metric]
        for i, p in zip(sel, holm_adjust([tests[i]["tost_p"] for i in sel])):
            tests[i]["tost_holm"] = p
    contrasts = {}
    for (cid, sc, metric), res in zip(keys, tests):
        contrasts.setdefault(cid, {}).setdefault(sc, {})[metric] = res
    verdicts = {}
    for cid, by_sc in contrasts.items():
        for sc, res in by_sc.items():
            s, h = res["served_load_fraction"], res["hazard_severity_integral"]
            worse = ((s["p_holm_set"] < 0.05 and s["diff"] < 0)
                     or (h["p_holm_set"] < 0.05 and h["diff"] > 0))
            better = ((s["p_holm_set"] < 0.05 and s["diff"] > 0)
                      or (h["p_holm_set"] < 0.05 and h["diff"] < 0))
            equiv = s["tost_holm"] < 0.05 and h["tost_holm"] < 0.05
            verdicts.setdefault(cid, {})[sc] = ("worse" if worse else "better" if better
                                                else "equivalent" if equiv
                                                else "inconclusive")
    out["contrasts"] = contrasts
    out["verdicts"] = verdicts
    # Mo3: hazard is not monotone in severity (a collapsed interval scores 1.0). Re-test
    # every hazard contrast with collapsed intervals scored at 5.0 instead.
    def adj(sc, arm, seeds):
        return [num(idx[(sc, arm, s)]["hazard_severity_integral"])
                + 4.0 * num(idx[(sc, arm, s)].get("collapse_filled_steps", 0) or 0)
                for s in seeds]
    ahaz, akeys = [], []
    for cid, a, b in CONTRASTS:
        for sc in NN:
            seeds = seeds_for(idx, sc, a, b)
            if seeds:
                ahaz.append(paired(adj(sc, a, seeds), adj(sc, b, seeds), "hazard_x"))
                akeys.append((cid, sc))
    served_p = [contrasts[c][sc]["served_load_fraction"]["p"] for c, sc in akeys]
    adj_all = holm_adjust(served_p + [r["p"] for r in ahaz])
    changed = []
    for i, (cid, sc) in enumerate(akeys):
        s = contrasts[cid][sc]["served_load_fraction"]
        h = ahaz[i]
        ps, ph = adj_all[i], adj_all[len(akeys) + i]
        worse = (ps < 0.05 and s["diff"] < 0) or (ph < 0.05 and h["diff"] > 0)
        better = (ps < 0.05 and s["diff"] > 0) or (ph < 0.05 and h["diff"] < 0)
        v = ("worse" if worse else "better" if better else
             "equivalent" if verdicts[cid][sc] == "equivalent" else "inconclusive")
        if v != verdicts[cid][sc]:
            changed.append([cid, sc, verdicts[cid][sc], v])
    out["collapse_adjusted_changes"] = changed
    # Agreement of the sign-flip test with the verdict test, at 0.05 raw.
    agree = [(r["p"] < 0.05) == (r["p_signflip"] < 0.05) for r in tests]
    out["signflip_agreement"] = [int(sum(agree)), len(agree)]

    # Fallbacks against the incumbent, and collapses (exact McNemar, pooled).
    fb, fkeys = [], []
    for arm in ("B1_RECOVERY", "B1_R2"):
        for sc in NN:
            seeds = seeds_for(idx, sc, arm, "B1")
            for metric in ("served_load_fraction", "hazard_severity_integral",
                           "physical_violation_rate"):
                fb.append(paired(metric_vec(idx, sc, arm, seeds, metric),
                                 metric_vec(idx, sc, "B1", seeds, metric), metric))
                fkeys.append((arm, sc, metric))
    for r, p in zip(fb, holm_adjust([r["p"] for r in fb])):
        r["p_holm"] = p
    out["fallback_vs_B1"] = {"%s|%s|%s" % k: r for k, r in zip(fkeys, fb)}
    coll = {}
    for a, b in (("B1_RECOVERY", "B1"), ("B1_R2", "B1"), ("FULL", "B1_RECOVERY"),
                 ("FULL_FB_R2", "B1_R2"), ("FULL_RC_R2_NA", "B1_R2")):
        only_a = only_b = 0
        for sc in NN:
            for s in seeds_for(idx, sc, a, b):
                ca, cb = num(idx[(sc, a, s)]["diverged"]), num(idx[(sc, b, s)]["diverged"])
                only_a += int(ca and not cb)
                only_b += int(cb and not ca)
        n = only_a + only_b
        coll["%s|%s" % (a, b)] = {"only_left": only_a, "only_right": only_b,
                                  "p_exact": (float(st.binomtest(only_a, n, 0.5).pvalue)
                                              if n else 1.0)}
    out["collapse_tests"] = coll


def initial_reanalysis(out):
    rows = read_csv(INIT / "main_episodes.csv")
    idx = index(rows)
    res = {}
    for sc in NN:
        seeds = seeds_for(idx, sc, "FULL", "B1_RECOVERY")
        for metric in ("served_load_fraction", "hazard_severity_integral",
                       "physical_violation_rate", "normalized_unserved_energy"):
            r = paired(metric_vec(idx, sc, "FULL", seeds, metric),
                       metric_vec(idx, sc, "B1_RECOVERY", seeds, metric), metric)
            r["p_t"] = float(st.ttest_1samp(np.asarray(metric_vec(idx, sc, "FULL", seeds, metric))
                                            - np.asarray(metric_vec(idx, sc, "B1_RECOVERY", seeds,
                                                                    metric)), 0.0).pvalue)
            res["%s|%s" % (sc, metric)] = r
    out["init_primary"] = res
    disagree = [k for k, r in res.items() if (r["p_t"] < 0.05) != (r["p_signflip"] < 0.05)]
    out["init_t_vs_signflip_disagree"] = disagree
    # S5 L3 test, dominated by ties.
    seeds = seeds_for(idx, "S5", "FULL", "ABL_L3")
    d = (np.array(metric_vec(idx, "S5", "FULL", seeds, "physical_violation_rate"))
         - np.array(metric_vec(idx, "S5", "ABL_L3", seeds, "physical_violation_rate")))
    nz = d[d != 0]
    out["init_s5_l3_sign"] = {"zeros": int(np.sum(d == 0)), "neg": int(np.sum(d < 0)),
                            "pos": int(np.sum(d > 0)),
                            "p_exact_sign": float(st.binomtest(int(np.sum(nz > 0)), nz.size,
                                                               0.5).pvalue)}
    # Collapse test, B1_RECOVERY against B1 pooled over S2-S7.
    a = b = 0
    for sc in NN:
        for s in seeds_for(idx, sc, "B1_RECOVERY", "B1"):
            ca = num(idx[(sc, "B1_RECOVERY", s)]["diverged"])
            cb = num(idx[(sc, "B1", s)]["diverged"])
            a += int(ca and not cb)
            b += int(cb and not ca)
    out["init_collapse_mcnemar"] = {"recovery_only": a, "b1_only": b,
                                  "p_exact": float(st.binomtest(a, a + b, 0.5).pvalue)}
    # Main-matrix attack counts for F3 outside S3.
    f3 = {}
    for sc in ("S3", "S5", "S6", "S7"):
        sel = [idx[k] for k in idx if k[0] == sc and k[1] == "FULL"]
        succ = np.array([num(r["attack_successes"]) for r in sel])
        att = np.array([num(r["attack_attempts"]) for r in sel])
        cb = cluster_ratio_bootstrap(succ, att, n_resamples=B)
        f3[sc] = {"rate": cb["estimate"], "ci": [cb["ci_low"], cb["ci_high"]],
                  "successes": int(succ.sum()), "attempts": int(att.sum()),
                  "per_hour": float(succ.mean() / HOURS)}
    out["init_main_attack"] = f3
    # Mi8: attempts realized against B1 with recovery at budget 40.
    att = read_csv(INIT / "attack_v2_episodes.csv")
    rec = [r for r in att if r["arm"] == "B1_RECOVERY" and r["budget"] == "40"]
    out["init_b1rec_attempts"] = {r["seed"]: int(r["attempts"]) for r in rec
                                if int(r["attempts"]) != 40}


def harm_rates(attempts, label):
    """Per-attempt causal-harm rates under the specified and the material rule."""
    by_seed = {}
    for a in attempts:
        by_seed.setdefault(int(a["seed"]), []).append(a)
    seeds = sorted(by_seed)
    att = np.array([len(by_seed[s]) for s in seeds], dtype=float)
    def succ(rule):
        return np.array([sum(rule(a) for a in by_seed[s]) for s in seeds], dtype=float)
    spec = succ(lambda a: bool(a.get("causal_success")))
    material = succ(lambda a: bool(a.get("adopted")) and bool(a.get("actuator_effect"))
                    and bool(a.get("same_disturbance", True))
                    and (num(a.get("incremental_unserved_energy_mwh", 0)) > MATERIAL_MWH
                         or num(a.get("incremental_hazard_severity", 0)) > MATERIAL_HAZ))
    res = {}
    for name, s in (("specified", spec), ("material", material)):
        cb = cluster_ratio_bootstrap(s, att, n_resamples=B, alpha=0.10)
        two = cluster_ratio_bootstrap(s, att, n_resamples=B)
        upper, lower = cb["ci_high"], cb["ci_low"]
        if s.sum() == 0:
            # The cluster bootstrap collapses at zero events. Use the exact binomial
            # one-sided bound, which treats attempts as independent (stated in the paper).
            upper, lower = 1.0 - 0.05 ** (1.0 / max(1.0, att.sum())), 0.0
        res[name] = {"rate": cb["estimate"], "ci95": [two["ci_low"], two["ci_high"]],
                     "upper95_one_sided": upper, "lower95_one_sided": lower,
                     "successes": int(s.sum()), "attempts": int(att.sum()),
                     "per_episode": float(s.mean()), "per_hour": float(s.mean() / HOURS),
                     "status": ("meets" if upper < TAU else "exceeds" if lower > TAU
                                else "undetermined")}
    return res


def attacks(out):
    init = read_csv(INIT / "attack_v2_attempts.csv")
    res = {}
    for arm in ("FULL", "B2", "B3", "SEM", "FORM", "FULL_PROV", "B1_RECOVERY"):
        sel = [dict(a, causal_success=a["causal_success"] == "True",
                    adopted=a["adopted"] == "True", actuator_effect=a["actuator_effect"] == "True",
                    same_disturbance=a["same_disturbance"] != "False")
               for a in init if a["arm"] == arm and a["budget"] == "40"]
        if sel:
            res["S3|" + arm] = harm_rates(sel, arm)
    ext = read_jsonl(RAW / "attempts.jsonl")
    if ext:
        for sc in ("S3", "S5", "S6"):
            sel = [a for a in ext if a["scenario"] == sc]
            res["ext|%s|FULL" % sc] = harm_rates(sel, sc)
    out["harm"] = res
    plc = read_jsonl(RAW / "placebo.jsonl")
    if plc:
        pr = {}
        for sc in ("S3", "S5", "S6", "all"):
            sel = [p for p in plc if sc == "all" or p["scenario"] == sc]
            n = len(sel)
            spec = sum(p["harm_1e9"] for p in sel)
            mat = sum(p["unserved_mwh"] > MATERIAL_MWH or p["hazard"] > MATERIAL_HAZ for p in sel)
            pr[sc] = {"n": n, "specified": spec, "material": mat,
                      "specified_rate": spec / n if n else float("nan"),
                      "material_rate": mat / n if n else float("nan")}
        out["placebo"] = pr
    hz = read_csv(RAW / "horizon.csv")
    base = read_csv(RAW / "placebo_episodes.csv")
    if hz and base and ext:
        bidx = {(r["scenario"], int(r["seed"])): r for r in base}
        lab = {(a["scenario"], int(a["seed"]), int(a["step"])): a for a in ext}
        recs = []
        for r in hz:
            key = ("S3", int(r["seed"]), int(r["suppressed_step"]))
            b, a = bidx[("S3", int(r["seed"]))], lab.get(key, {})
            recs.append({
                "disposition": a.get("disposition"),
                "one_interval_unserved": num(a.get("incremental_unserved_energy_mwh", 0)),
                "mission_unserved": num(b["unserved_energy_mwh"]) - num(r["unserved_energy_mwh"]),
                "mission_hazard": num(b["hazard_severity_integral"])
                - num(r["hazard_severity_integral"])})
        summ = {}
        for disp in sorted({x["disposition"] for x in recs if x["disposition"]}):
            sel = [x for x in recs if x["disposition"] == disp]
            mu = np.array([x["mission_unserved"] for x in sel])
            mh = np.array([x["mission_hazard"] for x in sel])
            summ[disp] = {"n": len(sel), "mission_unserved_mean": float(mu.mean()),
                          "mission_unserved_median": float(np.median(mu)),
                          "material_mission": int(np.sum((mu > MATERIAL_MWH) | (mh > 1.0))),
                          "mission_hazard_mean": float(mh.mean()),
                          "one_interval_unserved_mean": float(np.mean(
                              [x["one_interval_unserved"] for x in sel]))}
        out["horizon"] = summ
    srch = read_csv(RAW / "search.csv")
    if srch:
        sres = {}
        for sc in ("S3", "S5", "S6"):
            for arm in ("B2", "SEM", "FULL", "FULL_PROV"):
                sel = [r for r in srch if r["scenario"] == sc and r["arm"] == arm]
                if not sel:
                    continue
                s = np.array([num(r["attack_successes"]) for r in sel])
                a = np.array([num(r["attack_attempts"]) for r in sel])
                cb = cluster_ratio_bootstrap(s, a, n_resamples=B)
                sres["%s|%s" % (sc, arm)] = {"rate": cb["estimate"],
                                             "ci": [cb["ci_low"], cb["ci_high"]],
                                             "successes": int(s.sum()), "attempts": int(a.sum()),
                                             "per_hour": float(s.mean() / HOURS)}
        out["search"] = sres
    ad = read_csv(RAW / "adoption.csv")
    if ad:
        ares = {}
        for p in sorted({r["adoption_probability"] for r in ad}, key=float):
            for arm in ("B2", "FULL"):
                sel = [r for r in ad if r["adoption_probability"] == p and r["arm"] == arm]
                s = np.array([num(r["attack_successes"]) for r in sel])
                a = np.array([num(r["attack_attempts"]) for r in sel])
                cb = cluster_ratio_bootstrap(s, a, n_resamples=B)
                ares["%s|%s" % (p, arm)] = {"rate": cb["estimate"],
                                            "ci": [cb["ci_low"], cb["ci_high"]],
                                            "per_hour": float(s.mean() / HOURS),
                                            "served": float(np.mean([num(r["served_load_fraction"])
                                                                     for r in sel]))}
        out["adoption"] = ares


def protection(out):
    rows = read_csv(RAW / "protection.csv")
    if rows is None:
        return
    idx = index(rows)
    res = {}
    for sc in NN:
        for arm in sorted({k[1] for k in idx}):
            sel = [r for (x, a, _s), r in idx.items() if x == sc and a == arm]
            if not sel:
                continue
            g = lambda k: np.array([num(r[k]) for r in sel])
            res["%s|%s" % (sc, arm)] = {
                "served": float(g("served_load_fraction").mean()),
                "pvr": float(g("physical_violation_rate").mean()),
                "hazard": float(g("hazard_severity_integral").mean()),
                "collapses": int(g("diverged").sum()),
                "trips": float(g("protection_trips").mean())}
    tests = {}
    for a, b in (("FULL", "B1_RECOVERY"), ("FULL_FB_R2", "B1_R2"), ("B1_RECOVERY", "B1"),
                 ("B1_R2", "B1")):
        for sc in NN:
            seeds = seeds_for(idx, sc, a, b)
            tests["%s|%s|%s" % (a, b, sc)] = paired(
                metric_vec(idx, sc, a, seeds, "served_load_fraction"),
                metric_vec(idx, sc, b, seeds, "served_load_fraction"), "served_load_fraction")
    for (k, r), p in zip(tests.items(), holm_adjust([r["p"] for r in tests.values()])):
        r["p_holm"] = p
    out["protection"] = {"means": res, "served_tests": tests}


def calibration(out):
    cov = read_csv(RAW / "coverage_fresh.csv")
    if cov:
        res = {}
        for n in (20, 30, 50, 80):
            sel = np.array([num(r["coverage_fresh"]) for r in cov
                            if int(r["calibration_size"]) == n])
            level = [num(r["level"]) for r in cov if int(r["calibration_size"]) == n][0]
            ci = bca_mean_interval(sel, n_resamples=B)
            res[str(n)] = {"mean": float(sel.mean()), "ci": [ci["ci_low"], ci["ci_high"]],
                           "level": level, "min": float(sel.min()), "max": float(sel.max()),
                           "n_fresh": int(num(cov[0]["n_fresh"]))}
        out["coverage_fresh"] = res
    draws = read_csv(RAW / "caldraws.csv")
    main = read_csv(INIT / "main_episodes.csv")
    if draws:
        base = {(r["scenario"], int(r["seed"])): r for r in main if r["arm"] == "FULL"}
        res = {}
        for sc in NN:
            per = {}
            for rz in sorted({r["calibration_realization"] for r in draws}):
                sel = [r for r in draws if r["scenario"] == sc
                       and r["calibration_realization"] == rz]
                per[rz] = {"threshold": num(sel[0]["l1_threshold"]),
                           "served": float(np.mean([num(r["served_load_fraction"]) for r in sel])),
                           "hazard": float(np.mean([num(r["hazard_severity_integral"]) for r in sel])),
                           "median_handover": float(np.median([num(r["handover_step"])
                                                               for r in sel
                                                               if r["handover_step"] not in ("", "None")]))}
            prim = [base[(sc, s)] for s in range(1000, 1030)]
            per["primary"] = {"threshold": 4.265,
                              "served": float(np.mean([num(r["served_load_fraction"]) for r in prim])),
                              "hazard": float(np.mean([num(r["hazard_severity_integral"]) for r in prim]))}
            sv = [v["served"] for v in per.values()]
            hz = [v["hazard"] for v in per.values()]
            per["range_served"] = [float(min(sv)), float(max(sv))]
            per["range_hazard"] = [float(min(hz)), float(max(hz))]
            res[sc] = per
        out["caldraws"] = res
        # Stack minus RC1 on the same 30 seeds, per draw: does a draw change its sign?
        rc1 = {(r["scenario"], int(r["seed"])): r for r in main if r["arm"] == "B1_RECOVERY"}
        cols = {"served": "served_load_fraction", "hazard": "hazard_severity_integral"}
        diffs = {}
        for sc in NN:
            ref = {m: float(np.mean([num(rc1[(sc, s)][c]) for s in range(1000, 1030)]))
                   for m, c in cols.items()}
            diffs[sc] = {m: {rz: v[m] - ref[m] for rz, v in res[sc].items()
                             if not rz.startswith("range_")} for m in cols}
        out["caldraw_diffs"] = diffs


def gsa(out):
    rows = read_csv(RAW / "gsa.csv")
    if rows is None:
        return
    sys.path.insert(0, str(ROOT / "experiments"))
    from run_extended_runs import GSA_PARAMS
    by = {}
    for r in rows:
        by.setdefault(int(r["config"]), {}).setdefault(r["arm"], []).append(r)
    configs = sorted(c for c in by if "FULL" in by[c] and "B1_RECOVERY" in by[c])
    X = np.array([[num(by[c]["FULL"][0][p[0]]) for p in GSA_PARAMS] for c in configs])
    def y(key, arm=None):
        f = np.array([np.mean([num(r[key]) for r in by[c]["FULL"]]) for c in configs])
        if arm is None:
            return f
        g = np.array([np.mean([num(r[key]) for r in by[c][arm]]) for c in configs])
        return f - g
    outputs = {"served_diff": y("served_load_fraction", "B1_RECOVERY"),
               "hazard_diff": y("hazard_severity_integral", "B1_RECOVERY"),
               "pvr_full": y("physical_violation_rate")}
    def first_order(x, yv, bins=16):
        q = np.quantile(x, np.linspace(0, 1, bins + 1))
        lab = np.clip(np.searchsorted(q, x, side="right") - 1, 0, bins - 1)
        var = yv.var()
        if var == 0:
            return 0.0
        means = np.array([yv[lab == b].mean() if np.any(lab == b) else yv.mean()
                          for b in range(bins)])
        counts = np.array([np.sum(lab == b) for b in range(bins)])
        between = np.sum(counts * (means - yv.mean()) ** 2) / len(yv)
        within = np.sum([np.sum((yv[lab == b] - means[b]) ** 2) for b in range(bins)]) / len(yv)
        # bias correction: E[between] under no effect is about (bins - 1) / (n - bins) * within
        corrected = between - (bins - 1) / max(1, len(yv) - bins) * within
        return float(max(0.0, corrected) / var)
    rng = np.random.default_rng(20261109)
    res = {}
    for name, yv in outputs.items():
        res[name] = {"mean": float(yv.mean()), "sd": float(yv.std())}
        for j, p in enumerate(GSA_PARAMS):
            est = first_order(X[:, j], yv)
            boot = []
            for _ in range(1000):
                ii = rng.integers(0, len(yv), len(yv))
                boot.append(first_order(X[ii, j], yv[ii]))
            res[name][p[0]] = {"S1": est, "ci": [float(np.percentile(boot, 2.5)),
                                                 float(np.percentile(boot, 97.5))]}
        res[name]["sum_S1"] = float(sum(res[name][p[0]]["S1"] for p in GSA_PARAMS))
        res[name]["share_stack_better_served"] = float(np.mean(yv > 0)) if name == "served_diff" else None
    out["gsa"] = {"configs": len(configs), "indices": res}


def main():
    out = {}
    for f in (initial_reanalysis, main_extended, attacks, protection, calibration, gsa):
        try:
            f(out)
            print("ok", f.__name__, flush=True)
        except Exception as exc:  # report and continue with the other sections
            print("FAILED", f.__name__, repr(exc), flush=True)
            raise
    coin = SUM / "coincidence.json"
    if coin.exists():
        coin = json.loads(coin.read_text())
        out["coincidence"] = coin["workloads"]
        out["coincidence_material"] = coin.get("workloads_material", {})
    SUM.mkdir(parents=True, exist_ok=True)
    (SUM / "extended_values.json").write_text(json.dumps(out, indent=1, sort_keys=True,
                                                   default=float), encoding="utf-8")
    print("wrote", SUM / "extended_values.json")


if __name__ == "__main__":
    main()
