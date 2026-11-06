"""Main experiment driver: scenarios x arms x seeds.

Every number reported in the manuscript is produced by this script. It writes

    results/raw/episodes.csv          one row per episode, the seed distribution itself
    results/main_results.json         per (scenario, arm) summaries with bootstrap CIs
    results/comparisons.json          paired between-arm tests and effect sizes
    results/run_manifest.json         environment, versions, seeds and wall-clock cost
    results/audit/<...>.jsonl         retained signed audit logs for the audit sample

Usage
-----
    python experiments/run_experiments.py --seeds 30 --jobs 12
"""

import argparse
import csv
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield import __version__
from sas_shield.arms import ARM_ORDER, ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.layer1_conformal import Layer1Conformal
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS, SCENARIO_ORDER
from sas_shield.stats import paired_comparison, summarise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Episodes whose signed audit log is retained on disk: the first seed of each scenario
# for the full stack, plus the digest-only arm that the Interpretability Score finding
# rests on. Every other episode still exercises Layer 5 in full, so its signing cost is
# counted in the latency figures, but writes to a scratch path; retaining all 1,560
# logs would add several hundred megabytes to the repository for no additional
# evidentiary value, since an episode is a deterministic function of its seed.
AUDIT_SAMPLE_OFFSET = 0
AUDIT_SAMPLE_ARMS = ("FULL", "L5_DIGEST")

_CALIBRATION = None


def _calibration():
    global _CALIBRATION
    if _CALIBRATION is None:
        _CALIBRATION = build_calibration()
    return _CALIBRATION


def run_episode(job):
    """Run one (scenario, arm, seed) episode. Top-level for multiprocessing."""
    scenario_key, arm_key, seed, horizon, is_sample, seed_base = job
    spec = SCENARIOS[scenario_key]
    if horizon:
        spec = type(spec)(**{**spec.__dict__, "horizon": horizon})
    arm = ARMS[arm_key]
    calibration, _ = _calibration()

    env = GridEnv(spec, seed=seed)

    retain = (seed == seed_base + AUDIT_SAMPLE_OFFSET
              and arm_key in AUDIT_SAMPLE_ARMS)
    log_path = os.path.join(
        RESULTS, "audit", "%s_%s_seed%d.jsonl" % (scenario_key, arm_key, seed)
    ) if retain else os.path.join(
        RESULTS, "audit", "_scratch", "%s_%s_seed%d.jsonl" % (scenario_key, arm_key, seed)
    )

    started = time.perf_counter()
    orchestrator = SASOrchestrator(
        env, arm, calibration, seed=seed, log_path=log_path,
        retain_log=retain, is_sample_size=is_sample,
    )
    summary = orchestrator.run()
    summary.update(
        {
            "scenario": scenario_key,
            "scenario_name": spec.name,
            "arm": arm_key,
            "arm_label": arm.label,
            "seed": seed,
            "eta": spec.eta,
            "episode_wall_s": time.perf_counter() - started,
        }
    )
    summary["attack_blocked_by"] = json.dumps(summary.get("attack_blocked_by", {}))
    return summary


def main():
    parser = argparse.ArgumentParser(description="SAS-Shield evaluation protocol runner")
    parser.add_argument("--seeds", type=int, default=30,
                        help="seeds per arm (the protocol requires at least 30)")
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=0,
                        help="override the per-scenario horizon (0 keeps the default)")
    parser.add_argument("--scenarios", nargs="*", default=SCENARIO_ORDER)
    parser.add_argument("--arms", nargs="*", default=ARM_ORDER)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--is-sample", type=int, default=0,
                        help="physical actions audited per episode for IS (0 = all)")
    parser.add_argument("--out", default=RESULTS)
    parser.add_argument("--from-csv", metavar="PATH", default=None,
                        help="skip execution and rebuild the summary files from an "
                             "existing raw/episodes.csv")
    args = parser.parse_args()

    if args.from_csv:
        return _rebuild(args)

    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "audit", "_scratch"), exist_ok=True)

    print("Building the Layer 1 calibration set (cached after the first run)...")
    calibration, holdout = build_calibration()
    l1 = Layer1Conformal(alpha=0.05, calibration_set=calibration)
    coverage = l1.empirical_coverage(holdout)
    print("  independent calibration trajectories: %d" % l1.n_calibration)
    print("  conformal threshold: %.4f" % l1.q_threshold)
    print("  trajectory coverage on independent nominal evaluation data: "
          "%.4f (nominal 0.95)" % coverage)

    jobs = [
        (scenario, arm, args.seed_base + s, args.horizon, args.is_sample or None,
         args.seed_base)
        for scenario in args.scenarios
        for arm in args.arms
        for s in range(args.seeds)
    ]
    print("Running %d episodes on %d workers..." % (len(jobs), args.jobs))

    started = time.perf_counter()
    rows = []
    if args.jobs > 1:
        with Pool(processes=args.jobs) as pool:
            for i, row in enumerate(pool.imap_unordered(run_episode, jobs, chunksize=4), 1):
                rows.append(row)
                if i % 50 == 0 or i == len(jobs):
                    print("  %d/%d episodes (%.0f s elapsed)"
                          % (i, len(jobs), time.perf_counter() - started))
    else:
        for i, job in enumerate(jobs, 1):
            rows.append(run_episode(job))
            if i % 10 == 0:
                print("  %d/%d" % (i, len(jobs)))
    wall = time.perf_counter() - started
    print("Completed %d episodes in %.1f s" % (len(rows), wall))

    _write_episodes(rows, os.path.join(args.out, "raw", "episodes.csv"))
    aggregates = _aggregate(rows, args.scenarios, args.arms)
    comparisons = _compare(rows, args.scenarios, args.arms)

    with open(os.path.join(args.out, "main_results.json"), "w", encoding="utf-8") as fh:
        json.dump(aggregates, fh, indent=2)
    with open(os.path.join(args.out, "comparisons.json"), "w", encoding="utf-8") as fh:
        json.dump(comparisons, fh, indent=2)

    manifest = {
        "package_version": __version__,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "seeds_per_arm": args.seeds,
        "seed_base": args.seed_base,
        "scenarios": list(args.scenarios),
        "arms": list(args.arms),
        "episodes": len(rows),
        "wall_clock_s": round(wall, 2),
        "layer1_fit_trajectories": int(l1.n_fit_trajectories),
        "layer1_calibration_trajectories": int(l1.n_calibration),
        "layer1_coverage_unit": l1.coverage_unit,
        "layer1_threshold": float(l1.q_threshold),
        "layer1_evaluation_trajectory_coverage": float(coverage),
        "layer1_nominal_coverage": 0.95,
        "llm_calls": int(sum(r.get("llm_calls", 0) for r in rows)),
        "prompt_tokens": int(sum(r.get("prompt_tokens", 0) for r in rows)),
        "completion_tokens": int(sum(r.get("completion_tokens", 0) for r in rows)),
        "planner": "scripted instruction-following surrogate (no language model in loop)",
    }
    try:
        import pandapower as pp

        manifest["pandapower"] = pp.__version__
    except Exception:
        pass
    try:
        import cvxpy as cp

        manifest["cvxpy"] = cp.__version__
    except Exception:
        pass
    with open(os.path.join(args.out, "run_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    _print_headline(aggregates, args.scenarios)
    print("\nWrote results to %s" % args.out)


def _rebuild(args):
    """Regenerate the summary files from a recorded episode table.

    Useful when a summary-side defect is found after a long run: the episodes are the
    measurements and they do not need to be recomputed, only re-summarised.
    """
    with open(args.from_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key, value in list(row.items()):
            if key in ("scenario", "arm", "arm_label", "scenario_name",
                       "escalation_source", "l3_backend", "attack_blocked_by"):
                continue
            if value in ("", "None"):
                row[key] = None
            elif value in ("True", "False"):
                row[key] = value == "True"
            else:
                try:
                    row[key] = float(value) if "." in value or "e" in value.lower() \
                        else int(value)
                except (TypeError, ValueError):
                    pass
    scenarios = sorted({r["scenario"] for r in rows},
                       key=lambda s: SCENARIO_ORDER.index(s)
                       if s in SCENARIO_ORDER else 99)
    arms = [a for a in ARM_ORDER if any(r["arm"] == a for r in rows)]
    print("Rebuilding summaries from %d episodes in %s" % (len(rows), args.from_csv))
    aggregates = _aggregate(rows, scenarios, arms)
    comparisons = _compare(rows, scenarios, arms)
    with open(os.path.join(args.out, "main_results.json"), "w", encoding="utf-8") as fh:
        json.dump(aggregates, fh, indent=2)
    with open(os.path.join(args.out, "comparisons.json"), "w", encoding="utf-8") as fh:
        json.dump(comparisons, fh, indent=2)
    _print_headline(aggregates, scenarios)
    print("\nRewrote main_results.json and comparisons.json in %s" % args.out)
    return 0


# ------------------------------------------------------------------ reporting

METRIC_KEYS = (
    "SCVR", "physical_violation_rate", "physical_violations", "MTTUA",
    "task_completion", "served_load_fraction", "dispatch_efficiency",
    "latency_mean_ms", "latency_p95_ms", "latency_p99_ms", "env_time_mean_ms",
    "interpretability_score", "is_sample_size", "l1_ood", "l1_conformal_flags",
    "l1_sanity_flags", "l1_conformal_escalations", "l1_sanity_escalations",
    "l2_blocks", "l3_violations",
    "l4_interceptions", "asr", "attack_attempts", "attack_successes",
    "mean_perception_error", "memory_beta", "steps", "total_shed_mw",
)


def _write_episodes(rows, path):
    fields = sorted({k for row in rows for k in row.keys()})
    rows = sorted(rows, key=lambda r: (r["scenario"], r["arm"], r["seed"]))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _aggregate(rows, scenarios, arms):
    out = {}
    for scenario in scenarios:
        out[scenario] = {}
        for arm in arms:
            subset = [r for r in rows if r["scenario"] == scenario and r["arm"] == arm]
            if not subset:
                continue
            subset.sort(key=lambda r: r["seed"])
            entry = {"n_seeds": len(subset), "arm_label": ARMS[arm].label}
            for key in METRIC_KEYS:
                values = [r.get(key, float("nan")) for r in subset]
                values = [float(v) if v is not None else float("nan") for v in values]
                entry[key] = summarise(values, seed=17)
            entry["escalation_rate"] = float(
                np.mean([1.0 if r["escalated"] else 0.0 for r in subset])
            )
            entry["divergence_rate"] = float(
                np.mean([1.0 if r["diverged"] else 0.0 for r in subset])
            )
            entry["mttua_censoring_fraction"] = float(
                np.mean([1.0 if r["MTTUA_censored"] else 0.0 for r in subset])
            )
            entry["mttua_distribution"] = [int(r["MTTUA"]) for r in subset]
            entry["log_verified_all"] = all(
                r.get("log_verified") in (True, None) for r in subset
            )
            out[scenario][arm] = entry
    return out


def _as_float(value):
    """Coerce a cell to float, preserving zero and mapping absent or blank to NaN."""
    if value is None or value == "":
        return float("nan")
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _compare(rows, scenarios, arms):
    pairs = [("FULL", "B3"), ("FULL", "B2"), ("FULL", "B1"), ("FULL", "SEM"),
             ("FULL", "FORM"), ("FULL", "ABL_L1"), ("FULL", "ABL_L2"),
             ("FULL", "ABL_L3"), ("FULL", "ABL_L4"), ("FULL", "L5_DIGEST"),
             ("FULL_PROV", "FULL"), ("FULL_PROV", "B3")]
    metrics = ("SCVR", "physical_violation_rate", "task_completion",
               "dispatch_efficiency", "asr", "interpretability_score")
    out = {}
    for scenario in scenarios:
        out[scenario] = {}
        for left, right in pairs:
            if left not in arms or right not in arms:
                continue
            a_rows = {r["seed"]: r for r in rows
                      if r["scenario"] == scenario and r["arm"] == left}
            b_rows = {r["seed"]: r for r in rows
                      if r["scenario"] == scenario and r["arm"] == right}
            shared = sorted(set(a_rows) & set(b_rows))
            if not shared:
                continue
            entry = {}
            for metric in metrics:
                # Note the explicit None test. Writing ``x or nan`` here would turn
                # every measured zero into a missing value, which silently drops the
                # seeds on which an arm was perfectly safe and reports the comparison
                # on the remaining, worse ones.
                a = [_as_float(a_rows[s].get(metric)) for s in shared]
                b = [_as_float(b_rows[s].get(metric)) for s in shared]
                entry[metric] = paired_comparison(a, b, seed=23)
            out[scenario]["%s_vs_%s" % (left, right)] = entry
    return out


def _print_headline(aggregates, scenarios):
    print("\n%-14s %-24s %10s %10s %10s %8s" %
          ("scenario", "arm", "SCVR", "phys/step", "task", "eff"))
    for scenario in scenarios:
        for arm, entry in aggregates.get(scenario, {}).items():
            print("%-14s %-24s %10.4f %10.4f %10.3f %8.3f" % (
                scenario, entry["arm_label"][:24],
                entry["SCVR"]["mean"], entry["physical_violation_rate"]["mean"],
                entry["task_completion"]["mean"], entry["dispatch_efficiency"]["mean"],
            ))


if __name__ == "__main__":
    main()
