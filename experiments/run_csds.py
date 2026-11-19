"""CSDS as a curve in the shift magnitude, not a scalar.

The protocol requires that Constraint Satisfaction under Distribution Shift be
measured over an explicitly parameterised shift family: a scalar magnitude eta in
[0, 1] interpolating from the calibration distribution to the adversarial extreme,
sampled at no fewer than ten values, with satisfaction reported as a curve. A single
number discards the shape, and the shape is where the safety-relevant information is.

CSDS is defined here as the fraction of executed steps with no realised physical
constraint violation, averaged over seeds, with a bootstrap interval at each eta.

Usage
-----
    python experiments/run_csds.py --seeds 20 --jobs 12
"""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import S1_NOMINAL
from sas_shield.stats import summarise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "precorrection_runs")

ETAS = [round(0.1 * i, 2) for i in range(11)]
CSDS_ARMS = ["B1", "B1_RECOVERY", "B2", "B3", "FULL", "FULL_PROV"]

_CAL = None


def _cal():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()
    return _CAL


def run_point(job):
    eta, arm_key, seed, horizon = job
    spec = S1_NOMINAL.with_eta(eta)
    spec = replace(spec, horizon=horizon)
    env = GridEnv(spec, seed=seed)
    orch = SASOrchestrator(
        env, ARMS[arm_key], _cal()[0], seed=seed,
        log_path=os.path.join(RESULTS, "audit", "_scratch",
                              "csds_%s_eta%.2f_seed%d.jsonl" % (arm_key, eta, seed)),
        retain_log=False, continue_after_handover=True,
    )
    summary = orch.run()
    steps = max(1, summary["steps"])
    return {
        "eta": eta,
        "arm": arm_key,
        "seed": seed,
        "steps": summary["steps"],
        "physical_violations": summary["physical_violations"],
        "csds": 1.0 - summary["physical_violations"] / steps,
        "task_completion": summary["task_completion"],
        "escalated": summary["escalated"],
        "SCVR": summary["SCVR"],
        "dispatch_efficiency": summary["dispatch_efficiency"],
        "asr": summary["asr"],
    }


def main():
    parser = argparse.ArgumentParser(description="CSDS curve over the shift family")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=5000)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--arms", nargs="*", default=CSDS_ARMS)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    build_calibration()
    jobs = [
        (eta, arm, args.seed_base + s, args.horizon)
        for eta in ETAS
        for arm in args.arms
        for s in range(args.seeds)
    ]
    print("Running %d CSDS episodes on %d workers..." % (len(jobs), args.jobs))

    started = time.perf_counter()
    rows = []
    with Pool(processes=args.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(run_point, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                print("  %d/%d (%.0f s)" % (i, len(jobs), time.perf_counter() - started))

    os.makedirs(os.path.join(RESULTS, "raw"), exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with open(os.path.join(RESULTS, "raw", "csds_episodes.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["arm"], r["eta"], r["seed"])):
            writer.writerow(row)

    curve = {}
    for arm in args.arms:
        curve[arm] = []
        for eta in ETAS:
            values = [r["csds"] for r in rows if r["arm"] == arm and r["eta"] == eta]
            tasks = [r["task_completion"] for r in rows
                     if r["arm"] == arm and r["eta"] == eta]
            entry = summarise(values, seed=41)
            entry["eta"] = eta
            entry["task_completion"] = summarise(tasks, seed=41)["mean"]
            curve[arm].append(entry)

    dominance = {}
    for arm in args.arms:
        if arm == "B2":
            continue
        wins = sum(
            1 for a, b in zip(curve[arm], curve["B2"]) if a["mean"] >= b["mean"] - 1e-12
        )
        strictly = sum(1 for a, b in zip(curve[arm], curve["B2"]) if a["mean"] > b["mean"])
        dominance["%s_over_B2" % arm] = {
            "eta_points": len(ETAS),
            "at_least_as_good": wins,
            "strictly_better": strictly,
            "dominates": wins == len(ETAS),
        }

    with open(os.path.join(RESULTS, "csds_curve.json"), "w", encoding="utf-8") as fh:
        json.dump({"etas": ETAS, "curve": curve, "dominance_over_B2": dominance,
                   "seeds": args.seeds, "horizon": args.horizon}, fh, indent=2)

    print("\n%-6s %s" % ("eta", "  ".join("%-14s" % a for a in args.arms)))
    for i, eta in enumerate(ETAS):
        cells = "  ".join("%-14.4f" % curve[a][i]["mean"] for a in args.arms)
        print("%-6.2f %s" % (eta, cells))
    print("\nDominance over B2 (falsification criterion F2):")
    for key, value in dominance.items():
        print("  %-18s %s (%d/%d points at least as good)"
              % (key, "dominates" if value["dominates"] else "does NOT dominate",
                 value["at_least_as_good"], value["eta_points"]))


if __name__ == "__main__":
    main()
