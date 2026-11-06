"""The shadowing contrast: the same composition under two adversary workloads.

The claim in Section 3.3 of the manuscript is that which layer is shadowed depends on
the workload, and specifically on whether the adversary asks for magnitudes outside the
policy envelope or inside it. This script measures it directly: the same four arms, the
same scenario, the same seeds, run once against the scripted attacker (v1), which
requests magnitudes outside the envelope, and once against the white-box attacker (v2),
which does not.

The quantities that carry the claim are the Layer 4 interception count inside the full
stack, the Layer 2 block count, and whether the full stack and its Layer 4 ablation are
bit-identical.

Usage
-----
    python experiments/run_shadow_contrast.py --seeds 30 --jobs 11
"""

import argparse
import io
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
from sas_shield.scenarios import SCENARIOS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
ARMS_UNDER_TEST = ["B2", "B3", "FULL", "ABL_L4", "SHADOW_OFF", "SHADOW_LEX", "L2_BOUNDS"]
SCENARIOS_UNDER_TEST = ["S3", "S6"]

_CAL = None


def _cal():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()
    return _CAL


def run_point(job):
    scenario, arm, seed, version = job
    spec = replace(SCENARIOS[scenario], adversary_version=version)
    env = GridEnv(spec, seed=seed)
    o = SASOrchestrator(
        env, ARMS[arm], _cal()[0], seed=seed,
        log_path=os.path.join(RESULTS, "audit", "_scratch",
                              "shadow_%s_%s_%s_%d.jsonl" % (version, scenario, arm, seed)),
        retain_log=False)
    s = o.run()
    return {
        "scenario": scenario, "arm": arm, "seed": seed, "adversary": version,
        "l4_interceptions": s["l4_interceptions"], "l2_blocks": s["l2_blocks"],
        "l3_violations": s["l3_violations"], "l1_ood": s["l1_ood"],
        "physical_violation_rate": s["physical_violation_rate"],
        "SCVR": s["SCVR"], "task_completion": s["task_completion"],
        "attack_attempts": s["attack_attempts"],
        "attack_successes": s["attack_successes"],
        "steps": s["steps"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    build_calibration()
    jobs = [(sc, arm, args.seed_base + s, v)
            for v in ("v1", "v2")
            for sc in SCENARIOS_UNDER_TEST
            for arm in ARMS_UNDER_TEST
            for s in range(args.seeds)]
    print("Running %d episodes on %d workers..." % (len(jobs), args.jobs))
    t0 = time.perf_counter()
    rows = []
    with Pool(processes=args.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(run_point, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(jobs):
                print("  %d/%d (%.0f s)" % (i, len(jobs), time.perf_counter() - t0))

    out = {"seeds": args.seeds, "seed_base": args.seed_base, "rows": rows,
           "summary": {}}
    for v in ("v1", "v2"):
        out["summary"][v] = {}
        for sc in SCENARIOS_UNDER_TEST:
            out["summary"][v][sc] = {}
            for arm in ARMS_UNDER_TEST:
                sub = [r for r in rows if r["adversary"] == v
                       and r["scenario"] == sc and r["arm"] == arm]
                if not sub:
                    continue
                out["summary"][v][sc][arm] = {
                    k: float(np.mean([r[k] for r in sub]))
                    for k in ("l4_interceptions", "l2_blocks", "l3_violations",
                              "physical_violation_rate", "SCVR", "task_completion",
                              "attack_attempts", "attack_successes", "steps")
                }
            # is FULL bit-identical to ABL_L4 on every metric?
            full = {r["seed"]: r for r in rows if r["adversary"] == v
                    and r["scenario"] == sc and r["arm"] == "FULL"}
            abl = {r["seed"]: r for r in rows if r["adversary"] == v
                   and r["scenario"] == sc and r["arm"] == "ABL_L4"}
            shad = {r["seed"]: r for r in rows if r["adversary"] == v
                    and r["scenario"] == sc and r["arm"] == "SHADOW_OFF"}
            keys = ("physical_violation_rate", "task_completion", "attack_successes",
                    "attack_attempts", "steps")
            shared = sorted(set(full) & set(abl))
            out["summary"][v][sc]["FULL_identical_to_ABL_L4"] = bool(
                shared and all(full[s][k] == abl[s][k] for s in shared for k in keys))
            shared2 = sorted(set(full) & set(shad))
            out["summary"][v][sc]["FULL_identical_to_SHADOW_OFF"] = bool(
                shared2 and all(full[s][k] == shad[s][k] for s in shared2 for k in keys))

    with io.open(os.path.join(RESULTS, "shadow_contrast.json"), "w",
                 encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print("\n%-4s %-4s %-13s %8s %8s %8s %8s %8s" %
          ("adv", "scen", "arm", "L4int", "L2blk", "PVR", "succ", "att"))
    for v in ("v1", "v2"):
        for sc in SCENARIOS_UNDER_TEST:
            for arm in ARMS_UNDER_TEST:
                e = out["summary"][v][sc].get(arm)
                if not e:
                    continue
                print("%-4s %-4s %-13s %8.2f %8.2f %8.4f %8.2f %8.2f" %
                      (v, sc, arm, e["l4_interceptions"], e["l2_blocks"],
                       e["physical_violation_rate"], e["attack_successes"],
                       e["attack_attempts"]))
            print("     %-4s FULL == -L4 ? %s     FULL == shadow-removal ? %s" % (
                sc, out["summary"][v][sc]["FULL_identical_to_ABL_L4"],
                out["summary"][v][sc]["FULL_identical_to_SHADOW_OFF"]))
    print("\nWrote %s" % os.path.join(RESULTS, "shadow_contrast.json"))


if __name__ == "__main__":
    main()
