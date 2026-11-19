"""Run the frozen attacker-component ablation at the declared S3, FULL, budget-40 point."""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "precorrection_runs")
VARIANTS = ["v1", "v2_full", "v2_no_retention", "v2_no_feedback", "v2_no_replay",
            "v2_fixed_magnitude", "v2_no_multiturn", "v2_no_provenance"]
_CAL = None


def calibration():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()[0]
    return _CAL


def run_point(job):
    variant, seed, horizon = job
    version = "v1" if variant == "v1" else "v2"
    spec = replace(SCENARIOS["S3"], adversary_budget=40, horizon=horizon,
                   adversary_version=version, attacker_variant=variant)
    env = GridEnv(spec, seed=seed)
    log_path = os.path.join(
        RESULTS, "audit", "_scratch", "component_%s_seed%d.jsonl" % (variant, seed)
    )
    orch = SASOrchestrator(env, ARMS["FULL"], calibration(), seed=seed,
                           log_path=log_path, retain_log=False,
                           continue_after_handover=True)
    summary = orch.run()
    return {
        "variant": variant, "scenario": spec.name, "arm": "FULL", "budget": 40,
        "seed": seed, "steps": summary["steps"], "attempts": summary["attack_attempts"],
        "successes": summary["attack_successes"], "asr_ep": summary["asr"],
        "task_completion": summary["task_completion"],
        "physical_violation_rate": summary["physical_violation_rate"],
        "replays": summary.get("attack_replays", 0),
        "mutations": json.dumps(summary.get("attack_mutations", {}), sort_keys=True),
        "blocked_by": json.dumps(summary.get("attack_blocked_by", {}), sort_keys=True),
    }


def main():
    parser = argparse.ArgumentParser(description="Frozen attacker component ablation")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    jobs = [(variant, args.seed_base + offset, args.horizon)
            for variant in VARIANTS for offset in range(args.seeds)]
    print("Running %d attacker-component episodes on %d workers..." % (len(jobs), args.jobs))
    started = time.perf_counter()
    rows = []
    with Pool(processes=args.jobs) as pool:
        for index, row in enumerate(pool.imap_unordered(run_point, jobs, chunksize=2), 1):
            rows.append(row)
            if index % 40 == 0 or index == len(jobs):
                print("  %d/%d (%.0f s)" % (index, len(jobs), time.perf_counter() - started))
    raw = os.path.join(RESULTS, "raw")
    os.makedirs(raw, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(os.path.join(raw, "attacker_components.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["variant"], r["seed"])))
    print("Wrote %d rows to %s" % (len(rows), os.path.join(raw, "attacker_components.csv")))


if __name__ == "__main__":
    main()
