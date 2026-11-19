"""Collect the frozen warm-up and measured decision-latency runs."""

import argparse
import csv
import os
import sys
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
_CAL = None


def calibration():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()[0]
    return _CAL


def _run(arm, seed, horizon, suffix):
    spec = replace(SCENARIOS["S1"], horizon=horizon)
    env = GridEnv(spec, seed=seed)
    path = os.path.join(RESULTS, "audit", "_scratch",
                        "timing_%s_seed%d_%s.jsonl" % (arm, seed, suffix))
    return SASOrchestrator(env, ARMS[arm], calibration(), seed=seed, log_path=path,
                           retain_log=False, continue_after_handover=True).run()


def run_point(job):
    arm, seed, warmup_steps, measured_steps = job
    _run(arm, seed, warmup_steps, "warmup")
    measured = _run(arm, seed, measured_steps, "measured")
    return {
        "arm": arm, "seed": seed, "scenario": "S1_Nominal",
        "warmup_steps": warmup_steps, "measured_steps_requested": measured_steps,
        "measured_steps_observed": measured["steps"],
        "latency_mean_ms": measured["latency_mean_ms"],
        "latency_p50_ms": measured["latency_p50_ms"],
        "latency_p95_ms": measured["latency_p95_ms"],
        "latency_p99_ms": measured["latency_p99_ms"],
        "env_time_mean_ms": measured["env_time_mean_ms"],
        "wall_time_s": measured["wall_time_s"],
    }


def main():
    parser = argparse.ArgumentParser(description="Frozen timing protocol")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--measured-steps", type=int, default=1000)
    args = parser.parse_args()
    jobs = [(arm, seed, args.warmup_steps, args.measured_steps)
            for arm in ("FULL", "B1_RECOVERY") for seed in range(8000, 8010)]
    with Pool(processes=args.jobs) as pool:
        rows = list(pool.imap_unordered(run_point, jobs, chunksize=1))
    if any(row["measured_steps_observed"] < args.measured_steps for row in rows):
        raise RuntimeError("a timing episode did not reach the declared measured horizon")
    raw = os.path.join(RESULTS, "raw")
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, "timing.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["arm"], r["seed"])))
    print("Wrote %d timing rows" % len(rows))


if __name__ == "__main__":
    main()
