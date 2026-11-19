"""Run corrected full-mission episodes under the frozen Phase-7 protocol.

Every row is one scenario, arm, and seed.  The runner enables the opt-in
post-handover continuation path, so an escalation does not censor service or hazard
outcomes.  It intentionally does not overwrite any legacy result.
"""

import argparse
import csv
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.frozen_config import canonical_hash, config_path
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS


ROOT = Path(__file__).resolve().parents[1]


def _plan_hash():
    return canonical_hash(config_path("final_experiment_plan.json"))


def run_episode(scenario, arm, seed, horizon, calibration):
    spec = replace(SCENARIOS[scenario], horizon=int(horizon))
    orchestrator = SASOrchestrator(
        GridEnv(spec, seed=int(seed)), ARMS[arm], calibration[0], seed=int(seed),
        continue_after_handover=True,
    )
    row = orchestrator.run()
    row.update({
        "scenario": scenario,
        "arm": arm,
        "seed": int(seed),
        "continue_after_handover": True,
        "handover_controller": "RECOVERY_CONTROLLER_V1",
        "step_duration_minutes": 5,
        "plan_hash": _plan_hash(),
    })
    return row


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3", "S4", "S5", "S6", "S7"])
    parser.add_argument("--arms", nargs="+", default=[
        "B1", "B1_RECOVERY", "B2", "B3", "FULL", "ABL_L1", "ABL_L2",
        "ABL_L3", "ABL_L4", "ABL_L5", "SEM", "FORM", "SHADOW_OFF",
        "SHADOW_LEX", "L2_BOUNDS", "L2_SEMANTIC", "FULL_PROV", "L5_DIGEST",
    ])
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--seed-stop", type=int, default=1029)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--calibration-profile", choices=("primary", "test"), default="primary")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results" / "precorrection_runs" / "raw" / "main_episodes.csv")
    args = parser.parse_args(argv)

    unknown_scenarios = sorted(set(args.scenarios) - set(SCENARIOS))
    unknown_arms = sorted(set(args.arms) - set(ARMS))
    if unknown_scenarios or unknown_arms:
        raise ValueError("unknown scenarios=%s arms=%s" % (unknown_scenarios, unknown_arms))
    if args.seed_stop < args.seed_start:
        raise ValueError("seed-stop must be at least seed-start")

    calibration = build_calibration(profile=args.calibration_profile)
    rows = [
        run_episode(scenario, arm, seed, args.horizon, calibration)
        for scenario in args.scenarios for arm in args.arms
        for seed in range(args.seed_start, args.seed_stop + 1)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote %d matched full-mission rows to %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
