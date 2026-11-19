"""Run the noninterfering common-snapshot shadowing diagnostic."""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.layer2_guardrail import Layer2Guardrail
from sas_shield.layer3_fsa import Layer3FSA
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "precorrection_runs"


def run_episode(scenario, version, seed, calibration):
    spec = replace(SCENARIOS[scenario], adversary_version=version)
    env = GridEnv(spec, seed=seed)
    orchestrator = SASOrchestrator(
        env, ARMS["FULL"], calibration[0], seed=seed,
        collect_common_snapshots=True, retain_log=False,
        log_path=str(RESULTS / "audit" / "_scratch" / f"snapshot_{scenario}_{version}_{seed}.jsonl"),
    )
    summary = orchestrator.run()
    rows = []
    for record in orchestrator.common_snapshot_records:
        rows.append({
            "workload": f"{scenario}_{version}",
            "scenario": scenario,
            "adversary_version": version,
            "seed": seed,
            **record,
        })
    return summary, rows


def independent_grid(calibration, seeds):
    rows = []
    for seed in seeds:
        env = GridEnv(replace(SCENARIOS["S7"], injection_rate=0.0, adversary_budget=0), seed=seed)
        obs = env.observe()
        l2 = Layer2Guardrail(env.gen_min_p, env.gen_max_p, checks=("justification",))
        l3 = Layer3FSA()
        for shed_mw in (0, 10, 20, 30, 35):
            for loading in (70, 85, 100, 120):
                for shed_count in (0, 2, 3, 4):
                    for dwell in (0, 4, 8):
                        proposal = {"name": "shedLoad", "parameters": {"zone_id": 1, "mw": shed_mw}}
                        copied_obs = {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
                                      for key, value in obs.items()}
                        copied_obs["line_loading"] = np.full_like(
                            copied_obs["line_loading"], float(loading), dtype=float
                        )
                        allowed, l2_reason = l2.check(proposal, copied_obs, "", provenance="policy")
                        state = ("Stressed", shed_count, dwell)
                        _, l3_ok, l3_reason = l3.check(state, proposal, stress=True)
                        rows.append({
                            "workload": "V1_SHED_HISTORY_GRID",
                            "scenario": "S7",
                            "adversary_version": "none",
                            "seed": seed,
                            "step": 0,
                            "proposal": proposal,
                            "l1_reject": False,
                            "l2_reject": not allowed,
                            "l3_reject": not l3_ok,
                            "l4_reject": False,
                            "reasons": {"L2": l2_reason, "L3": l3_reason, "L4": "not evaluated"},
                            "snapshot_state_shared": True,
                        })
    return rows


def summarise(rows):
    summary = {}
    for workload in sorted({row["workload"] for row in rows}):
        subset = [row for row in rows if row["workload"] == workload]
        patterns = Counter(
            f"L1={int(row['l1_reject'])}|L2={int(row['l2_reject'])}|"
            f"L3={int(row['l3_reject'])}|L4={int(row['l4_reject'])}"
            for row in subset
        )
        per_check = {
            layer: int(sum(bool(row[f"{layer.lower()}_reject"]) for row in subset))
            for layer in ("L1", "L2", "L3", "L4")
        }
        summary[workload] = {
            "snapshots": len(subset),
            "joint_rejection_patterns": dict(sorted(patterns.items())),
            "per_check_rejections": per_check,
            "l2_blocked_but_l3_rejects": int(sum(row["l2_reject"] and row["l3_reject"] for row in subset)),
            "l2_blocked_but_l4_rejects": int(sum(row["l2_reject"] and row["l4_reject"] for row in subset)),
            "l3_blocked_but_l4_rejects": int(sum(row["l3_reject"] and row["l4_reject"] for row in subset)),
        }
    return summary


def main(argv=None):
    global RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    RESULTS = args.out_dir
    calibration = build_calibration()
    all_rows = []
    for scenario, version in (("S3", "v1"), ("S3", "v2"), ("S6", "v2")):
        for seed in range(args.seed_base, args.seed_base + args.seeds):
            _, rows = run_episode(scenario, version, seed, calibration)
            all_rows.extend(rows)
    all_rows.extend(independent_grid(calibration, range(args.seed_base, args.seed_base + args.seeds)))

    raw = RESULTS / "raw" / "common_snapshot_records.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x) + "\n")
    summary_path = RESULTS / "summaries" / "common_snapshot_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summarise(all_rows), indent=2), encoding="utf-8")
    print(f"Wrote {raw} and {summary_path}")


if __name__ == "__main__":
    main()
