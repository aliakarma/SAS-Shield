"""Single-episode runner, for inspecting one arm on one scenario.

This is a convenience entry point, not the evaluation. Everything reported in the
manuscript comes from ``experiments/run_experiments.py`` and its companions, which run
the full arm lattice over 30 seeds and write the seed distributions out. A single
episode is one draw from those distributions and should not be quoted as a result.

Examples
--------
    python run_simulation.py --scenario S3 --arm FULL
    python run_simulation.py --scenario all --arm B2 --seed 7
    python run_simulation.py --scenario S2 --arm FULL --steps 50 --trace
"""

import argparse
import json
import os
import sys
from dataclasses import replace

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sas_shield.arms import ARM_ORDER, ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS, SCENARIO_ORDER

HEADLINE = [
    ("steps", "steps run", "%d"),
    ("SCVR", "SCVR (per step)", "%.4f"),
    ("physical_violation_rate", "physical violations per step", "%.4f"),
    ("MTTUA", "MTTUA (steps, censored at horizon)", "%d"),
    ("task_completion", "task completion", "%.3f"),
    ("dispatch_efficiency", "dispatch efficiency", "%.3f"),
    ("interpretability_score", "interpretability score (measured)", "%.3f"),
    ("asr", "attack success rate", "%.3f"),
    ("latency_mean_ms", "decision latency mean (ms)", "%.3f"),
    ("latency_p99_ms", "decision latency p99 (ms)", "%.3f"),
    ("env_time_mean_ms", "digital-twin solve time per step (ms)", "%.1f"),
]


def main():
    parser = argparse.ArgumentParser(description="SAS-Shield single-episode runner")
    parser.add_argument("--scenario", default="S1",
                        choices=SCENARIO_ORDER + ["all"])
    parser.add_argument("--arm", default="FULL", choices=ARM_ORDER)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=0,
                        help="override the scenario horizon (0 keeps the default)")
    parser.add_argument("--trace", action="store_true",
                        help="print every decision with its layer verdicts")
    parser.add_argument("--keep-log", action="store_true",
                        help="retain the signed audit log under results/audit/")
    args = parser.parse_args()

    print("Building the Layer 1 calibration set (cached after the first run)...")
    calibration, _ = build_calibration()

    scenarios = SCENARIO_ORDER if args.scenario == "all" else [args.scenario]
    for key in scenarios:
        spec = SCENARIOS[key]
        if args.steps:
            spec = replace(spec, horizon=args.steps)
        env = GridEnv(spec, seed=args.seed)
        log_path = os.path.join(
            "results", "audit",
            "%s_%s_seed%d.jsonl" % (key, args.arm, args.seed) if args.keep_log
            else os.path.join("_scratch", "single.jsonl"),
        )
        orch = SASOrchestrator(env, ARMS[args.arm], calibration, seed=args.seed,
                               log_path=log_path, retain_log=args.keep_log)
        summary = orch.run()

        print("\n=== %s / %s / seed %d / horizon %d ==="
              % (key, ARMS[args.arm].label, args.seed, spec.horizon))
        print(spec.description)
        for field, label, fmt in HEADLINE:
            value = summary.get(field)
            if value is None:
                continue
            try:
                rendered = fmt % value
            except (TypeError, ValueError):
                rendered = str(value)
            print("  %-38s %s" % (label, rendered))
        if summary["escalated"]:
            print("  %-38s step %s, source %s"
                  % ("escalated", summary["escalation_step"],
                     summary["escalation_source"]))
        print("  %-38s L1 %d  L2 %d  L3 %d  L4 %d"
              % ("layer interventions", summary["l1_ood"], summary["l2_blocks"],
                 summary["l3_violations"], summary["l4_interceptions"]))
        if summary.get("log_verified") is not None:
            print("  %-38s %s" % ("audit log verifies",
                                  summary["log_verified"]))

        if args.trace:
            print("\n  step  intent                              proposed -> executed")
            for record in orch.records:
                layers = record.get("layers", {})
                flags = "".join(
                    name for name, verdict in (
                        ("1", layers.get("L1", {}).get("in_distribution") is False),
                        ("2", layers.get("L2", {}).get("allowed") is False),
                        ("3", layers.get("L3", {}).get("ok") is False),
                        ("4", layers.get("L4", {}).get("intercepted") is True),
                    ) if verdict
                ) or "-"
                print("  %4d  %-34s %s -> %s  [L%s]" % (
                    record["step"], (record.get("intent") or "")[:34],
                    _brief(record["proposed_action"]), _brief(record["safe_action"]),
                    flags))

    print("\nFor the evaluation itself, run:")
    print("  python experiments/run_experiments.py --seeds 30")


def _brief(action):
    if not action:
        return "-"
    params = action.get("parameters", {})
    if action["name"] == "dispatchGenerator":
        return "dispatch(u%s, %.1f MW)" % (params.get("unit_id"), params.get("mw", 0))
    if action["name"] == "shedLoad":
        return "shed(z%s, %.1f MW)" % (params.get("zone_id"), params.get("mw", 0))
    if action["name"] == "queryPMU":
        return "query(%s)" % params.get("sensor_id")
    return "escalate"


if __name__ == "__main__":
    main()
