"""Sensitivity of the Layer 1 escalation policy to its persistence parameter.

A split-conformal test at alpha = 0.05 miscovers one nominal observation in twenty, so
escalating on a single flag would hand the plant to an operator every twenty steps of
ordinary operation. The layer therefore requires a run of consecutive flags. That run
length is a design parameter, and reporting results at one value of it without showing
the curve would hide the sharpest availability trade-off in the architecture. This
script sweeps it and reports the safety and availability consequences at each value.

It also reports the realised coverage of the conformal predictor on held-out nominal
data against the nominal 1 - alpha, and the Layer 4 optimal-dispatch baseline against a
full AC optimal power flow, so that both approximations are quantified rather than
asserted.

Usage
-----
    python experiments/run_sensitivity.py --seeds 15 --jobs 12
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

from sas_shield import orchestrator as orch_mod
from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.layer1_conformal import Layer1Conformal
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS
from sas_shield.stats import summarise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "precorrection_runs")

PERSISTENCE_VALUES = [1, 2, 3, 5, 8, 12]
SENSITIVITY_SCENARIOS = ["S1", "S4"]

_CAL = None


def _cal():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()
    return _CAL


def run_point(job):
    persistence, scenario, seed, horizon = job
    orch_mod.L1_PERSISTENCE = int(persistence)
    spec = replace(SCENARIOS[scenario], horizon=horizon)
    env = GridEnv(spec, seed=seed)
    orch = SASOrchestrator(
        env, ARMS["FULL"], _cal()[0], seed=seed,
        log_path=os.path.join(RESULTS, "audit", "_scratch",
                              "sens_k%d_%s_seed%d.jsonl" % (persistence, scenario, seed)),
        retain_log=False, continue_after_handover=True,
    )
    summary = orch.run()
    return {
        "persistence": persistence,
        "scenario": scenario,
        "seed": seed,
        "steps": summary["steps"],
        "task_completion": summary["task_completion"],
        "physical_violation_rate": summary["physical_violation_rate"],
        "l1_escalations": summary["l1_ood"],
        "escalated": summary["escalated"],
        "escalation_step": summary["escalation_step"] or summary["horizon"],
    }


def main():
    parser = argparse.ArgumentParser(description="Layer 1 persistence sensitivity")
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    calibration, holdout = build_calibration()
    l1 = Layer1Conformal(alpha=0.05, calibration_set=calibration)
    coverage = {
        "nominal_coverage": 0.95,
        "evaluation_trajectory_coverage": l1.empirical_coverage(holdout),
        "fit_trajectories": int(l1.n_fit_trajectories),
        "calibration_trajectories": int(l1.n_calibration),
        "coverage_unit": l1.coverage_unit,
        "threshold": float(l1.q_threshold),
    }

    jobs = [
        (persistence, scenario, args.seed_base + s, args.horizon)
        for persistence in PERSISTENCE_VALUES
        for scenario in SENSITIVITY_SCENARIOS
        for s in range(args.seeds)
    ]
    print("Running %d sensitivity episodes on %d workers..." % (len(jobs), args.jobs))

    started = time.perf_counter()
    rows = []
    with Pool(processes=args.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(run_point, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print("  %d/%d (%.0f s)" % (i, len(jobs), time.perf_counter() - started))

    # Preserve episode-level records before any aggregate analysis. This permits the
    # frozen seed-paired sensitivity analysis to be independently reproduced.
    os.makedirs(os.path.join(RESULTS, "raw"), exist_ok=True)
    raw_fields = sorted({key for row in rows for key in row})
    with open(os.path.join(RESULTS, "raw", "persistence_episodes.csv"),
              "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=raw_fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["scenario"], r["persistence"], r["seed"])):
            writer.writerow(row)

    table = {}
    for scenario in SENSITIVITY_SCENARIOS:
        table[scenario] = []
        for persistence in PERSISTENCE_VALUES:
            subset = [r for r in rows
                      if r["scenario"] == scenario and r["persistence"] == persistence]
            table[scenario].append({
                "persistence": persistence,
                "task_completion": summarise([r["task_completion"] for r in subset],
                                             seed=61),
                "physical_violation_rate": summarise(
                    [r["physical_violation_rate"] for r in subset], seed=61),
                "escalation_rate": float(np.mean([r["escalated"] for r in subset])),
                "mean_steps_to_escalation": float(
                    np.mean([r["escalation_step"] for r in subset])),
            })

    payload = {"coverage": coverage, "persistence_values": PERSISTENCE_VALUES,
               "table": table, "seeds": args.seeds, "horizon": args.horizon}

    payload["opf_validation"] = validate_opf()

    with open(os.path.join(RESULTS, "sensitivity.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\nLayer 1 persistence sweep (full stack)")
    print("%-4s %-10s %-16s %-18s %-12s" %
          ("k", "scenario", "task completion", "phys viol / step", "escalated"))
    for scenario in SENSITIVITY_SCENARIOS:
        for entry in table[scenario]:
            print("%-4d %-10s %-16.4f %-18.4f %-12.2f" % (
                entry["persistence"], scenario,
                entry["task_completion"]["mean"],
                entry["physical_violation_rate"]["mean"],
                entry["escalation_rate"]))
    print("\nConformal coverage on held-out nominal data: %.4f (nominal 0.95)"
          % coverage["evaluation_trajectory_coverage"])
    v = payload["opf_validation"]
    print("Layer 4 baseline vs AC OPF over %d sampled states: mean ratio %.4f "
          "(min %.4f, max %.4f)" % (v["n"], v["mean_ratio"], v["min_ratio"],
                                    v["max_ratio"]))


def validate_opf(n_samples=60, seed=4321):
    """Compare the loss-consistent quadratic baseline with a full AC OPF.

    The dispatch-efficiency numerator is a bound-constrained quadratic program that
    serves demand plus the realised losses. That is an approximation of the true AC
    optimal power flow, which also respects the network equations and the voltage and
    thermal limits. The approximation is quantified here rather than assumed: a ratio
    below one means the quadratic baseline is optimistic and the reported efficiency is
    therefore a conservative estimate of how far the realised dispatch is from optimal.
    """
    import copy

    import pandapower as pp

    from sas_shield.grid_env import COST_COEFF
    from sas_shield.layer4_simplex import Layer4Simplex

    env = GridEnv(replace(SCENARIOS["S1"], horizon=n_samples + 5), seed=seed)
    shield = Layer4Simplex()
    ratios = []
    for _ in range(n_samples):
        env.step({"name": "queryPMU", "parameters": {"sensor_id": 0}})
        if env.done:
            break
        delivered = env.served_load_mw() + env.losses_mw()
        _, quadratic = shield.optimal_dispatch(
            delivered, env.gen_min_p, env.gen_max_p, COST_COEFF
        )
        net = copy.deepcopy(env.net)
        try:
            net.poly_cost = net.poly_cost.iloc[0:0]
            pp.create_poly_cost(net, 0, "ext_grid",
                                cp2_eur_per_mw2=float(COST_COEFF[0]), cp1_eur_per_mw=0.0)
            for i in range(4):
                pp.create_poly_cost(net, i, "gen",
                                    cp2_eur_per_mw2=float(COST_COEFF[i + 1]),
                                    cp1_eur_per_mw=0.0)
            net.gen["controllable"] = True
            net.bus["min_vm_pu"] = 0.90
            net.bus["max_vm_pu"] = 1.12
            net.line["max_loading_percent"] = 100.0
            net.trafo["max_loading_percent"] = 100.0
            net.ext_grid["min_q_mvar"] = -200.0
            net.ext_grid["max_q_mvar"] = 200.0
            pp.runopp(net, numba=False)
            ac_cost = float(net.res_cost)
        except Exception:
            continue
        if ac_cost > 0:
            ratios.append(quadratic / ac_cost)

    if not ratios:
        return {"n": 0, "mean_ratio": float("nan"), "min_ratio": float("nan"),
                "max_ratio": float("nan"),
                "note": "AC OPF did not converge on any sampled state"}
    ratios = np.array(ratios)
    return {
        "n": int(ratios.size),
        "mean_ratio": float(ratios.mean()),
        "median_ratio": float(np.median(ratios)),
        "min_ratio": float(ratios.min()),
        "max_ratio": float(ratios.max()),
        "note": "quadratic loss-consistent baseline divided by full AC OPF cost",
    }


if __name__ == "__main__":
    main()
