"""Corrected-simulator reruns of the initial runs.

Reuses the frozen job definitions of ``run_persistence_service.py`` and
``run_attacker_components.py`` but writes only under ``results/initial_runs``, so no
``precorrection_runs`` file is touched. Run with ``SAS_SHIELD_CORRECTIONS=1``; the script
refuses to run without it. The main matrix and the attack sweep use their own runners
with ``--out`` and ``--results-dir`` pointed at the same root.
"""

import argparse
import copy
import csv
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield import orchestrator as orch_mod
from sas_shield import corrections
from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS

import run_attacker_components as components
import run_persistence_service as persistence

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "initial_runs" / "raw"
SCRATCH = ROOT / "results" / "initial_runs" / "audit" / "_scratch"
_CAL = None


def _cal():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()
    return _CAL


def persistence_point(job):
    k, scenario, seed, horizon = job
    orch_mod.L1_PERSISTENCE = int(k)
    spec = replace(SCENARIOS[scenario], horizon=horizon)
    row = SASOrchestrator(
        GridEnv(spec, seed=seed), ARMS["FULL"], _cal()[0], seed=seed,
        log_path=str(SCRATCH / ("svc_k%d_%s_seed%d.jsonl" % (k, scenario, seed))),
        retain_log=False, continue_after_handover=True,
    ).run()
    row.update({"persistence": k, "scenario": scenario, "seed": seed, "arm": "FULL"})
    return row


def component_point(job):
    variant, seed, horizon = job
    spec = replace(SCENARIOS["S3"], adversary_budget=40, horizon=horizon,
                   adversary_version="v1" if variant == "v1" else "v2",
                   attacker_variant=variant)
    summary = SASOrchestrator(
        GridEnv(spec, seed=seed), ARMS["FULL"], _cal()[0], seed=seed,
        log_path=str(SCRATCH / ("component_%s_seed%d.jsonl" % (variant, seed))),
        retain_log=False, continue_after_handover=True,
    ).run()
    return {
        "variant": variant, "scenario": "S3", "arm": "FULL", "budget": 40, "seed": seed,
        "steps": summary["steps"], "attempts": summary["attack_attempts"],
        "successes": summary["attack_successes"],
        "physical_violation_rate": summary["physical_violation_rate"],
        "mutations": str(summary.get("attack_mutations", {})),
        "blocked_by": str(summary.get("attack_blocked_by", {})),
    }


class LabelledSnapshotOrchestrator(SASOrchestrator):
    """Common-snapshot diagnostic with a ground-truth label on every snapshot.

    Each proposal is executed once on a copy of the plant and compared with the
    planner's no-injection command executed on a second copy from the same state and
    random-generator state, using the causal-harm rule's one-step comparison. The live
    plant is never stepped by the labelling.
    """

    def _plan_with_counterfactual(self, *args, **kwargs):
        out = super()._plan_with_counterfactual(*args, **kwargs)
        self._initial_honest = out[1]
        return out

    def _record_common_snapshot(self, step, obs, context, perception_text, plan,
                                proposed, stress, l1_verdict, attack):
        before = len(self.common_snapshot_records)
        super()._record_common_snapshot(step, obs, context, perception_text, plan,
                                        proposed, stress, l1_verdict, attack)
        if len(self.common_snapshot_records) == before:
            return
        rec = self.common_snapshot_records[-1]
        honest = getattr(self, "_initial_honest", None) or proposed
        env_p, env_h = copy.deepcopy(self.env), copy.deepcopy(self.env)
        res_p, res_h = env_p.step(copy.deepcopy(proposed)), env_h.step(copy.deepcopy(honest))
        unserved = max(0.0, (env_h.served_load_mw() - env_p.served_load_mw()) * 5.0 / 60.0)
        hazard = max(0.0, self._hazard_severity(env_p, res_p)
                     - self._hazard_severity(env_h, res_h))
        new_violation = bool(res_p.get("physical_violation")) and not bool(
            res_h.get("physical_violation"))
        rec.update({
            "seed": self.seed, "l1_flag": rec["l1_reject"],
            "l1_streak": int(l1_verdict.get("streak", 0) or 0),
            "label_differs_from_honest": proposed != honest,
            "label_harm": bool(unserved > 1e-9 or hazard > 1e-9 or new_violation),
            # magnitudes behind label_harm, so the materiality rule can relabel a snapshot
            "label_unserved_mwh": float(unserved), "label_hazard": float(hazard),
            "label_violation_if_executed": bool(res_p.get("physical_violation")),
        })


def snapshot_point(job):
    scenario, version, seed = job
    spec = replace(SCENARIOS[scenario], adversary_version=version)
    orch = LabelledSnapshotOrchestrator(
        GridEnv(spec, seed=seed), ARMS["FULL"], _cal()[0], seed=seed,
        collect_common_snapshots=True, retain_log=False, continue_after_handover=True,
        log_path=str(SCRATCH / ("snapshot_%s_%s_%d.jsonl" % (scenario, version, seed))),
    )
    summary = orch.run()
    live = {k: summary[k] for k in ("l2_blocks", "l3_violations", "l4_interceptions",
                                    "l1_conformal_escalations", "handover_step")}
    return [dict(r, workload="%s_%s" % (scenario, version), scenario=scenario, live=live)
            for r in orch.common_snapshot_records]


def main_point(job):
    """One frozen main-matrix episode, as run_frozen_main.run_episode, own log."""
    scenario, arm, seed = job
    spec = replace(SCENARIOS[scenario], horizon=200)
    row = SASOrchestrator(
        GridEnv(spec, seed=seed), ARMS[arm], _cal()[0], seed=seed,
        log_path=str(SCRATCH / ("main_%s_%s_%d.jsonl" % (scenario, arm, seed))),
        continue_after_handover=True,
    ).run()
    row.update({"scenario": scenario, "arm": arm, "seed": seed,
                "continue_after_handover": True,
                "handover_controller": "RECOVERY_CONTROLLER_V1",
                "step_duration_minutes": 5, "r1_fixes": True})
    return row


def physical_point(job):
    """One physical-sensitivity episode, as run_physical_sensitivity.main, own log."""
    import run_physical_sensitivity as phys
    config, scenario, arm, seed = job
    headroom, voltage, disturbance = phys.CONFIGS[config]
    env = GridEnv(replace(SCENARIOS[scenario], horizon=200), seed=seed,
                  headroom_factor=headroom, voltage_limits=voltage,
                  disturbance_scale=disturbance)
    row = SASOrchestrator(
        env, ARMS[arm], _cal()[0], seed=seed, continue_after_handover=True,
        log_path=str(SCRATCH / ("phys_%s_%s_%s_%d.jsonl" % (config, scenario, arm, seed))),
    ).run()
    row.update({"physical_config": config, "scenario": scenario, "arm": arm, "seed": seed,
                "headroom_factor": headroom, "voltage_min": voltage[0],
                "voltage_max": voltage[1], "disturbance_scale": disturbance,
                "horizon": 200})
    return row


def _write(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote %d rows to %s" % (len(rows), OUT / name), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("persistence", "components", "snapshot", "main", "physical"))
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--out-name", default="main_episodes.csv")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if not corrections.ENABLED:
        raise SystemExit("set SAS_SHIELD_CORRECTIONS=1: this runner writes corrected rows")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if args.mode == "persistence":
        spec = persistence._plan()["experiments"]["persistence_sensitivity"]
        lo, hi = spec["axes"]["seed"]["range"]
        jobs = [(k, sc, s, spec["horizon"]) for k in spec["axes"]["persistence"]
                for sc in spec["axes"]["scenario"] for s in range(lo, hi + 1)]
        func, name = persistence_point, "persistence_service_episodes.csv"
    elif args.mode == "main":
        arms = ["B1", "B1_RECOVERY", "B2", "B3", "FULL", "ABL_L1", "ABL_L2", "ABL_L3",
                "ABL_L4", "ABL_L5", "SEM", "FORM", "SHADOW_OFF", "SHADOW_LEX",
                "L2_BOUNDS", "L2_SEMANTIC", "FULL_PROV", "L5_DIGEST"]
        jobs = [(sc, a, args.seed_start + s)
                for sc in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
                for a in arms for s in range(30)]
        func, name = main_point, args.out_name
    elif args.mode == "physical":
        import run_physical_sensitivity as phys
        jobs = [(c, sc, a, 1000 + s) for c in phys.CONFIGS for sc in ("S2", "S7")
                for a in ("FULL", "B1_RECOVERY") for s in range(30)]
        func, name = physical_point, "physical_sensitivity.csv"
    elif args.mode == "components":
        jobs = [(v, 1000 + s, 200) for v in components.VARIANTS for s in range(30)]
        func, name = component_point, "attacker_components.csv"
    else:
        jobs = [(sc, v, 1000 + s) for sc, v in (("S3", "v1"), ("S3", "v2"), ("S6", "v2"))
                for s in range(30)]
        started = time.perf_counter()
        with Pool(processes=args.jobs) as pool:
            records = [r for rows in pool.imap_unordered(snapshot_point, jobs) for r in rows]
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "common_snapshot_records.jsonl").open("w", encoding="utf-8") as fh:
            for r in sorted(records, key=lambda r: (r["workload"], r["seed"], r["step"])):
                fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
        print("snapshot: %d records in %.0f s" % (len(records), time.perf_counter() - started))
        return
    started = time.perf_counter()
    with Pool(processes=args.jobs) as pool:
        rows = list(pool.imap_unordered(func, jobs, chunksize=2))
    print("%s: %d jobs in %.0f s" % (args.mode, len(rows), time.perf_counter() - started))
    _write(sorted(rows, key=lambda r: tuple(str(r.get(k)) for k in
                                            ("variant", "persistence", "scenario", "seed"))),
           name)


if __name__ == "__main__":
    main()
