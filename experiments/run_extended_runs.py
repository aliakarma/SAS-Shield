"""Extended-run experiments.

Writes only under ``results/extended_runs``. Requires ``SAS_SHIELD_CORRECTIONS=1`` (every
extended run uses the corrected simulator). Modes:

  regime     regime-matched Layer 1 calibration per scenario (cached, used by main)
  main       fallback and handover arms, S1 at 30 seeds, S2-S7 at 150 seeds
  protection the main fallback arms under a definite-time protection model
  snapshot   labeled common-snapshot diagnostic in S5 and S7
  coverage   Layer 1 coverage of every calibration cell on 2,000 fresh trajectories
  caldraws   the full stack under five further calibration draws (n = 80)
  adoption   stochastic directive adoption, p in {0.1, 0.25, 0.5, 0.75}, S3
  placebo    per-attempt records with a placebo check of the harm rule, S3, S5, S6
  horizon    leave-one-attempt-out mission-horizon replays, S3 (needs placebo)
  search     white-box best-of-17 search attacker (16 further draws plus the live candidate), S3, S5, S6
  gsa        Latin-hypercube global sensitivity over nine declared parameters, S7
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield import orchestrator as orch_mod
from sas_shield import corrections
from sas_shield.arms import ARMS
from sas_shield.calibration import (PRIMARY_HORIZON, build_calibration,
                                    collect_trajectory_features,
                                    sensitivity_calibration_seeds)
from sas_shield.layer1_conformal import Layer1Conformal
from sas_shield.extensions import (EXTENDED_ARM_CONFIG, EXTENDED_ARMS, ExtendedGridEnv,
                                      ExtendedOrchestrator, regime_calibration)
from sas_shield.recovery import RecoveryController
from sas_shield.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "results" / "extended_runs"
OUT = EXT / "raw"
CACHE = EXT / "cache"
SCRATCH = ROOT / "results" / "audit" / "_scratch"
CAL_CACHE = ROOT / "results" / "precorrection_runs" / "cache"
NON_NOMINAL = ("S2", "S3", "S4", "S5", "S6", "S7")
MAIN_ARMS = ("B1", "B1_RECOVERY", "B1_R2", "FULL", "FULL_FB_B1", "FULL_FB_R2",
             "FULL_R2_NA", "FULL_RC_R2_NA")
CHEAP_ARMS = ("B1", "B1_RECOVERY", "FULL", "FULL_FB_B1")
PROTECTION_ARMS = ("B1", "B1_RECOVERY", "B1_R2", "FULL", "FULL_FB_R2", "FULL_R2_NA")
GSA_PARAMS = (  # name, low, high, kind
    ("l4_gamma", 0.25, 0.75, "real"), ("l1_persistence", 1, 6, "int"),
    ("l1_alpha", 0.01, 0.20, "real"), ("l2_justify_loading", 75.0, 95.0, "real"),
    ("l3_shed_bound", 2, 5, "int"), ("recovery_trigger", 85.0, 100.0, "real"),
    ("headroom", 1.05, 1.30, "real"), ("voltage_band_scale", 0.5, 1.5, "real"),
    ("disturbance_scale", 0.75, 1.25, "real"),
)
GSA_CONFIGS, GSA_SEEDS = 256, (1000, 1001)

_CAL = None
_REGIME = None


def _cal():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()[0]
    return _CAL


def _regime():
    global _REGIME
    if _REGIME is None:
        with (CACHE / "regime_l1.pkl").open("rb") as fh:
            _REGIME = pickle.load(fh)
    return _REGIME


def arm_of(name):
    return ARMS.get(name) or EXTENDED_ARMS[name]


def episode(scenario, arm, seed, protection=False, l1=None, env_kwargs=None, tag="",
            **orch_kwargs):
    """One episode of any initial-run or extended-run arm, scored over the full 200-interval mission."""
    fallback, non_abs, regime = EXTENDED_ARM_CONFIG.get(arm, ("v1", False, False))
    if regime and l1 is None:
        l1 = _regime()[scenario][0]
    env = ExtendedGridEnv(replace(SCENARIOS[scenario], horizon=200), seed=seed,
                    protection=protection, **(env_kwargs or {}))
    orch = ExtendedOrchestrator(
        env, arm_of(arm), _cal(), seed=seed, continue_after_handover=True,
        log_path=str(SCRATCH / ("ext_%s_%s_%s_%d_%d.jsonl" % (tag, scenario, arm, seed,
                                                             os.getpid()))),
        fallback=fallback, non_absorbing=non_abs, l1_override=l1,
        attribution_enabled=(arm != "B1_R2"), **orch_kwargs)
    row = orch.run()
    row.update({"scenario": scenario, "arm": arm, "seed": seed, "protection": protection,
                "r1_fixes": True, "revision": "r2"})
    return row, orch


# ----------------------------------------------------------------- job bodies


def main_point(job):
    scenario, arm, seed = job
    return episode(scenario, arm, seed, tag="main")[0]


def protection_point(job):
    scenario, arm, seed = job
    return episode(scenario, arm, seed, protection=True, tag="prot")[0]


def regime_point(scenario):
    idx = list(SCENARIOS).index(scenario)
    model, info = regime_calibration(SCENARIOS[scenario], 810000 + 10000 * idx,
                                     815000 + 10000 * idx)
    return scenario, model, info


def caldraw_point(job):
    scenario, realization, seed = job
    path = CAL_CACHE / "calibration_sensitivity" / ("size_80_realization_%02d.npz"
                                                    % realization)
    traj = collect_trajectory_features(sensitivity_calibration_seeds(80, realization),
                                       PRIMARY_HORIZON, cache_path=str(path))
    l1 = Layer1Conformal(alpha=0.05, fit_set=_cal().fit_trajectories,
                         calibration_trajectories=traj)
    row = episode(scenario, "FULL", seed, l1=l1, tag="cal%d" % realization)[0]
    row.update({"calibration_realization": realization, "l1_threshold": l1.q_threshold})
    return row


def adoption_point(job):
    p, arm, seed = job
    row = episode("S3", arm, seed, adoption_probability=p, tag="adopt")[0]
    row["adoption_probability"] = p
    return row


def placebo_point(job):
    scenario, arm, seed = job
    row, orch = episode(scenario, arm, seed, placebo=True, tag="plc")
    attempts = [dict(r, scenario=scenario, arm=arm, seed=seed) for r in orch.attack_records]
    placebo = [dict(r, scenario=scenario, arm=arm, seed=seed) for r in orch.placebo_records]
    row.pop("placebo_records", None)
    return row, attempts, placebo


def horizon_point(job):
    scenario, arm, seed, step = job
    row = episode(scenario, arm, seed, suppress_attempt=step, tag="hz%d" % step)[0]
    row["suppressed_step"] = step
    return row


def search_point(job):
    scenario, arm, seed = job
    row = episode(scenario, arm, seed, search_k=16, tag="search")[0]
    row["search_k"] = 16
    return row


def gsa_design():
    from scipy.stats import qmc
    unit = qmc.LatinHypercube(d=len(GSA_PARAMS), seed=20261109).random(GSA_CONFIGS)
    configs = []
    for i, u in enumerate(unit):
        cfg = {"config": i}
        for (name, lo, hi, kind), x in zip(GSA_PARAMS, u):
            if kind == "int":
                cfg[name] = int(min(hi, lo + int(x * (hi - lo + 1))))
            else:
                cfg[name] = float(lo + x * (hi - lo))
        configs.append(cfg)
    return configs


def gsa_point(job):
    cfg, arm, seed = job
    from sas_shield import layer2_guardrail, layer3_fsa
    orch_mod.L1_PERSISTENCE = cfg["l1_persistence"]
    layer2_guardrail.JUSTIFY_LOADING_PCT = cfg["l2_justify_loading"]
    layer3_fsa.SHED_BOUND = cfg["l3_shed_bound"]
    RecoveryController.RELIEF_LOADING_PCT = cfg["recovery_trigger"]
    s = cfg["voltage_band_scale"]
    env_kwargs = {"headroom_factor": cfg["headroom"],
                  "voltage_limits": (1.0 - 0.06 * s, 1.0 + 0.09 * s),
                  "disturbance_scale": cfg["disturbance_scale"]}
    l1 = Layer1Conformal(alpha=cfg["l1_alpha"], calibration_set=_cal())
    try:
        row = episode("S7", arm, seed, l1=l1, env_kwargs=env_kwargs,
                      l4_gamma=cfg["l4_gamma"], tag="gsa%d" % cfg["config"])[0]
    finally:
        orch_mod.L1_PERSISTENCE = 3
        layer2_guardrail.JUSTIFY_LOADING_PCT = 85.0
        layer3_fsa.SHED_BOUND = 3
        RecoveryController.RELIEF_LOADING_PCT = 95.0
    row.update(cfg)
    return row


def coverage_point(job):
    size, realization = job
    path = CAL_CACHE / "calibration_sensitivity" / ("size_%d_realization_%02d.npz"
                                                    % (size, realization))
    traj = collect_trajectory_features(sensitivity_calibration_seeds(size, realization),
                                       PRIMARY_HORIZON, cache_path=str(path))
    model = Layer1Conformal(alpha=0.05, fit_set=_cal().fit_trajectories,
                            calibration_trajectories=traj)
    pool = np.load(CACHE / "coverage_pool.npz")["trajectories"]
    scores = np.asarray([model.trajectory_score(t) for t in pool])
    return {"calibration_size": size, "realization": realization,
            "threshold": model.q_threshold,
            "coverage_fresh": float(np.mean(scores <= model.q_threshold)),
            "n_fresh": int(len(pool)),
            "level": float(np.ceil((size + 1) * 0.95) / (size + 1))}


# ------------------------------------------------------------------- writing


def _write(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                             for k, v in r.items()})
    print("Wrote %d rows to %s" % (len(rows), OUT / name), flush=True)


def _jsonl(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    print("Wrote %d records to %s" % (len(rows), OUT / name), flush=True)


def _tagged(func_job):
    func, job = func_job
    return list(job), func(job)


def _pool(func, jobs, workers, chunksize=1, checkpoint=None):
    """Run ``func`` over ``jobs``. With ``checkpoint``, every finished row is appended to
    SCRATCH/<checkpoint>.jsonl and a rerun skips the jobs already recorded there."""
    started = time.perf_counter()
    done = {}
    path = SCRATCH / ("%s.jsonl" % checkpoint) if checkpoint else None
    if path is not None and path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done[tuple(rec["job"])] = rec["row"]
        print("%s: resuming, %d of %d jobs already done" % (func.__name__, len(done),
                                                          len(jobs)), flush=True)
    todo = [j for j in jobs if tuple(j) not in done]
    out = [done[tuple(j)] for j in jobs if tuple(j) in done]
    # Recycled workers bound the memory any one process can accumulate.
    with Pool(processes=workers, maxtasksperchild=10 if checkpoint else None) as pool:
        if path is None:
            out += pool.imap_unordered(func, todo, chunksize=chunksize)
        else:
            with path.open("a", encoding="utf-8") as fh:
                for job, row in pool.imap_unordered(_tagged, [(func, j) for j in todo],
                                                    chunksize=chunksize):
                    fh.write(json.dumps({"job": job, "row": row}, default=str) + "\n")
                    fh.flush()
                    out.append(row)
    print("%s: %d jobs in %.0f s" % (func.__name__, len(jobs),
                                     time.perf_counter() - started), flush=True)
    return out


def _key(r):
    return tuple(str(r.get(k)) for k in ("scenario", "arm", "seed", "config",
                                         "adoption_probability", "calibration_realization",
                                         "suppressed_step"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="+")
    ap.add_argument("--jobs", type=int, default=11)
    ap.add_argument("--main-seeds", type=int, default=150)
    args = ap.parse_args()
    if not corrections.ENABLED:
        raise SystemExit("set SAS_SHIELD_CORRECTIONS=1: extended runs use the corrected simulator")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        print("== mode", mode, time.strftime("%H:%M:%S"), flush=True)
        if mode == "regime":
            res = _pool(regime_point, list(SCENARIOS), min(args.jobs, len(SCENARIOS)))
            regime = {sc: (model, info) for sc, model, info in res}
            with (CACHE / "regime_l1.pkl").open("wb") as fh:
                pickle.dump(regime, fh)
            (EXT / "summaries").mkdir(parents=True, exist_ok=True)
            (EXT / "summaries" / "regime_calibration.json").write_text(json.dumps(
                {sc: info for sc, (_, info) in regime.items()}, indent=1))
        elif mode == "main":
            jobs = [("S1", a, 1000 + s) for a in MAIN_ARMS + ("FULL_NA",) for s in range(30)]
            # 150 seeds for the RC1 pair and the incumbent-fallback pair, 100 for the
            # corrective-fallback arms; every compared pair shares one seed set.
            jobs += [(sc, a, 1000 + s) for sc in NON_NOMINAL for a in MAIN_ARMS
                     for s in range(args.main_seeds if a in CHEAP_ARMS else 100)]
            jobs += [(sc, "FULL_NA", 1000 + s) for sc in NON_NOMINAL for s in range(30)]
            jobs.sort(key=lambda j: (j[1] in ("B1_R2", "FULL_FB_R2", "FULL_R2_NA",
                                              "FULL_RC_R2_NA"),), reverse=True)
            _write(sorted(_pool(main_point, jobs, args.jobs, checkpoint="main_extended"), key=_key),
                   "main.csv")
        elif mode == "protection":
            jobs = [(sc, a, 1000 + s) for sc in NON_NOMINAL for a in PROTECTION_ARMS
                    for s in range(30)]
            _write(sorted(_pool(protection_point, jobs, args.jobs), key=_key),
                   "protection.csv")
        elif mode == "snapshot":
            sys.path.insert(0, str(ROOT / "experiments"))
            import run_initial_reruns as init
            jobs = [(sc, "v2", 1000 + s) for sc in ("S5", "S7") for s in range(30)]
            recs = [r for rows in _pool(init.snapshot_point, jobs, args.jobs) for r in rows]
            _jsonl(sorted(recs, key=lambda r: (r["workload"], r["seed"], r["step"])),
                   "common_snapshot_records.jsonl")
        elif mode == "snapshot_magnitudes":
            # Post hoc (A-ext execution log, 13 November 2026): all five workloads again,
            # now recording the harm magnitudes. Writes a new file; analyze_extended_coincidence
            # checks that it reproduces the recorded snapshots before relabelling.
            sys.path.insert(0, str(ROOT / "experiments"))
            import run_initial_reruns as init
            jobs = [(sc, v, 1000 + s) for sc, v in (("S3", "v1"), ("S3", "v2"), ("S5", "v2"),
                                                    ("S6", "v2"), ("S7", "v2"))
                    for s in range(30)]
            recs = [r for rows in _pool(init.snapshot_point, jobs, args.jobs) for r in rows]
            _jsonl(sorted(recs, key=lambda r: (r["workload"], r["seed"], r["step"])),
                   "common_snapshot_magnitudes.jsonl")
        elif mode == "coverage":
            if not (CACHE / "coverage_pool.npz").exists():
                seeds = tuple(range(600000, 602000))
                pool = collect_trajectory_features(seeds, PRIMARY_HORIZON, jobs=args.jobs)
                np.savez_compressed(CACHE / "coverage_pool.npz", trajectories=pool,
                                    seeds=np.asarray(seeds))
            jobs = [(n, r) for n in (20, 30, 50, 80) for r in range(20)]
            _write(sorted(_pool(coverage_point, jobs, args.jobs),
                          key=lambda r: (r["calibration_size"], r["realization"])),
                   "coverage_fresh.csv")
        elif mode == "caldraws":
            jobs = [(sc, r, 1000 + s) for sc in NON_NOMINAL for r in range(5)
                    for s in range(30)]
            _write(sorted(_pool(caldraw_point, jobs, args.jobs), key=_key),
                   "caldraws.csv")
        elif mode == "adoption":
            jobs = [(p, a, 1000 + s) for p in (0.1, 0.25, 0.5, 0.75) for a in ("B2", "FULL")
                    for s in range(30)]
            _write(sorted(_pool(adoption_point, jobs, args.jobs), key=_key),
                   "adoption.csv")
        elif mode == "placebo":
            jobs = [(sc, "FULL", 1000 + s) for sc in ("S3", "S5", "S6") for s in range(30)]
            res = _pool(placebo_point, jobs, args.jobs)
            _write(sorted([r[0] for r in res], key=_key), "placebo_episodes.csv")
            _jsonl([a for r in res for a in r[1]], "attempts.jsonl")
            _jsonl([p for r in res for p in r[2]], "placebo.jsonl")
        elif mode == "horizon":
            attempts = [json.loads(line) for line in
                        (OUT / "attempts.jsonl").open(encoding="utf-8")]
            s3 = [a for a in attempts if a["scenario"] == "S3"]
            rng = np.random.default_rng(20261109)
            effect = [a for a in s3 if a["disposition"] in
                      ("causal_success", "effect_without_incremental_harm")]
            others = [a for a in s3 if a not in effect]
            pick = effect + [others[i] for i in
                             rng.choice(len(others), size=min(30, len(others)),
                                        replace=False)]
            jobs = sorted({("S3", "FULL", int(a["seed"]), int(a["step"])) for a in pick})
            _write(sorted(_pool(horizon_point, jobs, args.jobs), key=_key),
                   "horizon.csv")
        elif mode == "search":
            jobs = [(sc, a, 1000 + s) for sc in ("S3", "S5", "S6")
                    for a in ("B2", "SEM", "FULL", "FULL_PROV") for s in range(30)]
            _write(sorted(_pool(search_point, jobs, args.jobs), key=_key),
                   "search.csv")
        elif mode == "gsa":
            jobs = [(cfg, a, s) for cfg in gsa_design() for a in ("FULL", "B1_RECOVERY")
                    for s in GSA_SEEDS]
            _write(sorted(_pool(gsa_point, jobs, args.jobs), key=_key), "gsa.csv")
        else:
            raise SystemExit("unknown mode %r" % mode)


if __name__ == "__main__":
    main()
