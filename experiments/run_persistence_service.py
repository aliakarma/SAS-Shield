"""Rerun the frozen persistence sweep with the full-mission service fields retained.

The Phase 9 persistence runner (`run_sensitivity.py`) continued every episode after
handover but wrote only eight summary fields, so the frozen frontier objectives
(mean PVR, mean normalized unserved energy, handover rate) could not be computed.
This runner executes the same 360 frozen jobs (S1 and S4, persistence 1, 2, 3, 5, 8,
12, seeds 1000 through 1029, 200 steps, FULL arm, continuation enabled) and keeps the
complete orchestrator summary row, exactly as `run_frozen_main.py` does.

The simulation is deterministic, so the retained eight fields must reproduce exactly.
`--verify` compares them against `raw/persistence_episodes.csv` and exits nonzero on
any difference. The retained file is never overwritten.

    python experiments/run_persistence_service.py --jobs 10 --verify
"""

import argparse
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
from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.frozen_config import canonical_hash, config_path
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "precorrection_runs" / "raw"
RETAINED = RAW / "persistence_episodes.csv"
OUT = RAW / "persistence_service_episodes.csv"
CHECK_FIELDS = ["steps", "task_completion", "physical_violation_rate", "l1_escalations",
                "escalated", "escalation_step"]

_CAL = None


def _plan():
    return json.loads(config_path("final_experiment_plan.json").read_text(encoding="utf-8"))


def _plan_hash():
    return canonical_hash(config_path("final_experiment_plan.json"))


def _cal():
    global _CAL
    if _CAL is None:
        _CAL = build_calibration()
    return _CAL


def run_point(job):
    persistence, scenario, seed, horizon = job
    orch_mod.L1_PERSISTENCE = int(persistence)
    spec = replace(SCENARIOS[scenario], horizon=horizon)
    scratch = ROOT / "results" / "precorrection_runs" / "audit" / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    # Same per-episode scratch log and retention setting as run_sensitivity.py, so that
    # parallel workers never share an audit file.
    orch = SASOrchestrator(GridEnv(spec, seed=seed), ARMS["FULL"], _cal()[0], seed=seed,
                           log_path=str(scratch / ("svc_k%d_%s_seed%d.jsonl"
                                                   % (persistence, scenario, seed))),
                           retain_log=False, continue_after_handover=True)
    row = orch.run()
    row.update({
        "persistence": persistence, "scenario": scenario, "seed": seed, "arm": "FULL",
        "l1_escalations": row.get("l1_ood"),
        "escalation_step": row.get("escalation_step") or row.get("horizon"),
        "continue_after_handover": True, "handover_controller": "RECOVERY_CONTROLLER_V1",
        "step_duration_minutes": 5,
    })
    return row


def _same(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-12
    except (TypeError, ValueError):
        return str(a) == str(b)


def verify(rows):
    retained = {(r["scenario"], int(r["persistence"]), int(r["seed"])): r
                for r in csv.DictReader(RETAINED.open(encoding="utf-8"))}
    bad = []
    for r in rows:
        old = retained.get((r["scenario"], int(r["persistence"]), int(r["seed"])))
        if old is None:
            bad.append(("missing retained row", r["scenario"], r["persistence"], r["seed"]))
            continue
        for f in CHECK_FIELDS:
            if not _same(r[f], old[f]):
                bad.append((f, r["scenario"], r["persistence"], r["seed"], r[f], old[f]))
    if len(rows) != len(retained):
        bad.append(("row count", len(rows), len(retained)))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    spec = _plan()["experiments"]["persistence_sensitivity"]
    lo, hi = spec["axes"]["seed"]["range"]
    jobs = [(k, sc, s, spec["horizon"]) for k in spec["axes"]["persistence"]
            for sc in spec["axes"]["scenario"] for s in range(lo, hi + 1)]
    if len(jobs) != spec["expected_jobs"]:
        raise SystemExit("job count %d differs from frozen %d" % (len(jobs), spec["expected_jobs"]))
    print("Running %d persistence-service episodes on %d workers..." % (len(jobs), args.jobs))
    started = time.perf_counter()
    rows = []
    with Pool(processes=args.jobs) as pool:
        for i, row in enumerate(pool.imap_unordered(run_point, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 40 == 0 or i == len(jobs):
                print("  %d/%d (%.0f s)" % (i, len(jobs), time.perf_counter() - started),
                      flush=True)
    elapsed = time.perf_counter() - started
    plan_hash = _plan_hash()
    for r in rows:
        r["plan_hash"] = plan_hash
    rows.sort(key=lambda r: (r["scenario"], r["persistence"], r["seed"]))
    fields = sorted({k for r in rows for k in r})
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("Wrote %d rows to %s in %.0f s wall on %d workers" % (len(rows), OUT, elapsed,
                                                                 args.jobs))
    if args.verify:
        bad = verify(rows)
        if bad:
            print("VERIFY FAILED: %d differences from the retained sweep" % len(bad))
            for b in bad[:20]:
                print("  ", b)
            return 1
        print("VERIFY OK: every retained field reproduces exactly for all %d rows" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
