"""Validate and expand the frozen revision experiment matrix.

This tool does not run experiments. It turns every configured Cartesian product into
explicit immutable job records that the phase-specific runners consume.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


REQUIRED_EXPERIMENTS = {
    "corrected_main",
    "corrected_attack_v2",
    "corrected_attack_v1_contrast",
    "attacker_component_ablation",
    "common_snapshot_shadowing",
    "calibration_sensitivity",
    "persistence_sensitivity",
    "csds",
    "physical_sensitivity",
    "audit_corruption_validation",
    "timing",
    "recovery_handover",
    "consequential_threshold_sensitivity",
}


def canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def expand_axis(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and set(value) == {"range"}:
        start, stop = value["range"]
        if not isinstance(start, int) or not isinstance(stop, int) or stop < start:
            raise ValueError("invalid inclusive integer range: %r" % value)
        return list(range(start, stop + 1))
    raise ValueError("axis must be a list or an inclusive range: %r" % value)


def expand_experiment(name: str, spec: Dict[str, Any], plan_hash: str) -> Iterable[Dict[str, Any]]:
    if spec.get("analysis_only"):
        return []
    axes = spec.get("axes", {})
    keys = list(axes)
    values = [expand_axis(axes[key]) for key in keys]
    jobs = []
    fixed = {key: value for key, value in spec.items()
             if key not in {"axes", "expected_jobs", "output"}}
    for sequence, combo in enumerate(itertools.product(*values)):
        axis_values = dict(zip(keys, combo))
        identity = {"experiment": name, "axes": axis_values, "fixed": fixed,
                    "plan_hash": plan_hash}
        jobs.append({
            "job_id": "%s-%06d-%s" % (name, sequence, canonical_hash(identity)[:12]),
            "experiment": name,
            "runner": spec["runner"],
            "axes": axis_values,
            "fixed": fixed,
            "output": spec["output"],
            "plan_hash": plan_hash,
        })
    return jobs


def validate(plan: Dict[str, Any], statistics: Dict[str, Any]) -> Dict[str, Any]:
    if plan.get("status") != "FROZEN_BEFORE_CORRECTED_RESULTS":
        raise ValueError("plan is not marked frozen")
    if plan.get("revision_id") != statistics.get("revision_id"):
        raise ValueError("plan and statistics revision IDs differ")
    missing = sorted(REQUIRED_EXPERIMENTS - set(plan.get("experiments", {})))
    if missing:
        raise ValueError("missing required experiments: %s" % ", ".join(missing))
    if len(plan["arms"]["main"]) != len(set(plan["arms"]["main"])):
        raise ValueError("duplicate main arm")
    if len(plan["scenarios"]["main"]) != len(set(plan["scenarios"]["main"])):
        raise ValueError("duplicate main scenario")
    if plan["calibration"]["coverage_unit"] != "independent trajectory":
        raise ValueError("calibration coverage unit must be an independent trajectory")
    if not plan["attacker"]["matched_no_injection_replay"]:
        raise ValueError("matched no-injection replay is mandatory")
    if not plan["common_snapshot"]["noninterference_required"]:
        raise ValueError("common-snapshot diagnostic must be noninterfering")
    if not plan["recovery"]["runs_to_horizon"]:
        raise ValueError("post-handover simulation must run to the mission horizon")

    plan_hash = canonical_hash(plan)
    counts: Dict[str, int] = {}
    total = 0
    for name, spec in plan["experiments"].items():
        jobs = list(expand_experiment(name, spec, plan_hash))
        count = len(jobs)
        expected = spec.get("expected_jobs")
        if expected != count:
            raise ValueError("%s expected %r jobs but expands to %d" %
                             (name, expected, count))
        counts[name] = count
        total += count

    families = statistics["families"]
    for family, comparisons in families.items():
        if not comparisons:
            raise ValueError("empty statistical family: %s" % family)
        if len(comparisons) != len({tuple(pair) for pair in comparisons}):
            raise ValueError("duplicate comparison in family: %s" % family)

    return {
        "revision_id": plan["revision_id"],
        "plan_sha256": plan_hash,
        "statistics_sha256": canonical_hash(statistics),
        "experiment_job_counts": counts,
        "total_execution_jobs": total,
        "analysis_only_jobs": sorted(
            name for name, spec in plan["experiments"].items()
            if spec.get("analysis_only")
        ),
        "validation": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--write-jobs", type=Path)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    workspace = Path(__file__).resolve().parents[2]
    stats_path = workspace / plan["statistics_config"]
    statistics = json.loads(stats_path.read_text(encoding="utf-8"))
    summary = validate(plan, statistics)
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.write_jobs:
        plan_hash = summary["plan_sha256"]
        args.write_jobs.parent.mkdir(parents=True, exist_ok=True)
        with args.write_jobs.open("w", encoding="utf-8", newline="\n") as handle:
            for name, spec in plan["experiments"].items():
                for job in expand_experiment(name, spec, plan_hash):
                    handle.write(json.dumps(job, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
