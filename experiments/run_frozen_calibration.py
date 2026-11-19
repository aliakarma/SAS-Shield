"""Frozen trajectory-level split-conformal calibration experiment."""

import argparse
import csv
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.calibration import (
    PRIMARY_EVALUATION_SEEDS,
    PRIMARY_HORIZON,
    array_sha256,
    build_calibration,
    collect_trajectory_features,
    sensitivity_calibration_seeds,
)
from sas_shield.layer1_conformal import Layer1Conformal


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT, "results", "precorrection_runs")
SIZES = (20, 30, 50, 80)
REALIZATIONS = tuple(range(20))
ALPHA = 0.05

_FIT = None
_EVALUATION = None
_EVALUATION_HASH = None
_CACHE_ROOT = None


def _initialise_worker(fit, evaluation, evaluation_hash, cache_root):
    global _FIT, _EVALUATION, _EVALUATION_HASH, _CACHE_ROOT
    _FIT = fit
    _EVALUATION = evaluation
    _EVALUATION_HASH = evaluation_hash
    _CACHE_ROOT = cache_root


def _seed_hash(seeds):
    payload = ",".join(str(seed) for seed in seeds).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def run_cell(job):
    size, realization = job
    seeds = sensitivity_calibration_seeds(size, realization)
    cache_path = os.path.join(
        _CACHE_ROOT,
        "calibration_sensitivity",
        "size_%d_realization_%02d.npz" % (size, realization),
    )
    trajectories = collect_trajectory_features(
        seeds,
        PRIMARY_HORIZON,
        jobs=1,
        cache_path=cache_path,
    )
    model = Layer1Conformal(
        alpha=ALPHA,
        fit_set=_FIT,
        calibration_trajectories=trajectories,
    )
    evaluation_scores = np.asarray(
        [model.trajectory_score(trajectory) for trajectory in _EVALUATION],
        dtype=float,
    )
    accepted = evaluation_scores <= model.q_threshold
    rank = int(np.ceil((model.n_calibration + 1) * (1.0 - ALPHA)))
    return {
        "calibration_size": int(size),
        "realization": int(realization),
        "alpha": ALPHA,
        "quantile_rank": rank,
        "threshold": float(model.q_threshold),
        "coverage_certified": bool(model.coverage_certified),
        "coverage_count": int(np.sum(accepted)),
        "coverage_rate": float(np.mean(accepted)),
        "evaluation_trajectories": len(PRIMARY_EVALUATION_SEEDS),
        "trajectory_horizon": PRIMARY_HORIZON,
        "evaluation_hash": _EVALUATION_HASH,
        "calibration_seed_hash": _seed_hash(seeds),
        "calibration_seed_first": seeds[0],
        "calibration_seed_last": seeds[-1],
        "calibration_seeds_json": json.dumps(seeds),
        "calibration_scores_json": json.dumps(model.cal_scores.tolist()),
        "evaluation_scores_json": json.dumps(evaluation_scores.tolist()),
        "evaluation_acceptance_json": json.dumps(accepted.astype(int).tolist()),
    }


def _bootstrap_paired(values, seed=460022, draws=10000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    for i in range(draws):
        means[i] = np.mean(rng.choice(values, size=len(values), replace=True))
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarise(rows, sizes):
    output = {
        "method": "trajectory_level_split_conformal",
        "coverage_unit": "independent_trajectory_maximum",
        "alpha": ALPHA,
        "evaluation_trajectories": len(PRIMARY_EVALUATION_SEEDS),
        "evaluation_horizon": PRIMARY_HORIZON,
        "evaluation_hashes": sorted({row["evaluation_hash"] for row in rows}),
        "sizes": {},
        "paired_size_contrasts": {},
    }
    for size in sizes:
        cells = sorted(
            [row for row in rows if row["calibration_size"] == size],
            key=lambda row: row["realization"],
        )
        thresholds = np.asarray([row["threshold"] for row in cells], dtype=float)
        coverage = np.asarray([row["coverage_rate"] for row in cells], dtype=float)
        output["sizes"][str(size)] = {
            "realizations": len(cells),
            "threshold_mean": float(np.mean(thresholds)),
            "threshold_sd": float(np.std(thresholds, ddof=1)) if len(cells) > 1 else None,
            "threshold_mean_bootstrap_95_ci": (
                _bootstrap_paired(thresholds, seed=470022 + size)
                if len(cells) > 1 else None
            ),
            "threshold_min": float(np.min(thresholds)),
            "threshold_max": float(np.max(thresholds)),
            "coverage_mean": float(np.mean(coverage)),
            "coverage_sd": float(np.std(coverage, ddof=1)) if len(cells) > 1 else None,
            "coverage_mean_bootstrap_95_ci": (
                _bootstrap_paired(coverage, seed=480022 + size)
                if len(cells) > 1 else None
            ),
            "coverage_min": float(np.min(coverage)),
            "coverage_max": float(np.max(coverage)),
        }

    ordered = list(sizes)
    for left, right in zip(ordered[:-1], ordered[1:]):
        left_rows = {
            row["realization"]: row for row in rows
            if row["calibration_size"] == left
        }
        right_rows = {
            row["realization"]: row for row in rows
            if row["calibration_size"] == right
        }
        common = sorted(set(left_rows) & set(right_rows))
        differences = [
            right_rows[index]["coverage_rate"]
            - left_rows[index]["coverage_rate"]
            for index in common
        ]
        output["paired_size_contrasts"]["%d_to_%d" % (left, right)] = {
            "paired_realizations": len(common),
            "mean_coverage_difference": float(np.mean(differences)),
            "paired_bootstrap_95_ci": (
                _bootstrap_paired(differences, seed=460022 + left + right)
                if len(differences) > 1 else None
            ),
        }
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Trajectory-level split-conformal sensitivity experiment"
    )
    parser.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    parser.add_argument(
        "--realizations", type=int, nargs="*", default=list(REALIZATIONS)
    )
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--force-primary-cache", action="store_true")
    args = parser.parse_args()

    invalid_sizes = sorted(set(args.sizes) - set(SIZES))
    invalid_realizations = sorted(set(args.realizations) - set(REALIZATIONS))
    if invalid_sizes or invalid_realizations:
        parser.error(
            "unfrozen cells requested: sizes=%r realizations=%r"
            % (invalid_sizes, invalid_realizations)
        )

    bundle, evaluation = build_calibration(
        force=args.force_primary_cache,
        profile="primary",
        jobs=args.jobs,
    )
    evaluation_hash = array_sha256(evaluation)
    cache_root = os.path.join(args.output_root, "cache")
    jobs = [
        (size, realization)
        for size in args.sizes
        for realization in args.realizations
    ]
    if args.jobs > 1 and len(jobs) > 1:
        with Pool(
            processes=min(args.jobs, len(jobs)),
            initializer=_initialise_worker,
            initargs=(
                bundle.fit_trajectories,
                evaluation,
                evaluation_hash,
                cache_root,
            ),
        ) as pool:
            rows = list(pool.imap_unordered(run_cell, jobs, chunksize=1))
    else:
        _initialise_worker(
            bundle.fit_trajectories, evaluation, evaluation_hash, cache_root
        )
        rows = [run_cell(job) for job in jobs]

    rows.sort(key=lambda row: (row["calibration_size"], row["realization"]))
    raw_dir = os.path.join(args.output_root, "raw")
    summary_dir = os.path.join(args.output_root, "summaries")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    raw_path = os.path.join(raw_dir, "calibration_realizations.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarise(rows, args.sizes)
    summary["requested_sizes"] = args.sizes
    summary["requested_realizations"] = args.realizations
    summary["complete_frozen_matrix"] = bool(
        tuple(args.sizes) == SIZES and tuple(args.realizations) == REALIZATIONS
    )
    summary_path = os.path.join(summary_dir, "calibration_sensitivity.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("wrote %d calibration realizations to %s" % (len(rows), raw_path))
    print("fixed evaluation hash: %s" % evaluation_hash)


if __name__ == "__main__":
    main()
