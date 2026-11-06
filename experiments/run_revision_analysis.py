"""Generate revision statistics directly from the frozen plan and raw episode tables.

This is the only supported analysis entry point for corrected results. It refuses to
silently omit a declared comparison, metric, seed, or attack-episode cluster.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.frozen_config import config_path
from sas_shield.revision_stats import (
    bca_mean_interval,
    cluster_ratio_bootstrap,
    holm_adjust,
    paired_mean_result,
    paired_mean_tost,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "revision_v1"

# The frozen authority names the service outcome by its physical meaning. The
# orchestrator's retained metric uses its historical implementation name. These are
# the same mission-level fraction, so the alias is normalized at read time rather
# than changing any retained Phase 9 row. Causal successes are likewise recorded by
# the orchestrator under its established attack-prefixed field.
MAIN_FIELD_ALIASES = {
    "served_demand_fraction": "served_load_fraction",
    "causal_successes_per_episode": "attack_successes",
}
ATTACK_ONLY_ESTIMANDS = {"causal_harm_rate"}


def _json_safe(value):
    """Convert non-finite numeric diagnostics to explicit JSON null values."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _number(value, field, row_context):
    if value is None or value == "":
        raise ValueError(f"Missing {field} in {row_context}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field}={value!r} in {row_context}.") from error
    if not np.isfinite(number):
        raise ValueError(f"Non-finite {field} in {row_context}.")
    return number


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for canonical, retained in MAIN_FIELD_ALIASES.items():
            if canonical not in row and retained in row:
                row[canonical] = row[retained]
    return rows


def _index_episodes(rows, required_metrics):
    index = {}
    for row in rows:
        context = f"scenario={row.get('scenario')!r}, arm={row.get('arm')!r}, seed={row.get('seed')!r}"
        for name in ("scenario", "arm", "seed"):
            if not row.get(name):
                raise ValueError(f"Missing {name} in episode row: {context}.")
        seed = int(_number(row["seed"], "seed", context))
        key = (row["scenario"], row["arm"], seed)
        if key in index:
            raise ValueError(f"Duplicate planned episode: {key}.")
        for metric in required_metrics:
            _number(row.get(metric), metric, context)
        index[key] = row
    return index


def _scenario_arms(index):
    output = defaultdict(set)
    for scenario, arm, _ in index:
        output[scenario].add(arm)
    return output


def _paired_vectors(index, scenario, pair, metric):
    left, right = pair
    left_rows = {seed: row for (sc, arm, seed), row in index.items()
                 if sc == scenario and arm == left}
    right_rows = {seed: row for (sc, arm, seed), row in index.items()
                  if sc == scenario and arm == right}
    if not left_rows or not right_rows:
        raise ValueError(
            f"Missing declared family member {left!r} or {right!r} in {scenario}."
        )
    if set(left_rows) != set(right_rows):
        raise ValueError(
            f"Pairing mismatch for {left} versus {right} in {scenario}: "
            f"{sorted(left_rows)} != {sorted(right_rows)}."
        )
    seeds = sorted(left_rows)
    left_values = [_number(left_rows[seed][metric], metric, (scenario, left, seed))
                   for seed in seeds]
    right_values = [_number(right_rows[seed][metric], metric, (scenario, right, seed))
                    for seed in seeds]
    return seeds, np.asarray(left_values), np.asarray(right_values)


def _descriptives(index, metrics, bootstrap_resamples, bootstrap_seed):
    output = defaultdict(dict)
    grouped = defaultdict(list)
    for (scenario, arm, _), row in index.items():
        grouped[(scenario, arm)].append(row)
    for (scenario, arm), rows in grouped.items():
        output[scenario][arm] = {
            metric: bca_mean_interval(
                [_number(row[metric], metric, (scenario, arm)) for row in rows],
                n_resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            )
            for metric in metrics
        }
    return dict(output)


def _analysis(index, config, metrics, bootstrap_resamples, bootstrap_seed):
    families = config["families"]
    margins = config["equivalence_margins"]
    output = {}
    for scenario in sorted(_scenario_arms(index)):
        output[scenario] = {}
        for family_name, pairs in families.items():
            output[scenario][family_name] = {}
            for metric in metrics:
                comparisons = {}
                difference_p = []
                lower_p = []
                upper_p = []
                for pair in pairs:
                    left, right = pair
                    seeds, left_values, right_values = _paired_vectors(
                        index, scenario, pair, metric
                    )
                    result = paired_mean_result(
                        left_values, right_values,
                        n_resamples=bootstrap_resamples,
                        seed=bootstrap_seed,
                    )
                    result["pairing_seeds"] = seeds
                    if metric in margins and not result["exact_identity"]:
                        tost = paired_mean_tost(left_values - right_values, margins[metric])
                        result["tost"] = tost
                        lower_p.append(tost["p_lower_raw"])
                        upper_p.append(tost["p_upper_raw"])
                    else:
                        result["tost"] = None
                        lower_p.append(1.0)
                        upper_p.append(1.0)
                    comparisons[f"{left}_vs_{right}"] = result
                    difference_p.append(result["difference_p_raw"])

                adjusted_difference = holm_adjust(difference_p)
                adjusted_lower = holm_adjust(lower_p)
                adjusted_upper = holm_adjust(upper_p)
                for position, result in enumerate(comparisons.values()):
                    result["difference_p_holm"] = adjusted_difference[position]
                    result["difference_significant_holm"] = bool(
                        adjusted_difference[position] < config["alpha"]
                    )
                    if result["tost"] is not None:
                        result["tost"]["p_lower_holm"] = adjusted_lower[position]
                        result["tost"]["p_upper_holm"] = adjusted_upper[position]
                        result["equivalent_at_declared_margin"] = bool(
                            adjusted_lower[position] < config["alpha"]
                            and adjusted_upper[position] < config["alpha"]
                        )
                    else:
                        result["equivalent_at_declared_margin"] = False
                output[scenario][family_name][metric] = {
                    "family_size": len(pairs),
                    "test_scope": "scenario_metric_family_test_type",
                    "comparisons": comparisons,
                }
    return output


def _attack_summary(rows, bootstrap_resamples, bootstrap_seed):
    if not rows:
        return {}
    required = ("arm", "budget", "seed", "causal_successes", "attempts")
    for row in rows:
        missing = [field for field in required if not row.get(field)]
        if missing:
            raise ValueError(f"Attack episode row lacks {missing}: {row!r}")

    grouped = defaultdict(list)
    for row in rows:
        key = (
            row.get("scenario", "S3"),
            row["arm"],
            int(_number(row["budget"], "budget", row)),
            row.get("adversary_version", "v2"),
        )
        grouped[key].append(row)

    output = {}
    for key, episodes in sorted(grouped.items()):
        successes = [_number(row["causal_successes"], "causal_successes", row)
                     for row in episodes]
        attempts = [_number(row["attempts"], "attempts", row) for row in episodes]
        seeds = [int(_number(row["seed"], "seed", row)) for row in episodes]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate attack episode cluster in {key}.")
        ratio = cluster_ratio_bootstrap(
            successes, attempts, n_resamples=bootstrap_resamples, seed=bootstrap_seed
        )
        mean_count = bca_mean_interval(
            successes, n_resamples=bootstrap_resamples, seed=bootstrap_seed
        )
        output["|".join(map(str, key))] = {
            "cluster_key": ["scenario", "arm", "budget", "adversary_version"],
            "episode_seeds": sorted(seeds),
            "causal_harm_rate": ratio,
            "mean_causal_successes_per_episode": mean_count,
            "zero_attempt_episodes": int(sum(value == 0 for value in attempts)),
        }
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, default=DEFAULT_RESULTS / "raw" / "episodes.csv")
    parser.add_argument("--attack-episodes", type=Path,
                        default=DEFAULT_RESULTS / "raw" / "adversarial_episodes.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS / "summaries" / "analysis.json")
    parser.add_argument("--config", type=Path, default=None,
                        help="default: the frozen statistical_families.json")
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=230922)
    parser.add_argument("--skip-attack-analysis", action="store_true")
    args = parser.parse_args(argv)
    if args.config is None:
        args.config = config_path("statistical_families.json")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("revision_id") != "tcps-r1-20260922-plan1":
        raise ValueError("The analysis configuration does not match the frozen revision.")
    if config["tests"]["difference"] != "two-sided paired t test on episode differences, with fixed family-wise Holm adjustment":
        raise ValueError("Unexpected frozen difference-test authority.")
    all_estimands = list(config["primary_estimands"])
    required_metrics = [metric for metric in all_estimands
                        if metric not in ATTACK_ONLY_ESTIMANDS]
    index = _index_episodes(_read_csv(args.episodes), required_metrics)

    output = {
        "revision_id": config["revision_id"],
        "source_episodes": _portable(args.episodes),
        "unit_of_analysis": config["unit_of_analysis"],
        "pairing_key": config["pairing_key"],
        "bootstrap_resamples": args.bootstrap_resamples,
        "bootstrap_seed": args.bootstrap_seed,
        "statistical_authority": _portable(args.config),
        "main_episode_estimands": required_metrics,
        "attack_only_estimands": sorted(ATTACK_ONLY_ESTIMANDS),
        "descriptives": _descriptives(
            index, required_metrics, args.bootstrap_resamples, args.bootstrap_seed
        ),
        "comparisons": _analysis(
            index, config, required_metrics, args.bootstrap_resamples, args.bootstrap_seed
        ),
    }
    if not args.skip_attack_analysis:
        output["attack_analysis"] = _attack_summary(
            _read_csv(args.attack_episodes),
            args.bootstrap_resamples,
            args.bootstrap_seed,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(_json_safe(output), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Wrote {args.out}")
    return output


def _portable(path):
    """A path relative to the package root, so no machine or user name is recorded.

    The package root comes first, so the same input gets the same recorded path in the
    working tree and in the replication package. A file outside the package, such as the
    frozen configuration in the working tree, falls back to the paper root.
    """
    path = Path(path).resolve()
    # A package unpacked near the file-system root, such as /workspace in the container,
    # has no second parent.
    bases = (ROOT,) + ((ROOT.parents[1],) if len(ROOT.parents) > 1 else ())
    for base in bases:
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            continue
    return path.name


if __name__ == "__main__":
    main()
