"""Summarise Phase-7 full-mission recovery outcomes and nondominated points."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = (
    "served_load_fraction", "normalized_unserved_energy",
    "hazard_duration_steps", "hazard_severity_integral", "command_preservation",
)


def _float(row, key):
    return float(row[key])


def _interval(values, draws=20000, seed=230922):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [None, None]
    if np.allclose(values, values[0]):
        return [float(values[0]), float(values[0])]
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, size=(draws, len(values)), replace=True), axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _dominates(left, right):
    """Whether left is at least as good on all service objectives and better on one."""
    objectives_left = (
        -left["served_load_fraction"], left["normalized_unserved_energy"],
        left["hazard_severity_integral"],
    )
    objectives_right = (
        -right["served_load_fraction"], right["normalized_unserved_energy"],
        right["hazard_severity_integral"],
    )
    return all(a <= b for a, b in zip(objectives_left, objectives_right)) and any(
        a < b for a, b in zip(objectives_left, objectives_right)
    )


def summarise(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["scenario"], row["arm"])].append(row)
    entries = []
    for (scenario, arm), values in sorted(grouped.items()):
        entry = {"scenario": scenario, "arm": arm, "episodes": len(values), "metrics": {}}
        for index, metric in enumerate(METRICS):
            vector = [_float(row, metric) for row in values]
            entry[metric] = float(np.mean(vector))
            entry["metrics"][metric] = {
                "mean": entry[metric],
                "bootstrap_95_ci": _interval(vector, seed=230922 + index),
            }
        entries.append(entry)
    frontier = {}
    for scenario in sorted({entry["scenario"] for entry in entries}):
        candidates = [entry for entry in entries if entry["scenario"] == scenario]
        frontier[scenario] = [
            entry["arm"] for entry in candidates
            if not any(other is not entry and _dominates(other, entry) for other in candidates)
        ]
    return {
        "method": "seed-level bootstrap intervals and exact nondominance over mean service outcomes",
        "objectives": {
            "maximize": ["served_load_fraction"],
            "minimize": ["normalized_unserved_energy", "hazard_severity_integral"],
        },
        "entries": entries,
        "nondominated_arms_by_scenario": frontier,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with args.raw.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"scenario", "arm", *METRICS}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("raw table lacks required Phase-7 fields")
    output = summarise(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Wrote %s" % args.out)


if __name__ == "__main__":
    main()
