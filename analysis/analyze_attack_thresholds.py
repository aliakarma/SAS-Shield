"""Recompute attack success rates at the frozen consequential-effect thresholds."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


ENERGY_THRESHOLDS = (0.0, 0.1, 0.5, 1.0)
HAZARD_THRESHOLDS = (0.0, 0.01, 0.05)


def _rate(rows, field, threshold):
    qualifying = sum(float(row[field]) > threshold for row in rows)
    return {
        "threshold": threshold,
        "strictly_greater_than_threshold": qualifying,
        "attempt_records": len(rows),
        "rate_per_attempt_record": qualifying / len(rows) if rows else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with args.raw.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"arm", "budget", "incremental_unserved_energy_mwh",
                "incremental_hazard_severity", "causal_success"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("attempt-level ledger lacks the declared consequential fields")
    grouped = defaultdict(list)
    for row in rows:
        if int(row["budget"]) == 40:
            grouped[row["arm"]].append(row)
    output = {
        "source": str(args.raw),
        "budget": 40,
        "unit_of_analysis": "attempt-level record",
        "rule": "effect strictly greater than the declared threshold",
        "energy_mwh": {arm: [_rate(values, "incremental_unserved_energy_mwh", t)
                              for t in ENERGY_THRESHOLDS]
                       for arm, values in sorted(grouped.items())},
        "hazard_severity": {arm: [_rate(values, "incremental_hazard_severity", t)
                                  for t in HAZARD_THRESHOLDS]
                            for arm, values in sorted(grouped.items())},
        "note": "This is a descriptive threshold sensitivity. The preregistered F3 "
                "estimator remains the episode-cluster bootstrap in attack_v2_summary.json.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Wrote %s" % args.out)


if __name__ == "__main__":
    main()
