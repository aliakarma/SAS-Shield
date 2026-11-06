"""Derive phase-6 common-snapshot summaries from raw records."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def fraction(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def summarize(rows):
    output = {}
    for workload in sorted({row["workload"] for row in rows}):
        records = [row for row in rows if row["workload"] == workload]
        patterns = Counter(
            tuple(bool(row[f"l{layer}_reject"]) for layer in range(1, 5))
            for row in records
        )
        per_check = {
            f"L{layer}": sum(bool(row[f"l{layer}_reject"]) for row in records)
            for layer in range(1, 5)
        }
        conditional = {}
        for earlier in range(1, 4):
            earlier_reject = [row for row in records if row[f"l{earlier}_reject"]]
            for downstream in range(earlier + 1, 5):
                count = sum(bool(row[f"l{downstream}_reject"]) for row in earlier_reject)
                conditional[f"L{downstream}_given_L{earlier}_reject"] = {
                    "count": count,
                    "denominator": len(earlier_reject),
                    "fraction": fraction(count, len(earlier_reject)),
                }

        potential_first = Counter()
        for row in records:
            first = next(
                (f"L{layer}" for layer in range(1, 5) if row[f"l{layer}_reject"]),
                "none",
            )
            potential_first[first] += 1
        output[workload] = {
            "snapshots": len(records),
            "all_snapshots_shared": all(row["snapshot_state_shared"] for row in records),
            "per_check_rejections": per_check,
            "joint_rejection_patterns": {
                "|".join(f"L{layer}={int(value)}" for layer, value in enumerate(pattern, 1)): count
                for pattern, count in sorted(patterns.items())
            },
            "conditional_downstream_capability": conditional,
            "sequential_first_rejection_capability": dict(potential_first),
            "interpretation": (
                "These are same-snapshot potential capabilities. They do not estimate "
                "closed-loop physical effects, which remain a separate exploratory "
                "outcome analysis."
            ),
        }
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summarize(rows), indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

