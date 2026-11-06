"""Summarise the frozen Phase-8 physical-sensitivity matrix."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("physical_violation_rate", "served_load_fraction", "normalized_unserved_energy", "hazard_severity_integral")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    with a.raw.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["physical_config"], row["scenario"], row["arm"])].append(row)
    output = {"rows": len(rows), "groups": []}
    for key, values in sorted(groups.items()):
        output["groups"].append({
            "physical_config": key[0], "scenario": key[1], "arm": key[2],
            "episodes": len(values),
            "means": {metric: float(np.mean([float(row[metric]) for row in values])) for metric in METRICS},
        })
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Wrote %s" % a.out)


if __name__ == "__main__":
    main()
