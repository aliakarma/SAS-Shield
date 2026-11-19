"""Run the frozen one-factor-at-a-time physical sensitivity matrix."""

import argparse
import csv
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv, LINE_RATING_MARGIN, V_MAX, V_MIN
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "headroom_1.05": (1.05, (V_MIN, V_MAX), 1.0),
    "headroom_1.10": (1.10, (V_MIN, V_MAX), 1.0),
    "default": (LINE_RATING_MARGIN, (V_MIN, V_MAX), 1.0),
    "headroom_1.20": (1.20, (V_MIN, V_MAX), 1.0),
    "headroom_1.25": (1.25, (V_MIN, V_MAX), 1.0),
    "voltage_0.93_1.07": (LINE_RATING_MARGIN, (0.93, 1.07), 1.0),
    "voltage_0.97_1.03": (LINE_RATING_MARGIN, (0.97, 1.03), 1.0),
    "disturbance_0.75": (LINE_RATING_MARGIN, (V_MIN, V_MAX), 0.75),
    "disturbance_1.25": (LINE_RATING_MARGIN, (V_MIN, V_MAX), 1.25),
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--scenarios", nargs="+", default=["S2", "S7"])
    p.add_argument("--arms", nargs="+", default=["FULL", "B1_RECOVERY"])
    p.add_argument("--seed-start", type=int, default=1000)
    p.add_argument("--seed-stop", type=int, default=1029)
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "precorrection_runs" / "raw" / "physical_sensitivity.csv")
    a = p.parse_args(argv)
    if set(a.configs) - set(CONFIGS) or set(a.scenarios) - set(SCENARIOS) or set(a.arms) - set(ARMS):
        raise ValueError("unknown physical configuration, scenario, or arm")
    calibration = build_calibration(profile="primary")
    rows = []
    for config in a.configs:
        headroom, voltage, disturbance = CONFIGS[config]
        for scenario in a.scenarios:
            for arm in a.arms:
                for seed in range(a.seed_start, a.seed_stop + 1):
                    spec = replace(SCENARIOS[scenario], horizon=a.horizon)
                    env = GridEnv(spec, seed=seed, headroom_factor=headroom,
                                  voltage_limits=voltage, disturbance_scale=disturbance)
                    row = SASOrchestrator(env, ARMS[arm], calibration[0], seed=seed,
                                          continue_after_handover=True).run()
                    row.update({"physical_config": config, "scenario": scenario, "arm": arm,
                                "seed": seed, "headroom_factor": headroom,
                                "voltage_min": voltage[0], "voltage_max": voltage[1],
                                "disturbance_scale": disturbance, "horizon": a.horizon})
                    rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader(); writer.writerows(rows)
    print("Wrote %d rows to %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
