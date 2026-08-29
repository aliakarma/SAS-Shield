"""Construction and caching of the Layer 1 calibration and hold-out sets.

The calibration set is drawn from a dedicated nominal environment with its own seed,
never from the environment about to be evaluated. Two disjoint stretches are taken: a
calibration stretch used to fit the conformal quantile, and a hold-out stretch used to
measure realised coverage against the nominal 1 - alpha.

The calibration environment is driven by the incumbent controller rather than left
idle. Calibrating on a frozen grid and then deploying under a controller that
redispatches produces a predictor whose acceptance region excludes normal controlled
operation, which is a calibration-set defect rather than a distribution shift. A
deployment calibrates on operational data from the controller it is replacing, and so
does this.

The result is cached on disk because it is identical for every arm and every seed, and
regenerating it for each of the several thousand episodes would dominate the runtime.
"""

import os

import numpy as np

from sas_shield.grid_env import GridEnv
from sas_shield.scenarios import CALIBRATION_SPEC

CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "calibration_set.npz",
)

# The calibration set spans the admissible demand range rather than a single level.
# A predictor calibrated at nominal demand alone rejects ordinary operation at 1.2 of
# nominal, which is a calibration-set defect reported as a distribution shift. The
# manuscript requires the calibration set to be drawn from the deployment
# distribution, and the deployment distribution is the whole operating range.
CALIBRATION_LEVELS = (0.90, 1.00, 1.10, 1.20, 1.30, 1.40)
CALIBRATION_STEPS_PER_LEVEL = 200
HOLDOUT_STEPS_PER_LEVEL = 100
CALIBRATION_SEED = 20260829

def _collect(env, n_steps):
    """Advance the environment under incumbent control, recording telemetry."""
    from sas_shield.agent import IncumbentController

    line_buses = list(
        zip(env.net.line.from_bus.values.tolist(), env.net.line.to_bus.values.tolist())
    )
    controller = IncumbentController(env.gen_min_p, env.gen_max_p, line_buses)

    loads, volts, loading = [], [], []
    for _ in range(n_steps):
        obs = env.observe()
        loads.append(np.asarray(obs["loads_p"], dtype=float))
        volts.append(np.asarray(obs["voltages"], dtype=float))
        loading.append(np.asarray(obs["line_loading"], dtype=float))
        belief = controller.form_belief(obs)
        plan = controller.plan("", obs, belief)
        result = env.step(plan["action"])
        if result["done"]:
            break
    return np.array(loads), np.array(volts), np.array(loading)


def build_calibration(force=False, cache_path=CACHE_PATH):
    """Return ``(calibration_observations, holdout_observations)``."""
    if not force and os.path.exists(cache_path):
        data = np.load(cache_path)
        return (
            _as_observations(data["cal_loads"], data["cal_volts"], data["cal_loading"]),
            _as_observations(data["hold_loads"], data["hold_volts"], data["hold_loading"]),
        )

    from dataclasses import replace

    cal_parts, hold_parts = [], []
    for i, level in enumerate(CALIBRATION_LEVELS):
        spec = replace(CALIBRATION_SPEC, demand_scale=level,
                       name="Calibration_%.2f" % level)
        env = GridEnv(spec, seed=CALIBRATION_SEED + 101 * i)
        cal_parts.append(_collect(env, CALIBRATION_STEPS_PER_LEVEL))
        hold_parts.append(_collect(env, HOLDOUT_STEPS_PER_LEVEL))
    cal = tuple(np.concatenate([part[j] for part in cal_parts]) for j in range(3))
    hold = tuple(np.concatenate([part[j] for part in hold_parts]) for j in range(3))

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        cal_loads=cal[0], cal_volts=cal[1], cal_loading=cal[2],
        hold_loads=hold[0], hold_volts=hold[1], hold_loading=hold[2],
    )
    return (_as_observations(*cal), _as_observations(*hold))


def _as_observations(loads, volts, loading):
    return [
        {"loads_p": loads[i], "voltages": volts[i], "line_loading": loading[i]}
        for i in range(len(loads))
    ]
