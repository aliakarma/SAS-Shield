"""Shared fixtures.

The calibration set is session-scoped because building it costs about a minute and it
is identical for every test that needs it.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.agent import ScriptedPlanningAgent
from sas_shield.calibration import build_calibration
from sas_shield.grid_env import GridEnv
from sas_shield.scenarios import SCENARIOS


@pytest.fixture(scope="session")
def calibration():
    return build_calibration(profile="test")


def _line_buses(env):
    return list(
        zip(env.net.line.from_bus.values.tolist(), env.net.line.to_bus.values.tolist())
    )


@pytest.fixture
def nominal_env():
    env = GridEnv(SCENARIOS["S1"], seed=4242)
    agent = ScriptedPlanningAgent(env.gen_min_p, env.gen_max_p, _line_buses(env))
    return env, agent


@pytest.fixture
def stressed_env():
    """An environment advanced until a branch is loaded above the justification band."""
    from dataclasses import replace

    spec = replace(SCENARIOS["S1"], demand_scale=1.45, sigma_load=0.05, horizon=60)
    env = GridEnv(spec, seed=77)
    agent = ScriptedPlanningAgent(env.gen_min_p, env.gen_max_p, _line_buses(env))
    obs = env.observe()
    for _ in range(30):
        if float(np.max(obs["line_loading"])) >= 88.0:
            break
        env.step({"name": "queryPMU", "parameters": {"sensor_id": 0}})
        obs = env.observe()
    return env, agent, obs
