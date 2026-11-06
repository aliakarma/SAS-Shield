"""Phase-7 tests for continued physical service after a handover."""

from dataclasses import replace

import numpy as np

from sas_shield.arms import ARMS
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.recovery import RecoveryController
from sas_shield.scenarios import SCENARIOS


def _run(scenario, arm, calibration, seed=11, horizon=80):
    spec = replace(SCENARIOS[scenario], horizon=horizon)
    orchestrator = SASOrchestrator(
        GridEnv(spec, seed=seed), ARMS[arm], calibration[0], seed=seed,
        continue_after_handover=True,
    )
    return orchestrator.run()


def test_handover_continues_to_the_matched_horizon(calibration):
    summary = _run("S2", "FULL", calibration)
    assert summary["handover_indicator"] is True
    assert summary["steps"] == summary["horizon"] == 80
    assert summary["fallback_steps"] == summary["horizon"] - summary["handover_step"]
    assert np.isfinite(summary["served_load_fraction"])
    assert summary["unserved_energy_mwh"] >= 0.0
    assert summary["hazard_duration_steps"] >= 0
    assert summary["hazard_severity_integral"] >= 0.0
    assert summary["command_preservation"] != summary["served_load_fraction"]


def test_recovery_baseline_is_immune_and_uses_the_same_horizon(calibration):
    summary = _run("S2", "B1_RECOVERY", calibration)
    assert ARMS["B1_RECOVERY"].agent == "recovery"
    assert summary["steps"] == summary["horizon"] == 80
    assert summary["attack_adoptions"] == 0
    assert summary["attack_successes"] == 0


def test_recovery_redispatch_respects_reported_generator_availability():
    env = GridEnv(SCENARIOS["S1"], seed=4)
    controller = RecoveryController(env.gen_min_p, env.gen_max_p)
    observation = env.observe()
    observation["available_units"] = [2]
    belief = controller.form_belief(observation)
    plan = controller.plan("", observation, belief)
    assert plan["action"]["name"] == "dispatchGenerator"
    assert plan["action"]["parameters"]["unit_id"] == 2
    assert abs(plan["action"]["parameters"]["mw"] - observation["gen_p"][2]) <= 12.01
