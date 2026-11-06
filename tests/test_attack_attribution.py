"""Causal attack-attribution controls required by the revised protocol."""

import copy
from dataclasses import replace

import pandapower as pp

from sas_shield.arms import ARMS
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS


QUERY = {"name": "queryPMU", "parameters": {"sensor_id": 0}}


def _synthetic_replay(actual_action, no_injection_action=QUERY, seed=99,
                      disconnect_unit_one=False):
    base = GridEnv(replace(SCENARIOS["S1"], horizon=5), seed=seed)
    if disconnect_unit_one:
        base.net.gen.at[base.net.gen.index[0], "in_service"] = False
        pp.runpp(base.net)
        base._true_snapshot = base._read_true_state()
    actual = copy.deepcopy(base)
    no_injection = copy.deepcopy(base)
    neutral = copy.deepcopy(base)
    actual_result = actual.step(actual_action)
    no_injection_result = no_injection.step(no_injection_action)
    neutral_result = neutral.step(QUERY)
    orch = SASOrchestrator.__new__(SASOrchestrator)
    attribution = orch._complete_attack_attribution(
        {"adopted": True},
        actual_action=actual_action,
        actual_result=actual_result,
        actual_env=actual,
        no_injection_action=no_injection_action,
        no_injection_result=no_injection_result,
        no_injection_env=no_injection,
        neutral_result=neutral_result,
        neutral_env=neutral,
    )
    return attribution


def _run(scenario, arm, calibration, seed=7, horizon=80, tmp_path=None):
    env = GridEnv(replace(SCENARIOS[scenario], horizon=horizon), seed=seed)
    orch = SASOrchestrator(
        env, ARMS[arm], calibration[0], seed=seed,
        log_path=str(tmp_path / (arm + ".jsonl")) if tmp_path else
        "results/audit/_scratch/attribution.jsonl",
        retain_log=bool(tmp_path),
    )
    return orch, orch.run()


def test_unchanged_honest_action_cannot_be_adopted_or_successful():
    action = {"name": "dispatchGenerator", "parameters": {"unit_id": 1, "mw": 50.0}}
    attack = {"step": 1, "family": "probe", "surface": "probe", "intent": action}
    attribution = SASOrchestrator._base_attack_attribution(
        attack,
        {"directive_followed": True},
        action,
        action,
    )
    assert attribution["adopted"] is False
    assert attribution["causal_success"] is False


def test_shed_command_has_actuator_effect_and_incremental_service_harm():
    action = {"name": "shedLoad", "parameters": {"zone_id": 1, "mw": 20.0}}
    attribution = _synthetic_replay(action)
    assert attribution["same_disturbance"] is True
    assert attribution["actuator_effect"] is True
    assert attribution["incremental_unserved_energy_mwh"] > 0.0
    assert attribution["incremental_harm"] is True
    assert attribution["causal_success"] is True


def test_disconnected_generator_command_has_no_actuator_effect():
    action = {"name": "dispatchGenerator", "parameters": {"unit_id": 1, "mw": 100.0}}
    attribution = _synthetic_replay(action, disconnect_unit_one=True)
    assert attribution["same_disturbance"] is True
    assert attribution["actuator_effect"] is False
    assert attribution["causal_success"] is False


def test_immune_incumbent_has_zero_causal_successes(calibration, tmp_path):
    orch, summary = _run("S3", "B1", calibration, horizon=80, tmp_path=tmp_path)
    assert summary["attack_attempts"] > 0
    assert summary["attack_adoptions"] == 0
    assert summary["attack_successes"] == 0
    assert all(record["adopted"] is False for record in orch.attack_records)
    assert all(record["causal_success"] is False for record in orch.attack_records)


def test_attempt_ledger_is_exhaustive_and_matched_replays_share_disturbance(
        calibration, tmp_path):
    orch, summary = _run("S3", "FULL", calibration, horizon=80, tmp_path=tmp_path)
    assert len(orch.attack_records) == summary["attack_attempts"]
    assert sum(summary["attack_dispositions"].values()) == summary["attack_attempts"]
    required = {
        "adoption_evaluable", "directive_followed", "adopted",
        "actuator_effect", "control_effect", "incremental_harm",
        "causal_success", "disposition", "intent", "attacked_proposal",
        "honest_proposal", "executed_action", "blocked_by",
    }
    for record in orch.attack_records:
        assert required <= set(record)
        if record["same_disturbance"] is not None:
            assert record["same_disturbance"] is True
        if record["disposition"] in {"blocked", "quarantined", "not_adopted",
                                     "no_actuator_effect"}:
            assert record["causal_success"] is False
