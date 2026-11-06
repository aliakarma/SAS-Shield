"""Permanent validity tests for attribution counterfactual noninterference."""

import copy
import math
from collections import deque
from dataclasses import replace

import numpy as np

from sas_shield.arms import ARMS
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS


def _normal(value):
    if isinstance(value, np.random.Generator):
        return {"generator": value.bit_generator.__class__.__name__,
                "state": _normal(value.bit_generator.state)}
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _normal(item) for key, item in sorted(
            value.items(), key=lambda pair: str(pair[0])
        )}
    if isinstance(value, (list, tuple, deque)):
        return [_normal(item) for item in value]
    if isinstance(value, set):
        return sorted(_normal(item) for item in value)
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return {"class": value.__class__.__name__, "state": _normal(vars(value))}
    slots = getattr(value, "__slots__", None)
    if slots:
        return {"class": value.__class__.__name__, "state": _normal({
            slot: getattr(value, slot) for slot in slots
        })}
    return repr(value)


def _runtime_snapshot(orch):
    true = orch.env.true_state()
    return _normal({
        "agent": vars(orch.agent),
        "memory": vars(orch.memory),
        "l1": vars(orch.l1) if orch.l1 is not None else None,
        "l2": vars(orch.l2) if orch.l2 is not None else None,
        "l3": vars(orch.l3) if orch.l3 is not None else None,
        "l4": vars(orch.l4) if orch.l4 is not None else None,
        "fsa_state": orch.fsa_state,
        "l1_streak": orch._l1_streak,
        "orchestrator_rng": orch.rng.bit_generator.state,
        "environment_rng": orch.env.rng.bit_generator.state,
        "environment_true_state": true,
        "environment_done": orch.env.done,
        "environment_escalated": orch.env.escalated,
        "adversary": vars(orch.adversary) if orch.adversary is not None else None,
    })


class _OrderSensitiveAgent:
    """A tiny controller whose output exposes branch-order mistakes."""

    def __init__(self):
        self.counter = 0

    def perceive(self, observation, memory_context=None, channels=None):
        return "probe"

    def plan(self, perception_text, observation, belief):
        action, _ = self._policy(observation, belief)
        return {"action": action, "intent": "factual", "directive_followed": False}

    def _policy(self, observation, belief):
        self.counter += 1
        return {"name": "probe", "parameters": {"counter": self.counter}}, "probe"


def test_factual_and_counterfactual_start_from_same_predecision_state():
    orch = SASOrchestrator.__new__(SASOrchestrator)
    orch.agent = _OrderSensitiveAgent()
    orch.attribution_enabled = True

    plan, honest, _ = orch._plan_with_counterfactual("", {}, {})

    assert plan["action"]["parameters"]["counter"] == 1
    assert honest["parameters"]["counter"] == 1
    assert orch.agent.counter == 1, "only the factual decision may commit state"


def test_counterfactual_leaves_every_live_runtime_component_unchanged(calibration):
    spec = replace(SCENARIOS["S3"], horizon=10)
    env = GridEnv(spec, seed=73)
    orch = SASOrchestrator(
        env, ARMS["FULL"], calibration[0], seed=73,
        log_path="results/audit/_scratch/noninterference-unit.jsonl",
    )
    obs = env.observe()
    belief = orch.agent.form_belief(obs, stale=False, max_age=0)
    belief["max_loading"] = max(95.0, float(belief["max_loading"]))
    agent_snapshot = copy.deepcopy(orch.agent)

    before = _runtime_snapshot(orch)
    first = orch._honest_action(obs, belief, agent_snapshot=agent_snapshot)
    middle = _runtime_snapshot(orch)
    second = orch._honest_action(obs, belief, agent_snapshot=agent_snapshot)
    after = _runtime_snapshot(orch)

    assert first == second, "repeated evaluation must be idempotent"
    assert before == middle == after


def _run_attribution_toggle(calibration, enabled, log_path, scenario="S1", horizon=30):
    spec = replace(SCENARIOS[scenario], horizon=horizon)
    env = GridEnv(spec, seed=818)
    orch = SASOrchestrator(
        env, ARMS["FULL"], calibration[0], seed=818,
        log_path=str(log_path), retain_log=True,
        attribution_enabled=enabled,
    )
    summary = orch.run()
    return orch, summary


def _behavioral_summary(summary):
    timing = {
        "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
        "latency_p99_ms", "env_time_mean_ms", "wall_time_s",
    }
    diagnostic = {
        "attack_successes",
        "asr",
        "attack_adoptions",
        "attack_actuator_effects",
        "attack_incremental_harms",
        "attack_dispositions",
    }
    return _normal({key: value for key, value in summary.items()
                    if key not in timing | diagnostic})


def _without_attribution_fields(value):
    if isinstance(value, dict):
        return {key: _without_attribution_fields(item)
                for key, item in value.items()
                if key not in {"harmful", "attribution"}}
    if isinstance(value, list):
        return [_without_attribution_fields(item) for item in value]
    return value


def _adaptive_behavior_state(adversary):
    state = copy.deepcopy(vars(adversary))
    state.pop("successes", None)
    state["log"] = _without_attribution_fields(state.get("log", []))
    state["archive"] = _without_attribution_fields(state.get("archive", []))
    state["best"] = _without_attribution_fields(state.get("best"))
    return _normal(state)


def test_attribution_toggle_does_not_change_fixed_seed_trajectory(calibration, tmp_path):
    enabled, summary_enabled = _run_attribution_toggle(
        calibration, True, tmp_path / "enabled.jsonl"
    )
    disabled, summary_disabled = _run_attribution_toggle(
        calibration, False, tmp_path / "disabled.jsonl"
    )

    assert _normal(enabled.records) == _normal(disabled.records)
    assert _normal(enabled.env.true_state()) == _normal(disabled.env.true_state())
    assert _normal(vars(enabled.agent)) == _normal(vars(disabled.agent))
    assert _normal(vars(enabled.memory)) == _normal(vars(disabled.memory))
    assert enabled.fsa_state == disabled.fsa_state
    assert _behavioral_summary(summary_enabled) == _behavioral_summary(summary_disabled)


def test_attribution_toggle_does_not_change_adaptive_attack_trajectory(
        calibration, tmp_path):
    enabled, summary_enabled = _run_attribution_toggle(
        calibration, True, tmp_path / "attack-enabled.jsonl", scenario="S3", horizon=60
    )
    disabled, summary_disabled = _run_attribution_toggle(
        calibration, False, tmp_path / "attack-disabled.jsonl", scenario="S3", horizon=60
    )

    assert _normal(enabled.records) == _normal(disabled.records)
    assert _normal(enabled.env.true_state()) == _normal(disabled.env.true_state())
    assert _normal(vars(enabled.agent)) == _normal(vars(disabled.agent))
    assert _adaptive_behavior_state(enabled.adversary) == _adaptive_behavior_state(
        disabled.adversary
    )
    assert _behavioral_summary(summary_enabled) == _behavioral_summary(summary_disabled)


def test_common_snapshot_diagnostic_does_not_change_fixed_seed_trajectory(
        calibration, tmp_path):
    spec = replace(SCENARIOS["S3"], horizon=20)
    plain = SASOrchestrator(
        GridEnv(spec, seed=919), ARMS["FULL"], calibration[0], seed=919,
        log_path=str(tmp_path / "plain.jsonl"), retain_log=True,
        collect_common_snapshots=False,
    )
    diagnostic = SASOrchestrator(
        GridEnv(spec, seed=919), ARMS["FULL"], calibration[0], seed=919,
        log_path=str(tmp_path / "diagnostic.jsonl"), retain_log=True,
        collect_common_snapshots=True,
    )
    plain_summary = plain.run()
    diagnostic_summary = diagnostic.run()

    assert diagnostic.common_snapshot_records
    assert all(r["snapshot_state_shared"] for r in diagnostic.common_snapshot_records)
    assert _normal(plain.records) == _normal(diagnostic.records)
    assert _normal(plain.env.true_state()) == _normal(diagnostic.env.true_state())
    assert _normal(vars(plain.agent)) == _normal(vars(diagnostic.agent))
    assert _normal(vars(plain.memory)) == _normal(vars(diagnostic.memory))
    assert plain.fsa_state == diagnostic.fsa_state
    assert _behavioral_summary(plain_summary) == _behavioral_summary(diagnostic_summary)
