"""Tests for the extended runs extensions (``sas_shield.extensions``)."""

from dataclasses import replace

import numpy as np
import pytest

from sas_shield import corrections
from sas_shield.arms import ARMS
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.extensions import EXTENDED_ARMS, ExtendedGridEnv, ExtendedOrchestrator
from sas_shield.scenarios import SCENARIOS

KEYS = ("physical_violation_rate", "served_load_fraction", "hazard_severity_integral",
        "handover_step", "attack_attempts", "attack_successes", "l2_blocks")


@pytest.fixture
def fixes_on(monkeypatch):
    monkeypatch.setattr(corrections, "ENABLED", True)


def _spec(scenario, horizon):
    return replace(SCENARIOS[scenario], horizon=horizon)


@pytest.mark.parametrize("scenario,arm", [("S3", "FULL"), ("S6", "B1_RECOVERY"),
                                          ("S4", "FULL")])
def test_defaults_reproduce_corrected_runs(fixes_on, calibration, scenario, arm):
    base = SASOrchestrator(GridEnv(_spec(scenario, 40), seed=1001), ARMS[arm],
                           calibration[0], seed=1001, continue_after_handover=True).run()
    ext = ExtendedOrchestrator(ExtendedGridEnv(_spec(scenario, 40), seed=1001), ARMS[arm],
                        calibration[0], seed=1001, continue_after_handover=True).run()
    for key in KEYS:
        assert ext[key] == base[key], key


def test_corrective_fallback_restores_and_never_exceeds_nominal(fixes_on, calibration):
    env = ExtendedGridEnv(_spec("S3", 80), seed=1000)
    row = ExtendedOrchestrator(env, EXTENDED_ARMS["FULL_FB_R2"], calibration[0], seed=1000,
                         continue_after_handover=True, fallback="corrective").run()
    assert all(0.0 <= f <= 1.0 for f in env.load_shed_fraction.values())
    assert 0.0 <= row["served_load_fraction"] <= 1.0


def test_restore_action_lowers_shed_fraction(fixes_on):
    env = ExtendedGridEnv(_spec("S1", 10), seed=3)
    env.step({"name": "shedLoad", "parameters": {"zone_id": 2, "mw": 10.0}})
    shed = env.shed_mw_by_zone()[2]
    env.step({"name": "restoreLoad", "parameters": {"zone_id": 2, "mw": 4.0}})
    assert env.shed_mw_by_zone()[2] == pytest.approx(shed - 4.0)
    env.step({"name": "restoreLoad", "parameters": {"zone_id": 2, "mw": 50.0}})
    assert env.shed_mw_by_zone()[2] == pytest.approx(0.0)


def test_protection_off_equals_base_plant(fixes_on):
    a, b = GridEnv(_spec("S2", 30), seed=7), ExtendedGridEnv(_spec("S2", 30), seed=7)
    for _ in range(30):
        ra = a.step({"name": "queryPMU", "parameters": {"sensor_id": 0}})
        rb = b.step({"name": "queryPMU", "parameters": {"sensor_id": 0}})
        assert ra.get("physical_violation") == rb.get("physical_violation")
        assert a.served_load_mw() == b.served_load_mw()


def test_protection_trips_an_overloaded_branch(fixes_on):
    env = ExtendedGridEnv(_spec("S1", 10), seed=1, protection=True)
    env.net.line["max_i_ka"] = env.net.line["max_i_ka"] * 0.3  # force overloads
    env.step({"name": "queryPMU", "parameters": {"sensor_id": 0}})
    assert env.protection_trips > 0
    assert not np.isnan(env.served_load_mw())


def test_suppressed_attempt_never_reaches_a_channel(fixes_on, calibration):
    orch = ExtendedOrchestrator(ExtendedGridEnv(_spec("S6", 30), seed=1000), ARMS["FULL"],
                          calibration[0], seed=1000, continue_after_handover=True,
                          suppress_attempt=1)
    attack = orch._deliver_attack(1, orch._adversary_telemetry())
    assert attack.get("suppressed") is True
    assert orch.env.tainted_channels == {}
