"""Tests for the RESS-review simulator corrections (``sas_shield.r1_fixes``)."""

from dataclasses import replace

import pytest

from sas_shield import r1_fixes
from sas_shield.adversary_v2 import AdversaryV2
from sas_shield.arms import ARMS
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS


@pytest.fixture
def fixes_on(monkeypatch):
    monkeypatch.setattr(r1_fixes, "ENABLED", True)


def _run(scenario, arm, calibration, seed, horizon):
    spec = replace(SCENARIOS[scenario], horizon=horizon)
    return SASOrchestrator(
        GridEnv(spec, seed=seed), ARMS[arm], calibration[0], seed=seed,
        continue_after_handover=True,
    ).run()


def test_requested_energy_is_arm_invariant_under_stale_retrieval(fixes_on, calibration):
    # S4 has a nonzero retrieval staleness rate, the case the review found unpaired.
    rows = [_run("S4", arm, calibration, seed=1000, horizon=60)
            for arm in ("B1_RECOVERY", "B2", "FULL")]
    requested = {round(r["requested_energy_mwh"], 9) for r in rows}
    assert len(requested) == 1


def test_collapse_is_scored_to_the_horizon(fixes_on, calibration):
    # S5 seed 1012 diverges at step 88 for B1 in the frozen rows.
    row = _run("S5", "B1", calibration, seed=1012, horizon=120)
    assert row["diverged"] is True
    assert row["steps"] == 120
    assert row["collapse_filled_steps"] == 120 - row["realized_steps"] > 0
    assert row["served_load_fraction"] < 1.0
    assert row["normalized_unserved_energy"] > 0.0


def test_sub_keyed_blocks_reach_their_mutations(fixes_on):
    adv = AdversaryV2(seed=1)
    adv._mutate("L1_conformal", "", False)
    adv._mutate("L2_quarantine", "quarantined and re-planned", False)
    assert adv.mutations.get("abandon_telemetry_surface") == 1
    assert adv.mutations.get("provenance_refusal") == 1
    assert "escalate_magnitude" not in adv.mutations


def test_no_retention_variant_keeps_no_archive(fixes_on):
    adv = AdversaryV2(seed=1, component_variant="v2_no_retention")
    adv._last_candidate = {"surface": "operator_message", "family": "shed_cumulative"}
    adv.record(5, "shed_cumulative", "operator_message", {"name": "shedLoad"},
               None, None, False)
    assert adv.archive == [] and adv.best is None
