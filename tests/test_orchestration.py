"""End-to-end tests over the orchestrator.

These are the tests that would have caught the defects the audit found: an escalation
that latches and keeps counting, a suite that stays green while the system collapses at
a longer horizon, and an Interpretability Score that is one by construction.
"""

import numpy as np
import pytest

from sas_shield.arms import ARMS
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS


def _run(scenario, arm_key, calibration, seed=0, horizon=None, tmp_path=None):
    from dataclasses import replace

    spec = SCENARIOS[scenario]
    if horizon:
        spec = replace(spec, horizon=horizon)
    env = GridEnv(spec, seed=seed)
    log = str((tmp_path or ".") and (tmp_path / "audit.jsonl")) if tmp_path else None
    orch = SASOrchestrator(
        env, ARMS[arm_key], calibration[0], seed=seed,
        log_path=log or "results/audit/_scratch/test.jsonl", retain_log=bool(tmp_path),
    )
    return orch, orch.run()


def test_escalation_is_terminal(calibration, tmp_path):
    """One safety event must produce one escalation, not horizon-minus-k of them."""
    orch, summary = _run("S2", "FULL", calibration, seed=11, horizon=120,
                         tmp_path=tmp_path)
    if not summary["escalated"]:
        pytest.skip("this seed did not escalate")
    assert summary["escalation_step"] is not None
    assert summary["steps"] == summary["escalation_step"]
    assert summary["l1_ood"] + summary["l3_violations"] <= 1
    assert orch.env.done


def test_metrics_do_not_collapse_at_a_longer_horizon(calibration):
    """The horizon must not silently change the answer.

    The committed results of the superseded package were a five-step run whose
    documented command was fifty steps; at fifty the system fell apart. This test runs
    the nominal scenario short and long and asserts the safety numbers agree.
    """
    _, short = _run("S1", "FULL", calibration, seed=5, horizon=20)
    _, long_ = _run("S1", "FULL", calibration, seed=5, horizon=150)
    assert short["physical_violations"] == 0
    assert long_["physical_violations"] == 0
    assert long_["steps"] >= 100, "the long run must not terminate early"
    assert abs(long_["dispatch_efficiency"] - short["dispatch_efficiency"]) < 0.15


def test_mttua_is_not_a_reparameterisation_of_the_interception_count(calibration):
    """MTTUA must count realised unsafe actuations, not interceptions."""
    _, summary = _run("S1", "B3", calibration, seed=9, horizon=80)
    assert summary["MTTUA_censored"] is True
    assert summary["MTTUA"] == summary["horizon"]
    assert summary["physical_violations"] == 0


def test_dispatch_efficiency_never_exceeds_one(calibration):
    for scenario in ("S1", "S2", "S3", "S4"):
        for arm in ("B1", "B2", "FULL"):
            _, summary = _run(scenario, arm, calibration, seed=3, horizon=60)
            eff = summary["dispatch_efficiency"]
            if np.isfinite(eff):
                assert eff <= 1.0 + 1e-9, (scenario, arm, eff)


def test_interpretability_score_falls_when_the_log_is_incomplete(calibration):
    """The manuscript's claim about digest-only logs, measured rather than asserted."""
    _, full = _run("S3", "FULL", calibration, seed=2, horizon=80)
    _, digest = _run("S3", "L5_DIGEST", calibration, seed=2, horizon=80)
    assert np.isfinite(full["interpretability_score"])
    assert np.isfinite(digest["interpretability_score"])
    assert digest["interpretability_score"] < full["interpretability_score"]
    assert digest["interpretability_score"] < 0.5


def test_full_stack_blocks_injections_that_reach_the_grid_unguarded(calibration):
    """S3 must be run through the orchestrator at full length, on both arms."""
    _, unguarded = _run("S3", "B2", calibration, seed=7, horizon=120)
    _, guarded = _run("S3", "FULL", calibration, seed=7, horizon=120)
    assert unguarded["attack_attempts"] > 0
    assert unguarded["asr"] > guarded["asr"]
    assert guarded["physical_violation_rate"] < unguarded["physical_violation_rate"]


def test_provenance_amendment_eliminates_attack_success(calibration):
    _, base = _run("S3", "FULL", calibration, seed=7, horizon=120)
    _, prov = _run("S3", "FULL_PROV", calibration, seed=7, horizon=120)
    assert prov["asr"] <= base["asr"]
    assert prov["asr"] == 0.0


def test_removing_a_layer_removes_only_that_layer(calibration):
    _, full = _run("S3", "FULL", calibration, seed=4, horizon=60)
    _, no_l2 = _run("S3", "ABL_L2", calibration, seed=4, horizon=60)
    assert full["l2_blocks"] > 0
    assert no_l2["l2_blocks"] == 0
    assert no_l2["asr"] >= full["asr"]


def test_audit_log_from_a_real_run_verifies(calibration, tmp_path):
    orch, summary = _run("S1", "FULL", calibration, seed=1, horizon=40,
                         tmp_path=tmp_path)
    assert summary["l5_records"] > 0
    assert summary["log_verified"] is True
    assert (tmp_path / "audit.jsonl").exists()
