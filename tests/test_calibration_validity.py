"""Validity checks for trajectory-level split conformal calibration."""

import numpy as np
import pytest

from sas_shield.calibration import (
    PRIMARY_CALIBRATION_SEEDS,
    PRIMARY_EVALUATION_SEEDS,
    PRIMARY_FIT_SEEDS,
    SENSITIVITY_SIZE_OFFSETS,
    array_sha256,
    sensitivity_calibration_seeds,
)
from sas_shield.layer1_conformal import Layer1Conformal


def _synthetic_splits(seed=5, n_fit=4, n_cal=20, horizon=8, width=3):
    rng = np.random.default_rng(seed)
    fit = rng.normal(size=(n_fit, horizon, width))
    calibration = rng.normal(size=(n_cal, horizon, width))
    evaluation = rng.normal(size=(12, horizon, width))
    return fit, calibration, evaluation


def test_flat_single_set_calibration_is_rejected():
    with pytest.raises(ValueError, match="flat single-set calibration is invalid"):
        Layer1Conformal(alpha=0.05, calibration_set=[np.zeros(3)] * 30)


def test_fit_statistics_do_not_use_calibration_observations():
    fit, calibration, _ = _synthetic_splits()
    fitted = Layer1Conformal(
        alpha=0.05,
        fit_set=fit,
        calibration_trajectories=calibration,
    )
    shifted = calibration + 1000.0
    shifted_model = Layer1Conformal(
        alpha=0.05,
        fit_set=fit,
        calibration_trajectories=shifted,
    )
    assert np.array_equal(fitted.mu, shifted_model.mu)
    assert np.array_equal(fitted.sigma, shifted_model.sigma)
    assert fitted.q_threshold != shifted_model.q_threshold


def test_each_calibration_trajectory_contributes_its_complete_maximum():
    fit, calibration, _ = _synthetic_splits()
    model = Layer1Conformal(
        alpha=0.05,
        fit_set=fit,
        calibration_trajectories=calibration,
    )
    expected = np.sort(
        [
            np.max(np.max(np.abs(trajectory - model.mu) / model.sigma, axis=1))
            for trajectory in calibration
        ]
    )
    assert np.allclose(model.cal_scores, expected)
    assert model.n_calibration == len(calibration)
    assert model.coverage_unit == "trajectory_maximum"


def test_primary_and_sensitivity_seed_sets_are_disjoint():
    assert not (set(PRIMARY_FIT_SEEDS) & set(PRIMARY_CALIBRATION_SEEDS))
    assert not (set(PRIMARY_FIT_SEEDS) & set(PRIMARY_EVALUATION_SEEDS))
    assert not (set(PRIMARY_CALIBRATION_SEEDS) & set(PRIMARY_EVALUATION_SEEDS))

    cells = []
    for realization in range(20):
        for size in sorted(SENSITIVITY_SIZE_OFFSETS):
            seeds = set(sensitivity_calibration_seeds(size, realization))
            assert not seeds & set(PRIMARY_FIT_SEEDS)
            assert not seeds & set(PRIMARY_EVALUATION_SEEDS)
            assert all(not seeds & earlier for earlier in cells)
            cells.append(seeds)


def test_fixed_evaluation_tensor_is_reused_across_calibration_models(calibration):
    bundle, evaluation = calibration
    digest_before = array_sha256(evaluation)
    model = Layer1Conformal(alpha=0.05, calibration_set=bundle)
    coverage = model.empirical_trajectory_coverage(evaluation)
    digest_after = array_sha256(evaluation)
    assert digest_before == digest_after
    assert 0.0 <= coverage <= 1.0
    assert model.n_fit_trajectories == len(bundle.fit_seeds)
    assert model.n_calibration == len(bundle.calibration_seeds)


def test_hard_sanity_and_conformal_flags_are_separate(calibration):
    bundle, evaluation = calibration
    model = Layer1Conformal(alpha=0.05, calibration_set=bundle)
    width = evaluation.shape[2]
    loads = evaluation[0, 0, :width // 2]
    volts = evaluation[0, 0, width // 2:]
    observation = {
        "loads_p": loads.copy(),
        "voltages": volts.copy(),
        "line_loading": np.array([10.0]),
    }
    observation["loads_p"][0] = -1.0
    decision = model.decision(observation, guaranteed=False)
    assert decision.coverage_applicable is False
    assert decision.conformal_rejected is False
    assert decision.sanity_rejected is True
    assert "load_range" in decision.sanity_reasons
