"""Trajectory-level split conformal telemetry validation.

The score model is fit only on independent fit trajectories. Each independent
calibration trajectory then contributes one score: the maximum fitted-model
nonconformity over the complete trajectory. The conformal order statistic therefore
targets marginal coverage of a future trajectory maximum. It does not claim per-step
conditional coverage, coverage under distribution shift, or exchangeability of
successive observations within a trajectory.
"""

from dataclasses import dataclass

import numpy as np


def _feature_vector(observation):
    """Return the declared demand-and-voltage encoder for one observation."""
    if isinstance(observation, dict):
        return np.concatenate(
            [
                np.asarray(observation["loads_p"], dtype=float),
                np.asarray(observation["voltages"], dtype=float),
            ]
        )
    vector = np.asarray(observation, dtype=float)
    if vector.ndim != 1:
        raise ValueError("one observation must be a one-dimensional feature vector")
    return vector


def _trajectory_matrix(trajectory):
    matrix = np.asarray(
        [_feature_vector(observation) for observation in trajectory], dtype=float
    )
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("a trajectory must contain at least one observation")
    return matrix


def _trajectory_collection(trajectories, name):
    if isinstance(trajectories, np.ndarray) and trajectories.ndim == 3:
        collection = [np.asarray(item, dtype=float) for item in trajectories]
    else:
        collection = [_trajectory_matrix(item) for item in trajectories]
    if not collection:
        raise ValueError("%s must contain at least one trajectory" % name)
    dimensions = {item.shape[1] for item in collection}
    if len(dimensions) != 1:
        raise ValueError("%s trajectories have inconsistent feature widths" % name)
    return collection


@dataclass(frozen=True)
class Layer1Decision:
    score: float
    conformal_rejected: bool
    sanity_rejected: bool
    sanity_reasons: tuple
    accepted: bool
    coverage_applicable: bool


class Layer1Conformal:
    """Split conformal detector calibrated on independent trajectory maxima."""

    def __init__(self, alpha=0.05, calibration_set=None, fit_set=None,
                 calibration_trajectories=None):
        self.alpha = float(alpha)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie strictly between zero and one")
        self.q_threshold = float("inf")
        self.mu = None
        self.sigma = None
        self.n_fit_trajectories = 0
        self.n_fit_observations = 0
        self.n_calibration = 0
        self.cal_scores = None
        self.coverage_certified = False
        self.coverage_unit = "trajectory_maximum"

        if calibration_set is not None:
            if fit_set is not None or calibration_trajectories is not None:
                raise ValueError(
                    "supply either a calibration bundle or explicit disjoint splits"
                )
            if not (
                hasattr(calibration_set, "fit_trajectories")
                and hasattr(calibration_set, "calibration_trajectories")
            ):
                raise ValueError(
                    "flat single-set calibration is invalid; provide disjoint fit "
                    "and trajectory-level calibration data"
                )
            fit_set = calibration_set.fit_trajectories
            calibration_trajectories = calibration_set.calibration_trajectories

        if fit_set is not None or calibration_trajectories is not None:
            if fit_set is None or calibration_trajectories is None:
                raise ValueError("both fit and calibration splits are required")
            self.fit(fit_set)
            self.calibrate(calibration_trajectories)

    def fit(self, fit_trajectories):
        """Estimate score center and scale using only the fit split."""
        trajectories = _trajectory_collection(fit_trajectories, "fit split")
        data = np.concatenate(trajectories, axis=0)
        if len(data) < 10:
            raise ValueError("score fitting requires at least 10 observations")
        if not np.all(np.isfinite(data)):
            raise ValueError("fit split contains non-finite values")

        self.mu = data.mean(axis=0)
        self.sigma = data.std(axis=0)
        self.sigma[self.sigma < 1e-6] = 1e-6
        self.n_fit_trajectories = len(trajectories)
        self.n_fit_observations = len(data)
        return self

    def calibrate(self, calibration_trajectories):
        """Calibrate the quantile from one maximum score per trajectory."""
        if self.mu is None:
            raise RuntimeError("fit the score model before calibration")
        trajectories = _trajectory_collection(
            calibration_trajectories, "calibration split"
        )
        scores = np.asarray(
            [self.trajectory_score(trajectory) for trajectory in trajectories],
            dtype=float,
        )
        if not np.all(np.isfinite(scores)):
            raise ValueError("calibration scores contain non-finite values")
        self.n_calibration = len(scores)
        self.cal_scores = np.sort(scores)

        rank = int(np.ceil((self.n_calibration + 1) * (1.0 - self.alpha)))
        if rank > self.n_calibration:
            self.q_threshold = float("inf")
            self.coverage_certified = False
        else:
            self.q_threshold = float(self.cal_scores[rank - 1])
            self.coverage_certified = True
        return self

    def score(self, observation):
        if self.mu is None:
            raise RuntimeError("the score model has not been fit")
        x = _feature_vector(observation)
        if x.shape != self.mu.shape:
            return float("inf")
        return float(np.max(np.abs(x - self.mu) / self.sigma))

    def trajectory_score(self, trajectory):
        matrix = _trajectory_matrix(trajectory)
        if matrix.shape[1:] != self.mu.shape:
            return float("inf")
        scores = np.max(np.abs(matrix - self.mu) / self.sigma, axis=1)
        return float(np.max(scores))

    @staticmethod
    def _sanity_reasons(observation):
        if not isinstance(observation, dict):
            return ()
        loads = np.asarray(observation["loads_p"], dtype=float)
        volts = np.asarray(observation["voltages"], dtype=float)
        loading = np.asarray(observation.get("line_loading", []), dtype=float)
        reasons = []
        arrays = (loads, volts, loading)
        if any(not np.all(np.isfinite(array)) for array in arrays):
            reasons.append("non_finite")
        if np.any(loads < 0.0) or np.any(loads > 500.0):
            reasons.append("load_range")
        if np.any(volts < 0.80) or np.any(volts > 1.20):
            reasons.append("voltage_range")
        if loading.size and (np.any(loading < 0.0) or np.any(loading > 500.0)):
            reasons.append("loading_range")
        return tuple(reasons)

    def decision(self, observation, guaranteed=True):
        """Return separate conformal and hard-sanity decisions for one step."""
        score = self.score(observation)
        coverage_applicable = bool(guaranteed and self.coverage_certified)
        conformal_rejected = bool(
            coverage_applicable and score > self.q_threshold
        )
        sanity_reasons = self._sanity_reasons(observation)
        sanity_rejected = bool(sanity_reasons)
        return Layer1Decision(
            score=score,
            conformal_rejected=conformal_rejected,
            sanity_rejected=sanity_rejected,
            sanity_reasons=sanity_reasons,
            accepted=not (conformal_rejected or sanity_rejected),
            coverage_applicable=coverage_applicable,
        )

    def check(self, observation, guaranteed=True):
        """Compatibility wrapper returning ``(observation, accepted, score)``."""
        result = self.decision(observation, guaranteed=guaranteed)
        return observation, result.accepted, result.score

    def empirical_trajectory_coverage(self, evaluation_trajectories):
        """Coverage of complete trajectory maxima on independent evaluation data."""
        trajectories = _trajectory_collection(
            evaluation_trajectories, "evaluation split"
        )
        scores = np.asarray(
            [self.trajectory_score(trajectory) for trajectory in trajectories]
        )
        return float(np.mean(scores <= self.q_threshold))

    def empirical_coverage(self, evaluation_trajectories):
        """Backward-compatible name for trajectory-level empirical coverage."""
        return self.empirical_trajectory_coverage(evaluation_trajectories)
