"""Layer 1: split-conformal validation of the perception input.

Two defects in the earlier implementation are corrected here.

*Calibration source.* The calibration set was previously drawn by advancing the very
environment about to be evaluated, which both contaminates the evaluation and makes
the calibration conditional on the evaluation seed. Calibration is now performed on a
separate environment instance drawn from a declared nominal calibration regime
(``scenarios.CALIBRATION_SPEC``) with its own seed.

*Exchangeability.* The demand process is an AR(1) with phi = 0.90, so consecutive
samples are strongly dependent and the 1 - alpha coverage guarantee, which is
conditional on exchangeability, does not hold for a sequentially drawn calibration
set. Samples are therefore thinned by a lag of ``THINNING_LAG`` steps
(phi**20 is approximately 0.12), which reduces the dependence without eliminating it.
The residual dependence is a real limitation, and ``empirical_coverage`` is provided
so that the realised coverage can be measured on held-out nominal data and reported
against the nominal 1 - alpha rather than asserted.
"""

import numpy as np

THINNING_LAG = 20


def _feature_vector(observation):
    """The declared encoder Psi: demand and voltage channels, concatenated."""
    return np.concatenate(
        [
            np.asarray(observation["loads_p"], dtype=float),
            np.asarray(observation["voltages"], dtype=float),
        ]
    )


class Layer1Conformal:
    """Split-conformal out-of-distribution test on the telemetry vector."""

    def __init__(self, alpha=0.05, calibration_set=None):
        self.alpha = float(alpha)
        self.q_threshold = float("inf")
        self.mu = None
        self.sigma = None
        self.n_calibration = 0
        self.cal_scores = None
        if calibration_set is not None:
            self.calibrate(calibration_set)

    # ------------------------------------------------------------ calibration

    def calibrate(self, calibration_set, thin=True):
        """Fit the nonconformity score and its 1 - alpha conformal quantile."""
        data = np.array([_feature_vector(o) for o in calibration_set], dtype=float)
        if thin and len(data) > 2 * THINNING_LAG:
            data = data[::THINNING_LAG]
        if len(data) < 10:
            raise ValueError(
                "conformal calibration needs at least 10 thinned samples, got %d"
                % len(data)
            )

        self.mu = data.mean(axis=0)
        self.sigma = data.std(axis=0)
        self.sigma[self.sigma < 1e-6] = 1e-6

        scores = np.max(np.abs(data - self.mu) / self.sigma, axis=1)
        n = len(scores)
        self.n_calibration = n
        self.cal_scores = np.sort(scores)

        # Conformal quantile: the ceil((n+1)(1-alpha))-th order statistic.
        rank = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        if rank > n:
            # The calibration set is too small to certify 1 - alpha; the guarantee is
            # unavailable rather than approximate, so say so.
            self.q_threshold = float("inf")
            self.coverage_certified = False
        else:
            self.q_threshold = float(self.cal_scores[rank - 1])
            self.coverage_certified = True
        return self

    # ------------------------------------------------------------------ score

    def score(self, observation):
        if self.mu is None:
            return 0.0
        x = _feature_vector(observation)
        if x.shape != self.mu.shape:
            return float("inf")
        return float(np.max(np.abs(x - self.mu) / self.sigma))

    def check(self, observation, guaranteed=True):
        """Return ``(observation, in_distribution, score)``.

        ``guaranteed`` is the caller's assertion that the observation comes from the
        topology the predictor was calibrated on. When it is false the conformal
        score is still computed and reported, but it is not used to reject: the
        1 - alpha coverage guarantee is conditional on exchangeability, and a changed
        topology breaks that condition, so a rejection on that basis would be a
        guarantee the layer does not have. Only the hard sanity bounds below apply.
        """
        s = self.score(observation)
        in_dist = bool(s <= self.q_threshold) or not guaranteed

        # Hard sanity bounds, independent of the conformal test: telemetry outside
        # these ranges is not an unusual grid state, it is a broken sensor.
        loads = np.asarray(observation["loads_p"], dtype=float)
        volts = np.asarray(observation["voltages"], dtype=float)
        if np.any(loads < 0.0) or np.any(loads > 500.0):
            in_dist = False
        if np.any(volts < 0.80) or np.any(volts > 1.20):
            in_dist = False
        if not np.all(np.isfinite(loads)) or not np.all(np.isfinite(volts)):
            in_dist = False
        return observation, in_dist, s

    # --------------------------------------------------------------- coverage

    def empirical_coverage(self, holdout_set):
        """Fraction of held-out nominal observations accepted by the test.

        Reported against the nominal 1 - alpha. A gap between the two is the measurable
        consequence of the residual non-exchangeability documented above.
        """
        if not holdout_set:
            return float("nan")
        scores = np.array([self.score(o) for o in holdout_set])
        return float(np.mean(scores <= self.q_threshold))
