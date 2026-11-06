"""Statistical primitives for the frozen revision plan.

The module deliberately operates on episode-level observations. It provides paired
mean estimands, BCa intervals, paired t tests, properly adjusted TOST components, and
episode-cluster bootstrap intervals for adaptive attack ratios. It does not provide
binomial intervals for adaptive attempts.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

try:
    from scipy import stats as _stats
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Revision statistics require scipy.") from exc


def finite(values: Iterable[float]) -> np.ndarray:
    """Return finite numeric values as a one-dimensional array."""
    values = np.asarray(list(values), dtype=float)
    return values[np.isfinite(values)]


def bca_mean_interval(values, *, n_resamples=20_000, alpha=0.05, seed=230922):
    """Mean and BCa confidence interval for independent episode values.

    Constant data have no resampling uncertainty. They receive a point interval and a
    flag rather than an artificial nonzero interval.
    """
    x = finite(values)
    if x.size == 0:
        return {
            "estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
            "ci_method": "empty", "n": 0,
        }
    estimate = float(np.mean(x))
    if x.size == 1 or np.allclose(x, x[0]):
        return {
            "estimate": estimate, "ci_low": estimate, "ci_high": estimate,
            "ci_method": "point_degenerate", "n": int(x.size),
        }

    rng = np.random.default_rng(seed)
    index = rng.integers(0, x.size, size=(n_resamples, x.size))
    bootstrap = x[index].mean(axis=1)
    proportion = float(np.mean(bootstrap < estimate))
    if proportion <= 0.0 or proportion >= 1.0:
        low, high = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2])
        return {
            "estimate": estimate, "ci_low": float(low), "ci_high": float(high),
            "ci_method": "percentile_z0_undefined", "n": int(x.size),
        }

    jackknife = np.array(
        [np.mean(np.delete(x, index)) for index in range(x.size)], dtype=float
    )
    centered = np.mean(jackknife) - jackknife
    denominator = 6.0 * float(np.sum(centered**2) ** 1.5)
    if denominator == 0.0 or not np.isfinite(denominator):
        low, high = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2])
        return {
            "estimate": estimate, "ci_low": float(low), "ci_high": float(high),
            "ci_method": "percentile_acceleration_undefined", "n": int(x.size),
        }

    z0 = float(_stats.norm.ppf(proportion))
    acceleration = float(np.sum(centered**3) / denominator)

    def adjusted_probability(probability):
        z = float(_stats.norm.ppf(probability))
        adjusted = _stats.norm.cdf(
            z0 + (z0 + z) / (1.0 - acceleration * (z0 + z))
        )
        return float(np.clip(adjusted, 0.0, 1.0))

    low, high = np.quantile(
        bootstrap,
        [adjusted_probability(alpha / 2), adjusted_probability(1 - alpha / 2)],
    )
    return {
        "estimate": estimate, "ci_low": float(low), "ci_high": float(high),
        "ci_method": "BCa", "n": int(x.size),
    }


def paired_mean_result(left, right, *, n_resamples=20_000, alpha=0.05, seed=230922):
    """Analyze paired episode differences, preserving every planned finite pair."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError("Paired vectors must have the same shape.")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("Paired analysis requires finite values for every planned pair.")

    difference = left - right
    interval = bca_mean_interval(
        difference, n_resamples=n_resamples, alpha=alpha, seed=seed
    )
    identical = bool(np.all(difference == 0.0))
    constant_nonzero = bool(np.allclose(difference, difference[0]) and not identical)
    if identical:
        p_value = 1.0
        test = "exact_identity"
    elif constant_nonzero:
        p_value = 1.0
        test = "deterministic_nonzero_difference"
    else:
        p_value = float(_stats.ttest_1samp(difference, popmean=0.0).pvalue)
        test = "two_sided_paired_t"

    standard_deviation = float(np.std(difference, ddof=1)) if difference.size > 1 else 0.0
    dz = (
        float(np.mean(difference) / standard_deviation)
        if standard_deviation > 0.0
        else float("nan")
    )
    favorable_nonzero = int(np.sum(difference > 0.0))
    unfavorable_nonzero = int(np.sum(difference < 0.0))
    return {
        "n_pairs": int(difference.size),
        "left_mean": float(np.mean(left)),
        "right_mean": float(np.mean(right)),
        "paired_mean_difference": interval["estimate"],
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "ci_method": interval["ci_method"],
        "difference_test": test,
        "difference_p_raw": p_value,
        "exact_identity": identical,
        "deterministic_nonzero_difference": constant_nonzero,
        "paired_dz": dz,
        "paired_advantage_proportion": float(favorable_nonzero / difference.size),
        "positive_differences": favorable_nonzero,
        "negative_differences": unfavorable_nonzero,
    }


def paired_mean_tost(difference, margin):
    """Return one-sided paired-t TOST components for a paired mean difference."""
    difference = finite(difference)
    if difference.size == 0:
        raise ValueError("TOST requires one or more finite paired differences.")
    if margin <= 0:
        raise ValueError("TOST margin must be positive.")
    if difference.size < 2 or np.allclose(difference, difference[0]):
        return {
            "margin": float(margin), "test": "not_inferential_degenerate",
            "p_lower_raw": 1.0, "p_upper_raw": 1.0,
        }

    standard_error = float(np.std(difference, ddof=1) / math.sqrt(difference.size))
    degrees_of_freedom = int(difference.size - 1)
    lower_t = float((np.mean(difference) + margin) / standard_error)
    upper_t = float((np.mean(difference) - margin) / standard_error)
    return {
        "margin": float(margin),
        "test": "paired_mean_tost",
        "p_lower_raw": float(_stats.t.sf(lower_t, degrees_of_freedom)),
        "p_upper_raw": float(_stats.t.cdf(upper_t, degrees_of_freedom)),
    }


def holm_adjust(p_values):
    """Holm adjustment preserving the full planned family including p=1 members."""
    if any(p is None or not np.isfinite(p) for p in p_values):
        raise ValueError("Holm family contains a missing or non-finite p value.")
    indexed = sorted(enumerate(map(float, p_values)), key=lambda item: item[1])
    total = len(indexed)
    adjusted = [float("nan")] * total
    previous = 0.0
    for rank, (index, p_value) in enumerate(indexed):
        value = min(1.0, (total - rank) * p_value)
        previous = max(previous, value)
        adjusted[index] = previous
    return adjusted


def cluster_ratio_bootstrap(successes, attempts, *, n_resamples=20_000, alpha=0.05,
                            seed=230922):
    """Cluster-bootstrap a pooled adaptive-attempt ratio by resampling episodes."""
    successes = np.asarray(successes, dtype=float)
    attempts = np.asarray(attempts, dtype=float)
    if successes.shape != attempts.shape:
        raise ValueError("Success and attempt vectors must have the same shape.")
    if successes.size == 0 or not np.all(np.isfinite(successes)) or not np.all(np.isfinite(attempts)):
        raise ValueError("Cluster bootstrap requires finite episode counts.")
    if np.any(successes < 0) or np.any(attempts < 0) or np.any(successes > attempts):
        raise ValueError("Episode counts must satisfy 0 <= successes <= attempts.")

    total_attempts = float(np.sum(attempts))
    estimate = float(np.sum(successes) / total_attempts) if total_attempts else float("nan")
    if total_attempts == 0.0:
        return {
            "estimate": estimate, "ci_low": float("nan"), "ci_high": float("nan"),
            "ci_method": "undefined_no_attempts", "episodes": int(successes.size),
        }

    rng = np.random.default_rng(seed)
    index = rng.integers(0, successes.size, size=(n_resamples, successes.size))
    numerator = successes[index].sum(axis=1)
    denominator = attempts[index].sum(axis=1)
    draws = numerator / denominator
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": estimate, "ci_low": float(low), "ci_high": float(high),
        "ci_method": "episode_cluster_percentile_bootstrap",
        "episodes": int(successes.size),
        "total_successes": int(np.sum(successes)),
        "total_attempts": int(total_attempts),
    }

