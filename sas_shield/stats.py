"""Statistical reporting helpers.

The protocol asks for confidence intervals from the seed distribution, a stated test
for between-arm comparisons paired where arms share scenario draws, and an effect
size. All three are here, and the seed distribution itself is written out by the
runner so that a reader can inspect its shape rather than take a summary on trust.
"""

import numpy as np

try:
    from scipy import stats as _scipy_stats

    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    SCIPY_AVAILABLE = False


def bootstrap_ci(values, statistic=np.mean, n_resamples=10000, alpha=0.05, seed=0):
    """Percentile bootstrap interval for a statistic of the seed distribution."""
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    if values.size == 1:
        v = float(values[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_resamples, values.size))
    draws = statistic(values[idx], axis=1)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(statistic(values)), float(lo), float(hi)


def paired_comparison(a, b, seed=0):
    """Compare two arms over shared seeds.

    Returns the mean difference, its bootstrap interval, the Wilcoxon signed-rank
    p-value where SciPy is available, and a paired Cliff's delta as a non-parametric
    effect size. Pairing is on seed index, which is valid because both arms see the
    same scenario draw for a given seed.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size == 0:
        return {"n": 0, "mean_diff": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_value": float("nan"),
                "cliffs_delta": float("nan"), "test": "none"}

    diff = a - b
    mean_diff, lo, hi = bootstrap_ci(diff, seed=seed)

    p_value = float("nan")
    test = "none"
    if SCIPY_AVAILABLE and a.size >= 5:
        if np.allclose(diff, 0.0):
            p_value, test = 1.0, "wilcoxon (all differences zero)"
        else:
            try:
                p_value = float(
                    _scipy_stats.wilcoxon(a, b, zero_method="zsplit").pvalue
                )
                test = "wilcoxon signed-rank"
            except Exception:
                p_value, test = float("nan"), "none"

    greater = np.sum(diff > 0)
    less = np.sum(diff < 0)
    delta = float((greater - less) / diff.size)

    return {
        "n": int(a.size),
        "mean_diff": mean_diff,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_value,
        "cliffs_delta": delta,
        "test": test,
    }


def summarise(values, seed=0):
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"),
                "median": float("nan"), "min": float("nan"), "max": float("nan"),
                "cv": float("nan")}
    mean, lo, hi = bootstrap_ci(values, seed=seed)
    sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return {
        "n": int(values.size),
        "mean": mean,
        "sd": sd,
        "ci_low": lo,
        "ci_high": hi,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "cv": (sd / abs(mean)) if mean not in (0.0,) else float("nan"),
    }
