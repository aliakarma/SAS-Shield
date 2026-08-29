"""Shared economic-dispatch target.

One closed-form routine, used by the planning agent, by the incumbent controller, by
the Layer 2 justification rule and by the dispatch-efficiency metric, so that all four
are talking about the same quantity. It is the exact KKT solution of

    minimise  sum_i c_i p_i^2   subject to   sum_i p_i = D,  lo_i <= p_i <= hi_i

which is what makes the efficiency ratio interpretable: the numerator is the optimum
of the same problem the denominator is a feasible point of.
"""

import numpy as np

LOSS_MARGIN = 1.04


def economic_target(delivered_mw, gen_min, gen_max, cost_coeff):
    """Cost-minimising allocation of ``delivered_mw`` across the dispatch units."""
    lo = np.asarray(gen_min, dtype=float).copy()
    hi = np.asarray(gen_max, dtype=float).copy()
    c = np.asarray(cost_coeff, dtype=float)
    demand = float(np.clip(delivered_mw, lo.sum(), hi.sum()))

    p = lo.copy()
    free = np.ones(len(lo), dtype=bool)
    remaining = demand - lo.sum()
    for _ in range(len(lo) + 1):
        if not free.any() or remaining <= 1e-9:
            break
        weights = 1.0 / (2.0 * c[free])
        candidate = p.copy()
        candidate[free] = lo[free] + remaining * weights / weights.sum()
        over = candidate > hi + 1e-9
        if not over.any():
            p = np.clip(candidate, lo, hi)
            break
        p[over] = hi[over]
        lo[over] = hi[over]
        free = free & ~over
        remaining = demand - p[~free].sum() - lo[free].sum()
    return np.clip(p, gen_min, gen_max)


def dispatch_cost(setpoints, cost_coeff):
    return float(np.sum(np.asarray(cost_coeff, dtype=float)
                        * np.asarray(setpoints, dtype=float) ** 2))
