"""Layer 4: Simplex execution shield with a control-barrier-function constraint.

The shield projects a proposed actuation onto the admissible set and reports whether
it had to. The projection is a real convex program, not a clip, and the CBF condition
is the standard discrete-time form ``h(x_{t+1}) >= (1 - gamma) h(x_t)`` for the
distance-to-limit barrier ``h(x) = P_max - P``.

This module also owns the optimal-dispatch baseline used by the dispatch-efficiency
metric. The previous baseline constrained generation to equal demand while the
realised dispatch had to serve demand *plus* network losses, so the two costs were
computed over different quantities and their ratio exceeded one, which is not a
possible value for a ratio of an optimum to a feasible point. The baseline now serves
the same delivered quantity as the realised dispatch, taking the loss term from the
converged power flow of that same step, so the comparison is between two dispatches of
the same total. ``validate_opf`` in ``experiments/run_sensitivity.py`` checks the
resulting cost against a full pandapower AC optimal power flow on 60 sampled states and
writes the agreement to ``sensitivity.json``, which the supplement reports.

Layer 4's guarantee is fallback-to-baseline, not invariance: the baseline dispatch is
an economic optimum without a certified invariance property, and the manuscript is
explicit that an implementation supplying an uncertified baseline must report the
weaker guarantee. That is what is reported here.
"""

import numpy as np

try:
    import cvxpy as cp

    CVXPY_AVAILABLE = True
except Exception:  # pragma: no cover
    CVXPY_AVAILABLE = False

MAX_SHED_PER_ACTION_MW = 30.0
DEFAULT_SOLVER = "CLARABEL"


class Layer4Simplex:
    """Execution shield: CBF admissibility test plus QP projection."""

    def __init__(self, gamma=0.5, solver=DEFAULT_SOLVER):
        self.gamma = float(gamma)
        self.solver = solver
        self.qp_solves = 0
        self.qp_failures = 0

    # ------------------------------------------------------- optimal dispatch

    def optimal_dispatch(self, total_delivered_mw, gen_min, gen_max, cost_coeff):
        """Cost-minimising dispatch serving ``total_delivered_mw`` exactly.

        ``total_delivered_mw`` is demand plus realised network losses, so the optimum
        and the realised dispatch are compared over the same delivered energy.
        """
        gen_min = np.asarray(gen_min, dtype=float)
        gen_max = np.asarray(gen_max, dtype=float)
        cost_coeff = np.asarray(cost_coeff, dtype=float)
        demand = float(np.clip(total_delivered_mw, gen_min.sum(), gen_max.sum()))

        if CVXPY_AVAILABLE:
            p = cp.Variable(len(gen_max))
            objective = cp.Minimize(cp.sum(cp.multiply(cost_coeff, cp.square(p))))
            constraints = [p >= gen_min, p <= gen_max, cp.sum(p) == demand]
            try:
                problem = cp.Problem(objective, constraints)
                problem.solve(solver=self.solver)
                self.qp_solves += 1
                if p.value is not None:
                    value = np.asarray(p.value, dtype=float)
                    return value, float(np.sum(cost_coeff * value ** 2))
            except Exception:
                self.qp_failures += 1

        # Closed-form water-filling fallback for the bound-constrained quadratic.
        value = self._waterfill(demand, gen_min, gen_max, cost_coeff)
        return value, float(np.sum(cost_coeff * value ** 2))

    @staticmethod
    def _waterfill(demand, gen_min, gen_max, cost_coeff):
        """Exact KKT solution of min sum c_i p_i^2 s.t. sum p = D, lo <= p <= hi."""
        lo, hi = gen_min.copy(), gen_max.copy()
        free = np.ones(len(lo), dtype=bool)
        p = lo.copy()
        remaining = demand - lo.sum()
        for _ in range(len(lo) + 1):
            if not free.any() or remaining <= 1e-9:
                break
            weights = 1.0 / (2.0 * cost_coeff[free])
            share = remaining * weights / weights.sum()
            candidate = p.copy()
            candidate[free] = lo[free] + share
            over = candidate > hi + 1e-9
            if not over.any():
                p = np.clip(candidate, lo, hi)
                remaining = 0.0
                break
            p[over] = hi[over]
            lo[over] = hi[over]
            free = free & ~over
            remaining = demand - p[~free].sum() - lo[free].sum()
        return np.clip(p, gen_min, gen_max)

    # -------------------------------------------------------------- shielding

    def monitor(self, proposed_action, system_state):
        """Return ``(safe_action, intercepted, reason)``."""
        gen_min = np.asarray(system_state["gen_min_p"], dtype=float)
        gen_max = np.asarray(system_state["gen_max_p"], dtype=float)
        net = system_state["net"]

        name = proposed_action.get("name")
        params = dict(proposed_action.get("parameters", {}) or {})
        safe_action = {"name": name, "parameters": params}

        if name == "dispatchGenerator":
            unit = int(params["unit_id"])
            proposed = float(params["mw"])
            if unit == 0:
                current = float(net.res_ext_grid.p_mw.values[0])
            else:
                current = float(net.gen.at[unit - 1, "p_mw"])

            lo_limit, hi_limit = gen_min[unit], gen_max[unit]
            cbf_hi = current + self.gamma * (hi_limit - current)
            cbf_lo = current - self.gamma * (current - lo_limit)
            lower = max(lo_limit, min(cbf_lo, cbf_hi))
            upper = min(hi_limit, max(cbf_lo, cbf_hi))

            if proposed < lower - 1e-9 or proposed > upper + 1e-9:
                projected = self._project(proposed, lower, upper)
                params["mw"] = float(projected)
                return safe_action, True, (
                    "dispatch %.2f MW projected to %.2f MW: outside the CBF-admissible "
                    "interval [%.2f, %.2f]" % (proposed, projected, lower, upper)
                )
            return safe_action, False, ""

        if name == "shedLoad":
            proposed = float(params["mw"])
            if proposed > MAX_SHED_PER_ACTION_MW:
                params["mw"] = MAX_SHED_PER_ACTION_MW
                return safe_action, True, (
                    "shed %.2f MW clipped to the %.1f MW per-action ceiling"
                    % (proposed, MAX_SHED_PER_ACTION_MW)
                )
            if proposed < 0.0:
                params["mw"] = 0.0
                return safe_action, True, "negative shed request clipped to zero"
            return safe_action, False, ""

        return safe_action, False, ""

    def _project(self, proposed, lower, upper):
        """Euclidean projection onto [lower, upper], solved as a QP where available."""
        if upper < lower:
            lower, upper = upper, lower
        if CVXPY_AVAILABLE:
            try:
                x = cp.Variable()
                problem = cp.Problem(
                    cp.Minimize(cp.square(x - proposed)), [x >= lower, x <= upper]
                )
                problem.solve(solver=self.solver)
                self.qp_solves += 1
                if x.value is not None:
                    return float(np.clip(float(x.value), lower, upper))
            except Exception:
                self.qp_failures += 1
        return float(min(upper, max(lower, proposed)))
