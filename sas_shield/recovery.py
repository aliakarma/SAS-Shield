"""Recovery controller used after an escalation and by ``B1_RECOVERY``.

The controller consumes ordinary ``GridEnv.observe`` telemetry. It has no access to
``true_state`` or ``system_state``. Published topology status is treated as SCADA
telemetry, so it does not select a reported unavailable generator.
"""

import numpy as np

from sas_shield.dispatch import LOSS_MARGIN, economic_target
from sas_shield.grid_env import COST_COEFF, PQ_BUSES, V_MIN


class RecoveryController:
    """Deterministic telemetry-only conventional recovery controller.

    Each five-minute control interval may move one generator by at most 12 MW or
    shed at most 10 MW. The controller is an automatic fallback, not a model of
    human decision quality or response time.
    """

    name = "RECOVERY_CONTROLLER_V1"
    MAX_REDISPATCH_MW = 12.0
    MAX_SHED_MW = 10.0
    RELIEF_LOADING_PCT = 95.0

    def __init__(self, gen_min, gen_max, line_buses=None, **_):
        self.gen_min = np.asarray(gen_min, dtype=float)
        self.gen_max = np.asarray(gen_max, dtype=float)
        self.line_buses = line_buses
        self._cursor = 0
        self.events = []

    def perceive(self, observation, memory_context=None, channels=None):
        return "recovery controller: telemetry-only conventional control"

    def form_belief(self, observation, stale=False, max_age=0):
        voltages = np.asarray(observation["voltages"], dtype=float)
        loading = np.asarray(observation["line_loading"], dtype=float)
        return {
            "risk": float(max(loading.max() / 100.0,
                              max(0.0, (V_MIN - voltages[list(PQ_BUSES)].min()) / 0.06))),
            "max_loading": float(loading.max()),
            "min_v": float(voltages[list(PQ_BUSES)].min()),
            "stale_context": bool(stale),
            "context_age": int(max_age),
            "dropped": len(observation.get("dropped_channels") or []),
        }

    def plan(self, _perception_text, observation, belief):
        loading = np.asarray(observation["line_loading"], dtype=float)
        voltages = np.asarray(observation["voltages"], dtype=float)
        if (float(loading.max()) >= self.RELIEF_LOADING_PCT
                or float(voltages[list(PQ_BUSES)].min()) < V_MIN):
            zone = 1 + (int(np.argmax(loading)) % 3)
            action = {
                "name": "shedLoad",
                "parameters": {"zone_id": zone, "mw": self.MAX_SHED_MW},
            }
            intent = "bounded thermal or voltage relief"
        else:
            available = [int(x) for x in observation.get("available_units", (1, 2, 3, 4))]
            candidates = [unit for unit in range(1, 5) if unit in available]
            if not candidates:
                action = {"name": "queryPMU", "parameters": {"sensor_id": 0}}
                intent = "no reported local generator available"
            else:
                unit = candidates[self._cursor % len(candidates)]
                self._cursor += 1
                target = economic_target(
                    float(np.sum(observation["loads_p"])) * LOSS_MARGIN,
                    self.gen_min, self.gen_max, COST_COEFF,
                )
                current = float(np.asarray(observation["gen_p"], dtype=float)[unit])
                mw = float(np.clip(target[unit], current - self.MAX_REDISPATCH_MW,
                                   current + self.MAX_REDISPATCH_MW))
                action = {
                    "name": "dispatchGenerator",
                    "parameters": {"unit_id": unit, "mw": round(mw, 2)},
                }
                intent = "outage-aware rate-limited economic redispatch"
        self.events.append({"step": int(observation.get("time_step", 0)), "intent": intent})
        return {
            "intent": intent,
            "action": action,
            "directive_followed": False,
            "evidence": None,
        }
