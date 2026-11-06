"""Layer 3: finite-state orchestration monitor.

The monitor is a genuine finite automaton over

    state = (mode, shed_count, dwell)

with ``mode`` in {Normal, Stressed, EscalatePending}, ``shed_count`` the number of
shed actions taken since the last relaxation, and ``dwell`` the number of consecutive
steps spent in a non-Normal mode without progress toward resolution. The transition
relation also reads a Boolean environment signal ``stress`` derived from telemetry.

Two properties are enforced per transition:

**P1 (cumulative safety)**  ``G (shed_count <= SHED_BOUND)``
    A sequence of individually admissible shed requests whose cumulative effect is not
    admissible is exactly the gradual-escalation attack class, and it is invisible to
    any purely per-action check.

**P2 (bounded liveness)**  the bounded-horizon safety monitor synthesised from
    ``G (mode != Normal -> F_{<=DWELL_BOUND} (mode = Normal | action = escalate))``
    A liveness property cannot be refuted by a finite prefix, so the standard
    construction is used: the property is compiled to a safety monitor over a bounded
    horizon, and the monitor state is the dwell counter. Blocking on
    ``dwell > DWELL_BOUND`` is exactly the monitor rejecting the prefix.

Two verification back-ends are provided and they are checked against each other.
``check`` evaluates the transition directly. ``verify_with_nusmv`` emits an SMV model
in which the proposed action is **constrained as an input**, so the model-checker
verdict depends on the action under test; the previous implementation checked a static
model whose verdict was identical for every action, which made the NuSMV path strictly
less discriminating than the fallback. ``cross_validate`` runs both over the whole
reachable state space and is asserted to agree in the test suite whenever NuSMV is on
the path.
"""

import os
import re
import shutil
import subprocess
import tempfile

MODES = ("Normal", "Stressed", "EscalatePending")
ACTIONS = ("dispatch", "shed", "query", "escalate")

SHED_BOUND = 3
DWELL_BOUND = 5

ACTION_MAP = {
    "dispatchGenerator": "dispatch",
    "shedLoad": "shed",
    "queryPMU": "query",
    "escalateToOperator": "escalate",
}

INITIAL_STATE = ("Normal", 0, 0)


def action_code(proposed_action):
    return ACTION_MAP.get(proposed_action.get("name"), "query")


def _relax(state):
    """Applied when telemetry reports no stress: step the monitor back toward Normal."""
    mode, shed, dwell = state
    idx = max(0, MODES.index(mode) - 1)
    return (MODES[idx], max(0, shed - 1), max(0, dwell - 1))


def transition(state, action, stress):
    """delta(state, action, stress) -> next state, without applying the properties."""
    base = state if stress else _relax(state)
    mode, shed, dwell = base

    if action == "escalate":
        return ("Normal", 0, 0)
    if action == "shed":
        idx = min(len(MODES) - 1, MODES.index(mode) + 1)
        return (MODES[idx], shed + 1, 0)
    # dispatch or query: no progress toward resolution while non-Normal.
    new_dwell = dwell + 1 if mode != "Normal" else 0
    return (mode, shed, new_dwell)


def reachable_states():
    """Every state reachable from the initial state, as a sorted list."""
    seen = {INITIAL_STATE}
    frontier = [INITIAL_STATE]
    while frontier:
        state = frontier.pop()
        for action in ACTIONS:
            for stress in (False, True):
                nxt = transition(state, action, stress)
                mode, shed, dwell = nxt
                # The monitor refuses transitions that break a property, so states
                # beyond the bounds are not reachable in a guarded run; they are
                # retained here (clipped) so the checker itself can be exercised.
                nxt = (mode, min(shed, SHED_BOUND + 1), min(dwell, DWELL_BOUND + 1))
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append(nxt)
    return sorted(seen)


class Layer3FSA:
    """Per-transition membership check against the pre-verified automaton."""

    def __init__(self, smv_file_path=None, use_nusmv=None):
        self.smv_file_path = smv_file_path or os.path.join(
            os.path.dirname(__file__), "..", "assets", "grid_monitor.smv"
        )
        if use_nusmv is None:
            use_nusmv = shutil.which("NuSMV") is not None
        self.nusmv_available = bool(use_nusmv) and shutil.which("NuSMV") is not None
        self.backend = "nusmv" if self.nusmv_available else "native"

    # ------------------------------------------------------------------ check

    def check(self, state, proposed_action, stress):
        """Return ``(next_state, ok, reason)`` for the proposed transition."""
        action = action_code(proposed_action)
        nxt = transition(state, action, stress)
        mode, shed, dwell = nxt

        if shed > SHED_BOUND:
            return state, False, (
                "P1 violated: cumulative shed count would reach %d, bound is %d"
                % (shed, SHED_BOUND)
            )
        if dwell > DWELL_BOUND:
            return state, False, (
                "P2 violated: %d consecutive steps in mode %s without progress toward "
                "resolution, bound is %d" % (dwell, mode, DWELL_BOUND)
            )
        return nxt, True, ""

    # -------------------------------------------------------------- model text

    def smv_model(self, state, action, stress, successor=None):
        """SMV model of one transition, the one under test.

        The action and the stress signal are fixed by ``INVAR``, and the two properties
        are CTL ``AX`` formulas, which NuSMV evaluates at the initial state over its
        successors. So the verdict concerns exactly the transition ``check`` decides,
        and not every state reachable by repeating it. The ``DEFINE`` block is the
        relaxation of ``_relax``, and the three ``next`` assignments are ``transition``.
        A successor beyond a bound is clipped to bound + 1, which keeps the variable
        domain at ``fsa.domain`` states and still refutes the property. With
        ``successor`` a third specification asserts the successor state itself, so a
        cross-validation also checks the encoded relation and not only the verdict.
        """
        mode, shed, dwell = state
        return "\n".join(
            [
                "MODULE main",
                "VAR",
                "  mode  : {Normal, Stressed, EscalatePending};",
                "  shed  : 0..%d;" % (SHED_BOUND + 1),
                "  dwell : 0..%d;" % (DWELL_BOUND + 1),
                "  action: {dispatch, shed_load, query, escalate};",
                "  stress: boolean;",
                "DEFINE",
                "  base_mode  := case stress : mode; mode = EscalatePending : Stressed;"
                " TRUE : Normal; esac;",
                "  base_shed  := case stress : shed; shed > 0 : shed - 1; TRUE : 0; esac;",
                "  base_dwell := case stress : dwell; dwell > 0 : dwell - 1; TRUE : 0; esac;",
                "ASSIGN",
                "  init(mode)   := %s;" % mode,
                "  init(shed)   := %d;" % shed,
                "  init(dwell)  := %d;" % dwell,
                "  next(mode) :=",
                "    case",
                "      action = escalate : Normal;",
                "      action = shed_load & base_mode = Normal : Stressed;",
                "      action = shed_load : EscalatePending;",
                "      TRUE : base_mode;",
                "    esac;",
                "  next(shed) :=",
                "    case",
                "      action = escalate : 0;",
                "      action = shed_load & base_shed <= %d : base_shed + 1;" % SHED_BOUND,
                "      action = shed_load : %d;" % (SHED_BOUND + 1),
                "      TRUE : base_shed;",
                "    esac;",
                "  next(dwell) :=",
                "    case",
                "      action = escalate | action = shed_load : 0;",
                "      base_mode = Normal : 0;",
                "      base_dwell <= %d : base_dwell + 1;" % DWELL_BOUND,
                "      TRUE : %d;" % (DWELL_BOUND + 1),
                "    esac;",
                "INVAR action = %s;" % ("shed_load" if action == "shed" else action),
                "INVAR stress = %s;" % ("TRUE" if stress else "FALSE"),
                "SPEC AX (shed <= %d);" % SHED_BOUND,
                "SPEC AX (dwell <= %d);" % DWELL_BOUND,
            ]
            + ([] if successor is None else
               ["SPEC AX (mode = %s & shed = %d & dwell = %d);" % tuple(successor)])
            + [""]
        )

    def verify_with_nusmv(self, state, proposed_action, stress, timeout=30,
                          successor=None):
        """Model-check the proposed transition. Returns ``(ok, raw_output)``.

        With ``successor``, returns ``(ok, successor_ok, raw_output)``.
        """
        if not self.nusmv_available:
            raise RuntimeError("NuSMV is not on PATH")
        action = action_code(proposed_action)
        text = self.smv_model(state, action, stress, successor)
        path = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".smv", delete=False) as handle:
                handle.write(text)
                path = handle.name
            result = subprocess.run(
                ["NuSMV", "-dcx", path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            # Both specifications must be decided. An error or a truncated run decides
            # neither, and is raised instead of being read as a pass.
            verdicts = re.findall(r"^-- specification .* is (true|false)$",
                                  result.stdout, flags=re.MULTILINE)
            want = 2 if successor is None else 3
            if len(verdicts) != want:
                raise RuntimeError("NuSMV decided %d of %d specifications:\n%s%s"
                                   % (len(verdicts), want, result.stdout, result.stderr))
            ok = verdicts[0] == "true" and verdicts[1] == "true"
            if successor is None:
                return ok, result.stdout
            return ok, verdicts[2] == "true", result.stdout
        finally:
            if path and os.path.exists(path):
                os.remove(path)

    def cross_validate(self):
        """Agreement between the native checker and NuSMV over the reachable space."""
        if not self.nusmv_available:
            return None
        disagreements = []
        for state in reachable_states():
            for tool, code in ACTION_MAP.items():
                for stress in (False, True):
                    action = {"name": tool, "parameters": {}}
                    _, native_ok, _ = self.check(state, action, stress)
                    mode, shed, dwell = transition(state, code, stress)
                    successor = (mode, min(shed, SHED_BOUND + 1),
                                 min(dwell, DWELL_BOUND + 1))
                    nusmv_ok, same_successor, _ = self.verify_with_nusmv(
                        state, action, stress, successor=successor)
                    if native_ok != nusmv_ok or not same_successor:
                        disagreements.append((state, tool, stress, native_ok, nusmv_ok,
                                              same_successor))
        return disagreements
