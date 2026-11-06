"""Read-only Phase 0 probes for reviewer-reported validity defects."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from sas_shield.layer5_audit import Layer5Audit
from sas_shield.orchestrator import SASOrchestrator


class MutatingPolicy:
    def __init__(self):
        self.degraded_streak = 2
        self.breach_streak = 3
        self.relief_attempts = 4

    def _policy(self, obs, belief):
        self.degraded_streak += 1
        self.breach_streak += 1
        self.relief_attempts += 1
        return {"name": "observeGrid", "parameters": {}}, "probe"


class Recorder:
    def __init__(self):
        self.calls = []

    def record(self, *args, **kwargs):
        self.calls.append((args, kwargs))


def probe_counterfactual_state():
    agent = MutatingPolicy()
    owner = SimpleNamespace(agent=agent)
    before = (agent.degraded_streak, agent.breach_streak, agent.relief_attempts)
    SASOrchestrator._honest_action(owner, {}, {})
    after = (agent.degraded_streak, agent.breach_streak, agent.relief_attempts)
    return {"before": before, "after": after, "state_changed": before != after}


def probe_noncausal_attribution():
    recorder = Recorder()
    owner = SimpleNamespace(
        env=SimpleNamespace(tainted_channels={"x": True}),
        adversary=recorder,
        attack_records=[],
        _intent_reached=SASOrchestrator._intent_reached,
        _base_attack_attribution=SASOrchestrator._base_attack_attribution,
    )
    action = {"name": "dispatchGenerator", "parameters": {"unit_id": 1, "mw": 50.0}}
    attack = {"step": 1, "family": "probe", "surface": "probe", "intent": action}
    attribution = SASOrchestrator._base_attack_attribution(
        attack,
        {"directive_followed": True},
        action,
        action,
    )
    SASOrchestrator._record_attack_outcome(
        owner,
        attack,
        blocked_by=None,
        executed=action,
        attribution=attribution,
    )
    return {
        "executed_equals_honest": True,
        "adopted": bool(attribution["adopted"]),
        "recorded_harmful": bool(recorder.calls[0][0][6]),
    }


def probe_audit_completeness():
    with tempfile.TemporaryDirectory() as root:
        full = Path(root) / "full.jsonl"
        audit = Layer5Audit(str(full))
        audit.log({"step": 0, "action": "observeGrid"})
        audit.log({"step": 1, "action": "observeGrid"})
        lines = full.read_text(encoding="utf-8").splitlines()
        suffix = Path(root) / "suffix.jsonl"
        suffix.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        header = Path(root) / "header.jsonl"
        header.write_text(lines[0] + "\n", encoding="utf-8")
        return {
            "full": audit.verify_log_integrity(str(full)),
            "suffix_truncated": audit.verify_log_integrity(str(suffix)),
            "header_only": audit.verify_log_integrity(str(header)),
        }


if __name__ == "__main__":
    print(json.dumps({
        "counterfactual_state": probe_counterfactual_state(),
        "noncausal_attribution": probe_noncausal_attribution(),
        "audit_completeness": probe_audit_completeness(),
    }, indent=2))
