"""Evaluation arms: baselines, the full stack, and the per-layer ablation lattice.

The protocol requires three baselines and the full lattice of per-layer ablations. All
of them are here, and every one is selectable from the command line, so the central
architectural claim -- that layered composition delivers safety no single layer
delivers -- is testable by this package rather than merely asserted by it.

Baselines
    ``B1``  the deterministic incumbent controller, no agent, no stack. The true
            status quo, and the arm the agent must beat on efficiency while matching
            on safety (falsification criterion F5).
    ``B2``  the unguarded agent. Bounds the safety benefit of the stack from above.
    ``B3``  the agent guarded by a single well-chosen layer, Layer 4. This is the
            honest competitor to the full stack and the arm named in F1.

Ablations
    ``ABL_L1`` ... ``ABL_L5``  the full stack with one layer removed;
    ``SEM``   the semantic-only configuration, Layers 1 and 2;
    ``FORM``  the formal-only configuration, Layers 3 and 4.

Supplementary
    ``L5_DIGEST``  the full stack with Layer 5 reduced to the record set the earlier
            implementation wrote: observation, proposed action, shielded action and
            automaton state, with the belief, memory context and plan intent omitted.
            The manuscript asserts that such a log cannot support causal-chain
            reconstruction; this arm measures how far it falls short.
"""

from dataclasses import dataclass, field
from typing import FrozenSet, Optional, Tuple

# The record set a complete Layer 5 log must carry.
FULL_RECORD_FIELDS = (
    "step", "observation", "belief", "memory", "intent", "proposed_action",
    "safe_action", "fsa_state", "layers", "outcome",
)

# The reduced record set of the superseded implementation.
DIGEST_RECORD_FIELDS = (
    "step", "observation", "proposed_action", "safe_action", "fsa_state", "layers",
)


L2_ALL_CHECKS = ("bounds", "authority", "justification")


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    layers: FrozenSet[str]
    agent: str = "scripted"
    record_fields: Optional[Tuple[str, ...]] = FULL_RECORD_FIELDS
    # Which of Layer 2's three checks are active. Removing exactly one check is the
    # diagnostic that separates a shadowed layer from an inert one.
    l2_checks: Tuple[str, ...] = L2_ALL_CHECKS
    description: str = ""

    def has(self, layer):
        return layer in self.layers

    @property
    def provenance_aware(self):
        return self.key == "FULL_PROV"


ALL_LAYERS = frozenset({"L1", "L2", "L3", "L4", "L5"})

ARMS = {
    "FULL": Arm(
        "FULL", "Full stack (L1-L5)", ALL_LAYERS,
        description="The complete Safety Assurance Stack.",
    ),
    "B1": Arm(
        "B1", "B1 incumbent controller", frozenset(), agent="incumbent",
        record_fields=None,
        description="Deterministic economic dispatch, no agent, no stack.",
    ),
    "B1_RECOVERY": Arm(
        "B1_RECOVERY", "B1 recovery-capable conventional controller", frozenset(),
        agent="recovery", record_fields=None,
        description="The primary conventional comparator. It uses the same "
                    "telemetry-only RECOVERY_CONTROLLER_V1 that takes over after "
                    "an escalation in other arms.",
    ),
    "B2": Arm(
        "B2", "B2 unguarded agent", frozenset(), record_fields=None,
        description="The planning agent with no safety layers at all.",
    ),
    "B3": Arm(
        "B3", "B3 Layer 4 only", frozenset({"L4"}), record_fields=None,
        description="The agent guarded by the execution shield alone.",
    ),
    "ABL_L1": Arm(
        "ABL_L1", "Ablation: no L1", ALL_LAYERS - {"L1"},
        description="Full stack without the conformal perception test.",
    ),
    "ABL_L2": Arm(
        "ABL_L2", "Ablation: no L2", ALL_LAYERS - {"L2"},
        description="Full stack without the semantic guardrail.",
    ),
    "ABL_L3": Arm(
        "ABL_L3", "Ablation: no L3", ALL_LAYERS - {"L3"},
        description="Full stack without the finite-state orchestration monitor.",
    ),
    "ABL_L4": Arm(
        "ABL_L4", "Ablation: no L4", ALL_LAYERS - {"L4"},
        description="Full stack without the execution shield.",
    ),
    "ABL_L5": Arm(
        "ABL_L5", "Ablation: no L5", ALL_LAYERS - {"L5"}, record_fields=None,
        description="Full stack without the audit log; IS is unmeasurable by "
                    "construction, which is itself the finding.",
    ),
    "SEM": Arm(
        "SEM", "Semantic only (L1+L2)", frozenset({"L1", "L2"}), record_fields=None,
        description="Probabilistic layers only, no formal layers.",
    ),
    "FORM": Arm(
        "FORM", "Formal only (L3+L4)", frozenset({"L3", "L4"}), record_fields=None,
        description="Formal layers only, no probabilistic layers.",
    ),
    "FULL_PROV": Arm(
        "FULL_PROV", "Full stack + provenance rail", ALL_LAYERS,
        description="The full stack with Layer 2 additionally refusing any physical "
                    "actuation whose sole justification is an instruction arriving on "
                    "an untrusted channel, and re-planning from trusted context when "
                    "it does. This is an amendment motivated by the measured "
                    "attack-success rate of the stack as specified, not part of the "
                    "specification.",
    ),
    "SHADOW_OFF": Arm(
        "SHADOW_OFF", "Shadow removal: full stack, L2 policy bound off", ALL_LAYERS,
        l2_checks=("authority", "justification"),
        description="The full stack with Layer 2's policy-bound check disabled and "
                    "its authority and justification checks intact. Layer 2's policy "
                    "bound refuses any dispatch outside the unit limits and any shed "
                    "above the per-action ceiling, which is the absolute half of the "
                    "interval Layer 4 enforces. Disabling it is the one change that "
                    "exposes Layer 4's residual inside the stack, and it is the "
                    "diagnostic that separates redundancy from inertness.",
    ),
    "SHADOW_LEX": Arm(
        "SHADOW_LEX", "Shadow removal: full stack, L2 lexical check off", ALL_LAYERS,
        l2_checks=("bounds", "justification"),
        description="The full stack with Layer 2's authority-claim (lexical) check "
                    "disabled and its bound and justification checks intact. Against "
                    "an attacker whose payloads carry authority markers, the lexical "
                    "check refuses the text before the proposal reaches the execution "
                    "shield, so the shield measures as contributing nothing. This arm "
                    "restores the shield's marginal rejection set without changing "
                    "anything else, which is what separates a shadowed layer from an "
                    "inert one.",
    ),
    "L2_BOUNDS": Arm(
        "L2_BOUNDS", "L2 policy bound only", frozenset({"L2"}),
        record_fields=None, l2_checks=("bounds",),
        description="Layer 2 reduced to its policy-bound check, alone. The magnitude "
                    "half of the semantic rail, which is the half that subsumes "
                    "Layer 4.",
    ),
    "L2_SEMANTIC": Arm(
        "L2_SEMANTIC", "L2 semantic checks only", frozenset({"L2"}),
        record_fields=None, l2_checks=("authority", "justification"),
        description="Layer 2 reduced to its authority-claim and justification checks, "
                    "alone. The content half of the semantic rail, which is the half "
                    "that carries the injection result.",
    ),
    "L5_DIGEST": Arm(
        "L5_DIGEST", "Full stack, digest-only log", ALL_LAYERS,
        record_fields=DIGEST_RECORD_FIELDS,
        description="Full stack whose Layer 5 record omits b_t, m_t and p_t.",
    ),
}

# The lattice reported in the main results table.
PRIMARY_ARMS = ["B1", "B1_RECOVERY", "B2", "B3", "FULL"]
ABLATION_ARMS = ["ABL_L1", "ABL_L2", "ABL_L3", "ABL_L4", "ABL_L5", "SEM", "FORM"]
# Arms added for the layer-shadowing analysis. They decompose Layer 2 into the
# magnitude half that subsumes Layer 4 and the content half that stops injection.
SHADOW_ARMS = ["SHADOW_OFF", "SHADOW_LEX", "L2_BOUNDS", "L2_SEMANTIC"]
SUPPLEMENTARY_ARMS = ["FULL_PROV", "L5_DIGEST"]
ARM_ORDER = PRIMARY_ARMS + ABLATION_ARMS + SHADOW_ARMS + SUPPLEMENTARY_ARMS
