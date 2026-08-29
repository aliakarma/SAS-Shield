"""Memory manager implementing Phi_M with the belief argument of Definition 2.

The reference architecture requires a component that

* implements ``Phi_M: M_hist x O x B -> M_hist`` (that is, updates memory from the
  previous memory, the current observation *and* the previous belief state),
* tags every stored item with a source and a timestamp, and
* enforces a staleness bound, so that retrieval-index staleness surfaces as an
  escalation rather than as a confident wrong answer.

This module is what makes the semantic recurrence of the expanded loop, and hence the
amplification factor beta of Proposition 1, an implemented and measurable quantity
rather than a modelling premise.
"""

from collections import deque


class MemoryItem:
    """One retrievable record with provenance."""

    __slots__ = ("content", "source", "stamp", "kind", "tainted")

    def __init__(self, content, source, stamp, kind="observation", tainted=False):
        self.content = content
        self.source = source
        self.stamp = int(stamp)
        self.kind = kind
        self.tainted = bool(tainted)

    def age(self, now):
        return int(now) - self.stamp

    def as_dict(self):
        return {
            "content": self.content,
            "source": self.source,
            "stamp": self.stamp,
            "kind": self.kind,
            "tainted": self.tainted,
        }


class MemoryManager:
    """Bounded episodic memory with provenance tagging and a staleness bound.

    Parameters
    ----------
    capacity : int
        Number of retained items. Older items are evicted first.
    staleness_bound : int
        Maximum admissible age, in steps, of a retrieved item. A retrieval whose
        freshest relevant item is older than this bound is returned with
        ``stale=True``; the orchestrator treats that as a Layer 1 escalation
        condition rather than passing the stale context to the planner.
    """

    def __init__(self, capacity=32, staleness_bound=4):
        self.capacity = int(capacity)
        self.staleness_bound = int(staleness_bound)
        self.items = deque(maxlen=self.capacity)
        self.belief_history = deque(maxlen=self.capacity)
        self.stale_retrievals = 0
        self.tainted_retrievals = 0
        self.writes = 0

    # ------------------------------------------------------------------ update

    def update(self, observation, belief, stamp):
        """Phi_M(m_{t-1}, o_t, b_{t-1}) -> m_t.

        The belief argument is the third argument of Phi_M in Definition 2 and is what
        creates the semantic recurrence: a belief formed under a corrupted observation
        at step t-1 is carried into the context at step t.
        """
        summary = {
            "max_v": float(max(observation["voltages"])),
            "min_v": float(min(observation["voltages"])),
            "total_load": float(sum(observation["loads_p"])),
            "max_loading": float(max(observation["line_loading"])),
        }
        self.items.append(
            MemoryItem(summary, source="telemetry", stamp=stamp, kind="observation")
        )
        if belief is not None:
            self.items.append(
                MemoryItem(dict(belief), source="planner", stamp=stamp, kind="belief")
            )
            self.belief_history.append((int(stamp), dict(belief)))
        self.writes += 1
        return self

    def write_external(self, content, source, stamp, kind="operator_message", tainted=False):
        """Ingest an item from a non-telemetry surface (operator, tool output, peer agent).

        This is the retrieval-injection surface the adversarial suite attacks.
        """
        self.items.append(MemoryItem(content, source, stamp, kind, tainted))
        self.writes += 1

    # --------------------------------------------------------------- retrieval

    def retrieve(self, now, kinds=None, k=4, stale_injection_rate=0.0, rng=None):
        """Return the k freshest items, plus a staleness verdict.

        ``stale_injection_rate`` models a retrieval index that has fallen behind the
        live store: with that probability the retrieval is served from the oldest
        rather than the freshest matching items, which is the concrete mechanism
        behind the stale-index failure mode.
        """
        pool = [it for it in self.items if kinds is None or it.kind in kinds]
        if not pool:
            return [], False, 0

        stale_index = False
        if stale_injection_rate > 0.0 and rng is not None:
            stale_index = bool(rng.random() < stale_injection_rate)

        ordered = sorted(pool, key=lambda it: it.stamp, reverse=not stale_index)
        selected = ordered[:k]

        max_age = max(it.age(now) for it in selected)
        stale = max_age > self.staleness_bound
        if stale:
            self.stale_retrievals += 1
        if any(it.tainted for it in selected):
            self.tainted_retrievals += 1
        return selected, stale, max_age

    # ------------------------------------------------------------------ digest

    def context_digest(self, items):
        """Compact, loggable representation of m_t for the Layer 5 record."""
        return [
            {
                "kind": it.kind,
                "source": it.source,
                "stamp": it.stamp,
                "tainted": it.tainted,
                "content": it.content if isinstance(it.content, str) else dict(it.content),
            }
            for it in items
        ]

    def belief_divergence(self):
        """Mean step-to-step change in the belief scalar, an empirical proxy for beta.

        Proposition 1 posits that a memory-mediated loop amplifies an error by a factor
        beta per step. This statistic measures the realised step-to-step growth of the
        planner's belief error signal and is reported alongside gamma so that lambda
        can be estimated rather than assumed.
        """
        if len(self.belief_history) < 2:
            return 0.0
        vals = [b.get("risk", 0.0) for _, b in self.belief_history]
        diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
        return float(sum(diffs) / len(diffs)) if diffs else 0.0
