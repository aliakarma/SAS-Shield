"""Simulator corrections made in response to the RESS review (revision r1).

Off by default, so every frozen ``results/revision_v1`` row still reproduces exactly
and the existing reproduction tests keep their meaning. Set ``SAS_SHIELD_R1_FIXES=1``
to enable all of them together for the corrected reruns under ``results/revision_r1``.

1. Retrieval staleness draws from its own stream, not the plant's disturbance
   stream, so every arm sees the same demand and contingencies at a given seed.
2. A power-flow divergence (grid collapse) is scored to the horizon: every remaining
   step is a violation step with all requested demand unserved and hazard 1.0, the
   value the simulator already assigns to the non-converged step itself.
3. The reported hazard metric and the causal-harm rule use one definition, the
   normalized maximum exceedance, against the environment's declared voltage band.
4. Adversary v2 maps ``L1_conformal``, ``L1_sanity`` and ``L2_quarantine`` blocks to
   their specified mutations, and the ``v2_no_retention`` variant keeps no archive.
"""

import os

ENABLED = os.environ.get("SAS_SHIELD_R1_FIXES") == "1"
