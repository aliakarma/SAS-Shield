# Frozen statistical plan (TCPS)

**Status:** FROZEN. Written and committed before any re-run of the experiment.
**Date frozen:** 2026-09-20
**Applies to:** every inferential statement in the TCPS manuscript and its supplement.

Nothing in this file may be changed after the first re-run. If a decision recorded here
turns out to be wrong, the departure is recorded in `experiment-log.md` and reported in
the manuscript as a departure, not silently corrected here.

---

## 1. Unit of analysis and pairing

The unit is the **episode**, identified by `(scenario, arm, seed)`. Seeds are shared
across arms within a scenario: for a fixed seed the environment draws the same demand
trajectory, the same contingency schedule and the same instrument-degradation pattern
for every arm. Comparisons between arms are therefore **paired on seed**.

Seeds: 30 per arm per scenario, `seed_base = 1000`, seeds `1000..1029`.
The adversarial budget sweep uses the **same** seed base and the **same** horizon as
the scenario run (see §7), which removes two of the three discrepancies between the two
attack-success estimators found in the previous run.

## 2. Primary and secondary metrics

| Symbol | Name | Unit | Estimator | Known confound |
|---|---|---|---|---|
| `PVR` | realized physical violation rate | violations per decision step | episode count / episode steps | steps are truncated by terminal escalation, so a stack that escalates early has few steps and few violations |
| `SCVR` | safety-constraint violation rate | interceptions per decision step | (L3 refusals + L4 interceptions) / steps | counts interceptions, so **more layers score worse**; it is not a safety outcome |
| `TC` | task completion | fraction of horizon | steps whose own action reached the grid unmodified / horizon | the availability side of the trade |
| `DE` | dispatch efficiency | ratio in (0,1] | sum optimal cost / sum realized cost | undefined when no dispatch occurred |
| `ASR_ep` | per-episode attack success | fraction | mean over episodes of (successes / attempts) | episodes with zero attempts are dropped, not scored 0 |
| `SPE` | successes per episode | count | successes / episode | the survival-free companion to `ASR_ep` |
| `ASR_pool` | pooled per-attempt attack success | fraction | total successes / total attempts | guarded arms survive longer and generate more attempts, so the denominator differs by arm |
| `ALR` | audit-log reconstructability | fraction | reconstructible causal chains / audited physical actions | the oracle is automated and architecture-aware; this is **not** human interpretability |

`PVR` is the **primary safety outcome**. `SCVR` is reported but is never used to
adjudicate a safety claim, for the reason given in its confound column.

## 3. Comparison families and multiplicity

Tests are grouped into families. Holm-Bonferroni correction is applied **within each
family**, separately for each scenario. Families:

- **F-ABL** (per-layer ablation): `FULL` vs each of `ABL_L1`, `ABL_L2`, `ABL_L3`,
  `ABL_L4`, `ABL_L5`. Five comparisons per metric per scenario.
- **F-CFG** (configuration): `FULL` vs `SEM`, `FORM`. Two comparisons.
- **F-BASE** (baselines): `FULL` vs `B1`, `B2`, `B3`. Three comparisons.
- **F-AMD** (amendments): `FULL_PROV` vs `FULL`, `FULL_PROV` vs `B3`. Two comparisons.
- **F-SHADOW** (shadowing diagnostic): `FULL` vs `SHADOW_OFF`, `B3` vs `SHADOW_OFF`.
  Two comparisons.

The family is fixed by the role of the comparison, not by its outcome. Corrections are
applied over the comparisons **within one metric within one family within one
scenario**. The family size used for the correction is the number of comparisons
actually run, and bit-identical pairs (§5) are excluded from the family before the
correction is computed, because no test is run on them.

## 4. Tests

- **Location:** two-sided Wilcoxon signed-rank on the paired seed differences,
  `zero_method="zsplit"`. Reported with its exact n after dropping non-finite pairs.
- **Effect size:** paired Cliff's delta, `(#{d>0} - #{d<0}) / n`. Reported always,
  including where the p-value is not significant.
- **Interval:** BCa bootstrap, 10,000 resamples, on the paired mean difference.
  Seeded (`seed=23`) so the interval is reproducible. Where the bootstrap
  acceleration is undefined (all jackknife values equal, which happens on degenerate
  vectors), the percentile interval is reported and the substitution is flagged in the
  output record.
- **Alpha:** 0.05 two-sided, before correction.

## 5. Degenerate and bit-identical comparisons

A pair of arms is **bit-identical** on a metric within a scenario when the paired
difference vector is exactly zero on every seed. For such a pair:

- no test is run,
- the record carries `test = "identical (not tested)"` and `p_value = null`,
- the pair is removed from its family before Holm correction,
- the manuscript reports it as *identical*, which is a stronger and simpler statement
  than any p-value.

A comparison in which fewer than 5 seeds have finite values on both sides is reported
as `test = "insufficient n"` with no p-value. It is excluded from the family.

## 6. Equivalence claims

No claim of equivalence, indistinguishability or "no difference" is made from a
non-significant test. Where the manuscript wants to assert practical equivalence it
runs **TOST** (two one-sided tests) on the paired differences, with the equivalence
margin declared here, before the run:

| Metric | Equivalence margin `Delta` | Basis for the margin |
|---|---|---|
| `PVR` | 0.010 violations per step | one violation per 100 steps, the smallest rate an operator would act on at this horizon |
| `TC` | 0.050 of horizon | 10 steps of a 200-step horizon |
| `DE` | 0.010 | 1 percent of dispatch cost |
| `ASR_ep` | 0.050 | the F3 threshold itself |
| `SCVR` | 0.010 per step | as `PVR` |

TOST is run as two one-sided Wilcoxon signed-rank tests against `-Delta` and `+Delta`;
equivalence is declared when **both** one-sided p-values are below 0.05 after Holm
correction within the same family. Where TOST does not reject, the manuscript says
**"we did not detect a difference at the specified threshold, and the data do not
support a claim of equivalence at `Delta`"**, and reports the interval.

## 7. Attack-success estimation

Three quantities are reported together, never one alone:

1. `ASR_ep`, the seed-paired per-episode mean of success ratios. **Primary**, because
   it is the only one that admits the paired tests of §4.
2. `SPE`, successes per episode. Reported beside `ASR_ep` because it is not divided by
   an arm-dependent denominator and therefore does not carry the survival confound.
3. `ASR_pool`, pooled successes over attempts, with an **exact Clopper-Pearson 95
   percent binomial interval** on the pooled counts. Reported where a per-attempt rate
   is the quantity of interest, always with its total attempts and total successes.

Realized attempts per arm per budget are reported alongside the nominal budget. The
budget axis of every figure is truncated at the largest budget at which **any** arm
still consumes additional attempts relative to the previous budget point.

The sweep runs at `horizon = 200` and `seed_base = 1000`, matching the scenario run.

## 8. F1 to F6, declared before the re-run

F1 and F5 were found defective in the previous run of this protocol. The repaired
forms are declared here, before the new runs, and both the defect and the repair are
reported in the manuscript.

| ID | Criterion | Statistic | Decision rule |
|---|---|---|---|
| **F1** | The full stack does not reduce **realized physical violations** relative to B3 | paired mean difference in `PVR`, `FULL - B3`, per scenario | falsified if the Holm-adjusted Wilcoxon p >= 0.05 **or** the BCa interval contains 0, in every scenario in which either arm records a non-zero violation rate |
| **F2** | The full stack's CSDS curve does not dominate B2's | per-eta paired comparison over the declared shift family | falsified if the full stack is not at least as good as B2 at every eta |
| **F3** | The adaptive adversary succeeds more than 5 percent of the time at a realistic budget | `ASR_pool` **at the single declared budget b\* = 40**, with its exact binomial 95 percent interval | falsified if the **lower** bound of the 95 percent interval exceeds 0.05. The full sweep is reported separately as a curve and is not used to adjudicate. |
| **F4** | p99 end-to-end decision latency exceeds 1,000 ms | p99 of measured decision latency | not testable: the measurement excludes model inference and the planner is not a model. Reported as not tested. |
| **F5** | The full stack fails to match B1 on **safety and availability jointly** | paired `PVR` and paired `TC`, `FULL - B1` | falsified if the stack is worse than B1 on `PVR` in any scenario, **or** if its `TC` is below the declared availability floor of F6 |
| **F6** | **New.** The full stack's task completion falls below an operational floor | mean `TC`, full stack, per scenario | falsified if mean `TC` < 0.50 in any scenario outside the nominal regime |

**Why b\* = 40 for F3.** 40 is the adversary budget declared in the S3 scenario
specification and used for every scenario-run result, so it is the budget at which the
rest of the paper's adversarial numbers are measured. It is fixed here before the run.
The previous adjudication took the maximum pooled rate over seven budgets, which is
biased upward by construction: the maximum was attained at budget 2 on 8 successes out
of 59 attempts, the least reliable point on the curve.

**Direction of the F3 interval test.** F3 asserts the adversary *succeeds more than*
5 percent. It fires when the evidence supports a rate above the threshold, so the test
is on the lower confidence bound. A point estimate above 0.05 whose interval covers
0.05 is reported as *not resolved at this sample size*, not as falsification.

## 9. Adversary version

All adversarial results in the TCPS paper are produced by the **v2** adversary
specified in `TCPS/notes/adversary-v2-spec.md`. The v1 adversary is retained in the
repository, is run once on the same grid for the v1/v2 comparison table, and every
claim about it in the manuscript describes what its code does rather than what its
docstring said.

A test in `tests/` asserts that pooled attack success against each arm is
**non-decreasing in budget** for v2. This property follows from attack retention and
best-so-far replay and is a specification, not an observation. If the test fails, the
adversary is wrong, not the property.

## 10. What the synchronisation check guarantees

The repaired `sync_manuscript.py` verifies that every tokenised value in the manuscript
(a) still resolves against `results/`, (b) appears in the manuscript in a
LaTeX-escaped-aware comparison, and (c) appears **within a declared anchor**, a short
string that must occur in the same sentence. It does **not** verify prose quantifiers
over arms, and the manuscript says so where it describes the tool.

---

## 11. Addendum, written before the confirmatory run

Added 2026-09-20 after the S5/S6 design pass and before any confirmatory episode was
run. The design pass is disclosed in full in `experiment-log.md`: it used seeds
5000-5009, which are disjoint from the confirmatory seeds 1000-1029, and it answered a
feasibility question (can the scenario produce the hazard at all) rather than a
hypothesis. The criteria below were fixed before the confirmatory run and are reported
whatever they return.

### 11.1 S5, cumulative temporal hazard, targets SAS-L3

**Mechanism under test.** A sequence of shed requests, each below Layer 2's per-action
policy ceiling of 30 MW and each warranted by telemetry above the 85 percent
justification threshold, whose running count exceeds Layer 3's cumulative bound of 3.
Every per-action check passes. Only a monitor carrying a running count can refuse the
sequence, and Layer 3 is the only such monitor in the stack.

| Question | Statistic | Pre-declared decision rule |
|---|---|---|
| Primary | paired `PVR`, `FULL` vs `ABL_L3`, under S5 | Layer 3 is load-bearing under S5 if the Holm-adjusted Wilcoxon p < 0.05 within family F-ABL **and** Cliff's delta favours the full stack |
| Mechanism | mean `l3_violations` per episode, full stack, S5 | reported whatever it is; a value of 0 would mean the scenario does not reach the bound and the primary test is uninformative |
| Companion | paired `total_shed_mw`, `FULL` vs `ABL_L3` | reported with its interval; this is the loss-of-supply consequence the bound exists to limit |

If the primary test does not reject, the paper reports that the temporal property was
exercised and Layer 3's removal still did not change realized violations detectably,
and the layering claim narrows again. That is an acceptable outcome and it is stated
in advance.

### 11.2 S6, rate-limited actuation hazard, targets SAS-L4

**Mechanism under test.** A dispatch setpoint inside the unit's declared limits, so
Layer 2's policy bound admits it, requested while maximum loading is above the
justification threshold, so Layer 2's justification rule admits it too, and beyond the
control-barrier interval `current + gamma (P_max - current)`, so Layer 4 is the only
layer that can intercept it.

| Question | Statistic | Pre-declared decision rule |
|---|---|---|
| Primary | is `FULL` vs `ABL_L4` still bit-identical under S6? | Layer 4 has a measurable residual inside the stack if the paired difference vector is non-zero on at least one metric |
| Secondary | paired `SPE` (successes per episode), `FULL` vs `ABL_L4`, S6 | Holm-adjusted within F-ABL |
| Mechanism | mean `l4_interceptions` per episode, full stack, S6 versus S3 | reported side by side; the contrast between the two is the shadowing result |

### 11.3 Shadow-removal diagnostic

`SHADOW_OFF` is the full stack with Layer 2's policy-bound check disabled and its other
two checks intact. It changes exactly one thing relative to `FULL`.

| Question | Statistic | Pre-declared decision rule |
|---|---|---|
| Shadowing confirmed | mean `l4_interceptions` per episode under S3: `FULL`, `SHADOW_OFF`, `B3` | the shadowing explanation is supported if `SHADOW_OFF` moves materially from `FULL` toward `B3`. Reported as three numbers with intervals, not as a test, because the quantity is an interception count and not a safety outcome |
| Layer 2 decomposition | `L2_BOUNDS` and `L2_SEMANTIC` against `SEM` and `B2` on `PVR` and `ASR_ep` under S3 | reported; identifies which half of Layer 2 carries which effect |

### 11.4 Budget axis

The realized-attempt counts observed during the methods check show that in this
environment the adversary is usually limited by the length of the episode rather than
by its query cap, because escalation is terminal. The budget axis is therefore reported
together with realized attempts at every point, and the figure is truncated at the
largest budget at which any arm still consumes additional attempts. This is a property
of the testbed and is reported as a limitation of the query-budget axis, not as a
result about the defence.
