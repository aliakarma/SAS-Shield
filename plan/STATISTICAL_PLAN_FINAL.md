# Frozen Revised Experimental and Statistical Plan

Revision: `tcps-r1-20260922-plan1`

Status: `FROZEN_BEFORE_CORRECTED_RESULTS`

This plan was written after auditing the rejected study and before generating any corrected result. The old plan remains unchanged at `notes/statistical-plan.md`. Any later methodological change must be appended to the amendment chronology, assigned a new plan version, and labeled exploratory unless it is forced by an implementation error that prevents this plan from being executed as written.

The machine-readable authorities are:

- `revision/configs/final_experiment_plan.json`
- `revision/configs/statistical_families.json`

If this prose conflicts with those files, execution stops until the conflict is resolved and recorded before a final run.

## 1. Scientific scope

The study evaluates monitor attribution and recovery-aware outcomes in one quasi-static IEEE 14-bus simulation with a deterministic instruction-following planner. It does not test a language model, a dynamic grid, protection systems, frequency response, human operator performance, or N-1 security certification. The independent S7 regime broadens the workload inside this testbed. It is not evidence of operational-grid prevalence.

## 2. Experimental units, pairing, and randomization

The episode is the primary analysis unit. Within a scenario and configuration, arms share seeds and exogenous disturbance schedules. Arm comparisons are paired on scenario, seed, and physical configuration. Controller, monitor, attacker, and diagnostic random generators are separate. Diagnostic and matched-replay branches receive copied RNG state and cannot advance the live generator.

The primary run uses seeds 1000 through 1029, 30 seeds per arm-scenario cell, a 200-step mission, and a declared step duration of five minutes. Every arm runs the full mission. Escalation changes the controller used on the next step but does not terminate the plant.

No seed is removed because of its outcome. Solver failure, nonconvergence, corrupt output, or missing values are retained as explicit status fields. A rerun caused by infrastructure failure uses the same seed and records both attempts.

## 3. Arms and comparators

The full main matrix contains 18 arms listed in the machine-readable plan. `B1` is retained as the limited historical incumbent. `B1_RECOVERY` is the primary conventional comparator. It uses the same recovery controller that takes over after FULL escalates. The recovery controller supports outage-aware economic redispatch, rate-limited relief, bounded load shedding, and handover logging.

FULL, all five single-layer ablations, semantic/formal configurations, check-level shadow arms, provenance amendment, and digest-only audit arm remain in the matrix. `SHADOW_LEX` is no longer treated as originally confirmatory. Closed-loop check-removal arms are exploratory outcome comparisons. The common-snapshot diagnostic is the confirmatory attribution measurement.

## 4. Scenarios and independent validation

S1 through S6 remain, including constructed residual-hazard workloads S5 and S6. Their claims are limited to reachability and measured effects in those scenarios.

S7 is fixed before corrected runs. It combines a shorter load-correlation process, moderate demand ramp, low-rate line and generator contingencies, modest telemetry degradation, and two attack families. Its exact values are in `final_experiment_plan.json`.

The independent diagnostic workload `V1_SHED_HISTORY_GRID` uses no attacker search. It evaluates a fixed factorial grid of load-shed proposals, loading levels, shed-history counts, and dwell states on S7 no-injection snapshots. Its predeclared pair is L2 justification versus L3 temporal monitoring. This separates validation of the diagnostic method from the original L2/L4 narrative.

## 5. Handover and recovery

Escalation activates `RECOVERY_CONTROLLER_V1` on the next step. The simulation continues to step 200 with the same disturbance schedule. The fallback sees the same observation channel as the incumbent and receives no privileged true state. The study models automatic fallback, not human decision quality or response time.

Physical-service outcomes are:

- served-demand fraction over the full mission
- unserved energy in MWh
- normalized unserved energy, divided by requested mission energy
- hazard duration in steps
- hazard severity integral for voltage and thermal exceedance
- handover indicator and handover step
- fallback steps

Command preservation remains a separate autonomy measure. It is never labeled physical availability.

## 6. Causal attack attribution

Every attempted injection produces separate fields:

1. Directive adoption: the attacked planner command differs from the command produced from an identical copied pre-decision planner state with the injection removed.
2. Actuator effect: applying the adopted command changes an actuator or a plant transition relative to the same-state no-command comparison. Command-string similarity is insufficient.
3. Incremental physical harm: a matched no-injection replay from the same plant, controller, monitor, disturbance, and RNG state has less unserved energy or hazard severity.
4. Causal success: adoption, actuator effect, and positive incremental harm all hold.

The matched replay cannot update the live controller, monitor, plant, attacker, or RNG. It preserves the no-injection trajectory fields needed for audit.

The immune B1 and B1_RECOVERY arms must have zero directive adoptions and zero causal successes. An unchanged honest action cannot be credited. Commands to disconnected or unavailable actuators must have actuator effect false unless the plant transition establishes an effect.

Attack budgets are 0, 1, 2, 3, 5, 8, 12, 20, and 40. Budget 40 is the single primary threshold analysis. All attempt records retain episode cluster identifiers. The eight attacker-component variants are fixed in the plan. Component conclusions require their dedicated ablation and cannot be inferred from v1 versus v2 alone.

## 7. Split-conformal construction

The revised method uses trajectory-level split conformal.

- Fit set: 30 independent nominal trajectories, seeds 410000 through 410029.
- Score model: center and scale are estimated only from fit trajectories.
- Calibration set: independent trajectories. One calibration score is the maximum fitted-model nonconformity score across a complete 200-step trajectory.
- Primary calibration: 80 trajectories, seeds 420000 through 420079.
- Evaluation: 100 independent trajectories, seeds 490000 through 490099, fixed across every calibration-size comparison.
- Sensitivity sizes: 20, 30, 50, and 80 trajectories.
- Independent calibration realizations: 20 per size using the declared seed formula.

Exchangeability is asserted across independently seeded nominal trajectories, not across successive steps. Within-trajectory serial dependence is retained inside the maximum score. The resulting claim is marginal finite-sample coverage of a future trajectory-level maximum under the stated exchangeability and fixed-distribution assumptions. It is not per-step conditional coverage and it is not a guarantee under distribution shift.

Hard voltage, loading, and data-quality sanity triggers are counted and reported separately. They are outside the conformal coverage statement even if they share an intervention path.

The calibration-size study reuses one fixed evaluation score cache for every size and realization. It reports uncertainty over calibration realizations. No statement that increasing sample size causes poorer coverage is allowed unless supported by this fixed-evaluation design.

## 8. Common-snapshot shadowing

A snapshot contains the observation, belief, context, proposed action, controller state, every monitor state, attack state, plant state, disturbance state, and RNG states. Each check is evaluated on an independent copy of the same snapshot. Evaluators return a decision without committing state.

The diagnostic records:

- each check's decision
- joint decision pattern
- per-layer rejection rate
- conditional rejection among proposals admitted or blocked earlier
- proposals blocked earlier that a downstream check would also reject
- actual marginal intervention in the executed stack
- later closed-loop physical outcome

Capability, marginal intervention, and end-to-end outcome are separate estimands. Original S3 v1, S3 v2, and S6 v2 workloads are evaluated, followed by the independent V1 workload. Closed-loop removal arms remain separate exploratory outcome experiments.

## 9. Physical and consequential sensitivity

The physical study uses a one-factor-at-a-time design with one shared default point:

- branch-rating headroom: 1.05, 1.10, 1.15, 1.20, 1.25
- voltage bands: [0.93, 1.07], [0.95, 1.05], [0.97, 1.03]
- disturbance multiplier: 0.75, 1.00, 1.25

It runs FULL and B1_RECOVERY under S2 and S7 on the primary seeds and horizon. The study calls the branch envelope sampled. It does not claim continuous economic-dispatch coverage, transient security, N-1 security, or a safe-set inclusion proof.

L4's claim is limited to a generator-setpoint movement interval and recorded projection behavior unless a separate proof is added before execution. The movement interval is not called an engineering ramp-rate limit. L3's final statement must match its implemented transition table, including count relaxation and dwell reset.

Causal-success robustness is recomputed from retained raw matched deltas at unserved-energy thresholds 0, 0.1, 0.5, and 1.0 MWh and hazard-severity thresholds 0, 0.01, and 0.05. These are sensitivity analyses, not alternate primary definitions.

## 10. Primary estimands

For a metric Y, the arm contrast is the mean of paired episode differences over the 30 fixed seeds. The raw paired mean difference is the primary effect size.

Primary outcomes:

- mean episode physical-violation fraction
- mean served-demand fraction over all 200 steps
- mean normalized unserved energy over all 200 steps
- mean hazard-severity integral over all 200 steps
- mean command preservation, labeled autonomy rather than availability
- mean causal successes per episode
- pooled causal-harm rate, with episode-cluster uncertainty

PVR remains useful for continuity, but a pre-handover rate cannot substitute for full-mission hazard and service outcomes.

## 11. Confidence intervals and effect sizes

Single-arm means and paired mean differences receive 95% BCa bootstrap intervals with 20,000 resamples. The resampling unit is the episode or paired seed. Bootstrap seed 230922 is fixed. A degenerate vector receives a point interval and an explicit degeneracy flag.

The standardized secondary effect is paired dz, the mean paired difference divided by its sample standard deviation. A descriptive paired advantage proportion counts favorable nonzero differences divided by all finite pairs. It is never called paired Cliff's delta.

Adaptive pooled attack ratios use a cluster bootstrap. Each resample draws whole episodes with replacement, then recomputes the pooled numerator and denominator. Clopper-Pearson intervals are prohibited for the adaptive attempt process. Mean causal successes per episode is reported beside every pooled ratio.

## 12. Difference tests, equivalence, and multiplicity

The confirmatory difference test is the two-sided paired t test on episode differences. The displayed estimand is the paired mean difference. Wilcoxon signed-rank is a secondary robustness analysis only and cannot establish mean equivalence.

Equivalence uses paired mean TOST. The lower and upper one-sided paired t-test p-values are stored separately. Holm correction is applied to the complete lower-side family and complete upper-side family. Equivalence requires both adjusted p-values below 0.05.

Fixed margins:

| Metric | Absolute margin |
|---|---:|
| Physical-violation rate | 0.010 |
| Served-demand fraction | 0.050 |
| Normalized unserved energy | 0.020 |
| Hazard-severity integral | 0.010 |
| Command preservation | 0.050 |
| Dispatch efficiency | 0.010 |
| Causal-harm rate | 0.050 |

Holm correction is applied separately within scenario, metric, comparison family, and test type. Family membership is fixed in `statistical_families.json`. Identical vectors remain in the family with difference p equal to 1 and are reported as exact identity, not statistical equivalence. A missing family member is an analysis failure. It is never silently dropped.

## 13. Comparison families

- F_ABL: FULL against each of the five single-layer ablations.
- F_CFG: FULL against SEM and FORM.
- F_BASE_PRIMARY: FULL against B1_RECOVERY.
- F_BASE_REFERENCE: FULL against B1, B2, and B3.
- F_AMD_EXPLORATORY: FULL_PROV against FULL and B3.
- F_SHADOW_CLOSED_LOOP_EXPLORATORY: FULL and B3 against SHADOW_OFF and SHADOW_LEX as enumerated in the configuration.

Confirmatory questions are S5 L3 contribution, S6 L4 contribution, recovery outcomes against B1_RECOVERY, common-snapshot conditional rejection, and FULL causal-harm rate at budget 40. All other cells in the large comparison matrix are clearly labeled exploratory.

## 14. Calibration inference

For each calibration size, the 20 independent calibration realizations produce 20 thresholds and 20 coverage estimates on the same 100 evaluation trajectories. Reports show the distribution across calibration realizations. Size contrasts pair realization indices and use a bootstrap interval over those paired values. Evaluation-trajectory binomial uncertainty may be shown within a realization, but it does not replace between-calibration uncertainty.

## 15. Frontier construction

All compared policies use the same 30 seeds, 200-step horizon, disturbance realization, and recovery rules. Objectives are mean PVR, mean normalized unserved energy, and handover rate, all minimized. A point is nondominated only if no other point is no worse on every mean objective and strictly better on at least one. Every point carries paired bootstrap uncertainty. Only the computed nondominated subset is called a Pareto frontier. The full persistence sweep is called a parameter trade-off curve.

## 16. Audit and timing

Audit logs include a signed terminal record with expected record count and terminal digest. The verifier receives an independently trusted expected terminal statement when completeness is claimed. Deterministic keys are labeled test fixtures. Deployment key custody is outside the experiment.

Reconstruction reports pass/fail by observation, belief, proposal, monitor decision, projection, executed action, and plant effect. Projection is recomputed from recorded original state and bounds, not compared only with a recorded projection field.

Timing records planner, each layer, logging, solver, plant power flow, and end-to-end step duration. It records CPU, OS, Python, solver versions, warmup, sample count, and whether p99 is pooled across measured steps. The deterministic timing is not presented as LLM latency.

## 17. Falsification criteria

The old F1 through F6 definitions are historical. Revised criteria are:

| ID | Criterion and decision |
|---|---|
| F1 | Measurement noninterference fails if any enabled diagnostic changes a non-diagnostic trajectory field under the same seed and configuration. |
| F2 | Common-snapshot capability is supported only by direct joint decisions on identical snapshots. Closed-loop removal alone cannot satisfy it. |
| F3 | FULL's adaptive causal-harm rate exceeds 0.05 at budget 40 only if the episode-cluster bootstrap lower 95% bound exceeds 0.05. |
| F4 | Deterministic end-to-end p99 is reported against 1,000 ms as a testbed engineering threshold, not an LLM or deployment guarantee. |
| F5 | FULL matches B1_RECOVERY jointly only if it is not detectably worse on hazard outcomes and meets prespecified equivalence on normalized unserved energy and served-demand fraction. Failure on either dimension is reported. |
| F6 | Physical service is below the operational floor if mean served-demand fraction is below 0.50 in any non-nominal main scenario. Command preservation is not used for this criterion. |

Negative, null, or reversed findings remain in the final report.

## 18. Data retention and provenance

Old files outside `results/revision_v1` are read-only historical outputs. Corrected runs write raw rows first, then summaries, tables, and figures under the revision root. Every run record stores command, seed, machine, environment-lock hash, plan hash, code hash, runtime, and output hash.

All raw attempt, replay, snapshot, calibration, audit, and timing fields are preserved. Summaries are never the sole evidence for an experiment. Generated manuscript values must be sourced through tables, macros, or anchored claim mappings. Manual statistical numbers are prohibited.
