# Amendment A-ext: analysis plan for the extended-run experiments

Written on 9 November 2026, after the extended-run runners were smoke-tested on single episodes and
before any extended-run result file existed. It amends `STATISTICAL_PLAN_FINAL.md` for the extended-run
experiments only. Every initial-run result keeps its frozen analysis.

## Status of the analysis

The confirmatory questions of the frozen plan were chosen after an earlier pass on seeds
1000-1029. The extended-run analysis is therefore reported as exploratory with a pre-specified
analysis: the comparisons, outcomes, margins and adjustment below are fixed here, before
the data exist. Seeds 1030-1149 have never been used by any analysis.

## Primary contrasts (paired on scenario and seed, S2 to S7)

| ID | Stack arm | Comparator (same fallback) | Seeds |
|---|---|---|---|
| P1 | FULL (shed-first fallback, absorbing) | B1_RECOVERY | 1000-1149 |
| P2 | FULL_FB_B1 (incumbent as fallback) | B1 | 1000-1149 |
| P3 | FULL_FB_R2 (corrective fallback) | B1_R2 | 1000-1099 |
| P4 | FULL_R2_NA (corrective, non-absorbing) | B1_R2 | 1000-1099 |
| P5 | FULL_RC_R2_NA (regime-calibrated L1, corrective, non-absorbing) | B1_R2 | 1000-1099 |

Outcomes: served-demand fraction and hazard severity integral. The violation fraction and
normalized unserved energy are reported but are not verdict outcomes. Normalized unserved
energy is dropped from the verdict because it is a near-complement of served demand.

## Verdict rule (replaces F5 for the extended runs)

For each contrast and scenario:

* **worse**: a paired t-test on served demand or hazard is significant after Holm
  adjustment across all 60 difference tests (5 contrasts, 6 scenarios, 2 outcomes), in
  the direction that favors the comparator;
* **better**: significant in the stack's favor on one outcome and not worse on the other;
* **equivalent**: TOST passes on served demand at margin 0.05 and on hazard at margin 10
  (a mean normalized exceedance of 0.05 over the 200 intervals), each Holm-adjusted across
  its 30 tests;
* **inconclusive** otherwise.

A sign-flip permutation test (100,000 assignments) is reported beside every t-test. Where
more than a quarter of the paired differences are exactly zero, the exact sign test on the
non-zero differences replaces the t-test.

## Fallback against the incumbent

B1_RECOVERY and B1_R2 are each compared with B1 on served demand, hazard and the violation
fraction (Holm across the 36 tests). Collapses are compared with an exact McNemar test on
episodes pooled over S2-S7, for each pair.

## Causal harm (replaces the F3 direction)

The per-attempt causal-harm rate is estimated with an episode-cluster percentile bootstrap.
Against a target tau = 0.05 the stack is **shown to meet** the target only if the one-sided
95% upper bound lies below tau, is **shown to exceed** it if the lower bound lies above
tau, and is **undetermined** otherwise. The rate is reported under the specified harm rule
(threshold 1e-9) and under a materiality rule: incremental unserved energy above 0.5 MWh in
the interval (about 2% of one interval's demand) or an incremental hazard above 0.05.
Frequencies are also reported per mission hour (16.67 h per episode). The placebo,
leave-one-attempt-out and search-attacker runs are descriptive.

## Calibration, protection, adoption, sensitivity

Descriptive, with intervals: coverage of each of the 80 calibration cells on 2,000 fresh
trajectories; full-stack outcomes under five further calibration draws (realizations 0-4 at
n = 80, chosen by index, not by threshold); arms under the protection model; the
causal-harm rate against adoption probability; first-order variance-based sensitivity
indices from the Latin-hypercube design (given-data correlation-ratio estimator, 16
equiprobable bins, bias-corrected, bootstrap intervals over configurations).

## Execution log (appended after the runs, 9 November 2026)

- The main mode stopped twice with a NumPy out-of-memory error on the 14 GB recording
  machine (after about 20 minutes, and again after 5,569 of 6,450 episodes). The runner
  was changed to append every finished episode to a checkpoint file and to recycle its
  worker processes, and the run was resumed from the checkpoint with 8 to 10 workers.
  Episodes are deterministic in scenario, arm and seed, so a resumed run writes the same
  rows as an uninterrupted one. No analysis choice changed.
- Reporting additions made after the results, none of which changes a test or a margin:
  a criteria table (F1 to F6 as frozen and as amended), a supplementary table of the
  persistence sweep with all three objectives, the agent's control-share range for the
  returning arms, and table layout changes.

## Additions of 13 November 2026 (after every extended-run result had been seen)

These are post hoc. None changes a test, a margin, a verdict or a value reported before
this date, and the manuscript labels each as added after the results.

- **Coincident misses under the materiality rule.** The labeled common-snapshot
  diagnostic was rerun on all five workloads with one change, the harm magnitudes behind
  each label are now written (`run_extended_runs.py snapshot_magnitudes`, output
  `common_snapshot_magnitudes.jsonl`). The rerun reproduces every field of all 3,534
  recorded snapshots, which `analyze_extended_coincidence.py` checks before it relabels them by
  the materiality rule above and repeats the coincident-miss statistics. The
  zero-threshold statistics were regenerated and are unchanged.
- **Causal harm on every main-matrix seed.** `main.csv` already held attempts and
  causal successes per episode for the full stack. The pooled per-attempt rate, with the
  episode-cluster bootstrap and the one-sided bound of the causal-harm rule above, is now
  reported for S3, S5, S6 and S7 on 150 seeds. Episode counts follow the specified rule
  (threshold 1e-9) only.
- **Sign of the stack's difference from RC1 under each calibration draw**, for served
  demand and hazard, computed from the calibration-draw runs already recorded.
- **Disclosure of `FULL_NA`.** The main mode also ran the full stack with the shed-first
  fallback and a returning handover on seeds 1000-1029. It is no primary contrast and
  was not reported before this date. It is now listed with the other arms.
- **Correction.** The sign check above showed that the manuscript's statement "no draw
  reverses the sign of the stack's difference from RC1" held for served demand only.
  The hazard difference changes sign under three of the five draws in S5, and the
  manuscript now says so.
- `analyze_extended_runs.py` was rerun in full. Every value it had written before is unchanged.

