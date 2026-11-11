# Amendment Chronology

## Provenance limitation

The project has no project-local Git history. The original plan's claimed chronology depends on modification times and result timestamps. This limitation is preserved. Phase 1 creates a new explicit revision identifier and hashes instead of retroactively claiming a commit history.

Update, 2026-09-27 (Phase 15): the TCPS folder became a Git repository on this date. Its first commit, `7de89f4`, tagged `phase14-pass`, records the tree as Phase 14 left it. Every later change is a commit. Nothing before that date gains a commit, so the limitation above still holds for the freeze.

## Original frozen plan

`notes/statistical-plan.md`, dated 2026-09-20, declared 30 paired seeds, episode-level comparisons, Wilcoxon tests, BCa intervals, a sign-based effect labeled paired Cliff's delta, TOST, Holm families, pooled Clopper-Pearson attack intervals, terminal escalation metrics, and F1 through F6. The file is preserved byte-for-byte with SHA-256 `A8C3E57B27327316CF1DC6AC5DB202DD662148983C6733FF7610F2484485E53A`.

## Previously added or altered analyses

| Item | Status before this revision | Evidence and reason |
|---|---|---|
| S5 and S6 constructed residual scenarios | Addendum described as pre-run, chronology not independently verifiable | `notes/experiment-log.md` reports a design pass and later scenario edit |
| `SHADOW_OFF` bound-check removal | Declared before old run | Old diagnostic returned inert result |
| `SHADOW_LEX` lexical-check removal | Post-result exploratory | Added after `SHADOW_OFF` failed to identify the claimed check |
| L2 decomposition family | Exploratory and absent from original family list | Present in code/results after the plan |
| FULL_PROV | Exploratory amendment | Intended to test provenance boundary after observed weakness |
| v2 attacker | Replaced earlier attacker and changed several mechanisms together | Whole-attacker comparison cannot identify component cause |
| Calibration-size sweep | Added analysis | One calibration fit per size and moving holdout made causal interpretation invalid |
| Persistence frontier | Added analysis | Used 15 seeds and 150 steps, then imported unmatched B1 data |
| TOST implementation | Unrecorded departure | Code used unadjusted composite TOST decisions despite the plan |
| Attack interval | Planned and implemented, but invalid for adaptive clustered attempts | Independence assumption does not hold |
| Audit completeness claim | Overclaim | Existing verifier accepts header-only and suffix-truncated logs |

## Current corrected plan amendments

| Amendment | Reason | Confirmatory status |
|---|---|---|
| Pure or copied-state counterfactual with trajectory noninterference | Counterfactual mutated the live agent | Required validity repair |
| Adoption, actuator effect, incremental harm, and causal success split | Old success metric failed immune control | Required validity repair |
| Matched same-state and same-disturbance no-injection replay | Command similarity is not causality | Required validity repair |
| B1_RECOVERY and continued post-handover simulation | Terminal escalation censored mission outcomes and B1 lacked recovery | Confirmatory primary comparator |
| Full-mission service and hazard metrics | Command preservation is not physical availability | Confirmatory outcomes |
| Trajectory-level split conformal with disjoint fit/calibration/evaluation | Old score fitting reused calibration data and serial dependence was mishandled | Confirmatory calibration design |
| Fixed evaluation trajectories and 20 independent calibration realizations | Old size sweep moved the holdout and had one fit per size | Confirmatory sensitivity design |
| Mean-aligned paired tests and TOST | Old mean prose used signed-rank inference | Confirmatory statistical repair |
| Fixed-family Holm on both TOST sides | Old implementation omitted TOST multiplicity | Confirmatory statistical repair |
| Episode-cluster attack bootstrap | Adaptive attempts are clustered | Confirmatory uncertainty repair |
| Common-snapshot augmented-state decisions | Closed-loop arms do not share workload | Confirmatory diagnostic |
| V1 independent check pair and S7 compound regime | One post-result check pair is insufficient validation | Confirmatory independent validation |
| Attacker component ablations | v1/v2 changes many components together | Prespecified mechanism analysis |
| Matched 30-seed, 200-step persistence and baseline data | Old plot mixed horizons and seed counts | Confirmatory trade-off analysis |
| Nondominated subset computation | Old sweep included dominated points | Confirmatory frontier construction |
| Headroom, voltage-band, and disturbance sensitivity | Physical claims depend on unswept parameters | Prespecified sensitivity |
| Exact five-minute step convention and quasi-static limitation | Old paper omitted physical time scale and overread movement limits | Reporting and metric repair |
| Signed terminal audit record and stage-wise reconstruction | Hash chain did not prove completeness and reconstruction reused recorded projection | Required validity repair |
| End-to-end component timing | Old timing excluded plant and lacked hardware boundary | Prespecified testbed benchmark |

## Rules after freeze

1. Do not edit the two machine-readable configuration files after corrected result generation begins.
2. If execution is impossible as specified, stop, create a new versioned plan, record the reason, and rerun every affected family.
3. Bug fixes that change trajectories require complete affected reruns.
4. Analyses proposed after inspecting corrected outcomes are labeled exploratory and cannot replace a failed confirmatory result.
5. Old outputs remain under their original paths. New outputs use `results/revision_v1`.

## Phase 10 amendments, 2026-09-27

Neither machine-readable configuration file was edited. Each amendment below is an
implementation or reporting repair under rule 2, recorded after corrected results
existed.

| Amendment | Reason | Effect on evidence |
|---|---|---|
| Persistence sweep rerun with the full summary row (`experiments/run_persistence_service.py`, output `raw/persistence_service_episodes.csv`) | The retained Phase 9 runner wrote eight fields and omitted normalized unserved energy, so the frozen section 15 frontier objectives could not be computed | Same 360 frozen jobs, seeds, horizon and continuation. All eight retained fields reproduce exactly in all 360 rows (`VERIFY OK`). The retained file is unchanged. |
| Deterministic constant paired differences rendered without `d_z` | A constant difference has zero sampling variance, so the stored `d_z` is a ratio of the constant to floating-point rounding noise (about -2.9e15 for two S4 command-preservation cells) | Display only. The analysis JSON is unchanged, and the plan's family position and p = 1 placeholder are retained. |
| Analysis provenance fields recorded as repository-relative paths | `source_episodes` and `statistical_authority` held absolute paths that carry the machine's user name | Metadata only. Estimates, intervals and p-values are unchanged. |
| Manuscript values bound through generated `\rv{key}` macros | Section 18 prohibits manually typed statistical numbers | Every empirical prose value now names its JSON path in `summaries/manuscript_values.json`. |

The Phase 9 report states that the ten CSV artifacts contain 10,786 rows. They contain
10,666 rows. The frozen plan's 10,786 counts execution jobs, and it includes the 120
common-snapshot jobs, whose output is the record-level JSONL file rather than a CSV.
The row counts in the Phase 9 table are correct, and only its total was misstated.

The frozen plan names `experiments/run_revision_attacks.py` as the attack runner. That
file does not exist. The corrected attack sweeps were produced by
`experiments/run_adversarial.py` with explicit `--out`, `--episode-output` and
`--attempt-output` names, which writes to `results/revision_v1`. The supplement
cites the runner that exists, and Phase 14 must reconcile the plan's runner names with
the package.

## Phase 14 reconciliation, 2026-09-27

Neither machine-readable configuration file was edited. The frozen plan names each
experiment's runner by an intended file name, and four of those files were never
written. `experiments/reproduction_plan.py` now records, for every plan stage, the
runner the plan names, the runner that produced the output, the exact commands, and
the worker counts the run logs record.

| Plan stage | Runner the plan names | Runner that ran |
|---|---|---|
| `corrected_attack_v2` | `experiments/run_revision_attacks.py` | `experiments/run_adversarial.py` |
| `corrected_attack_v1_contrast` | `experiments/run_revision_attacks.py` | `experiments/run_adversarial.py` |
| `common_snapshot_shadowing` | `experiments/run_common_snapshot.py` | `experiments/run_common_snapshot_diagnostic.py`, then `summarize_common_snapshot.py` |
| `persistence_sensitivity` | `experiments/run_revision_sensitivity.py` | `experiments/run_sensitivity.py`, then `run_persistence_service.py` |
| `csds` | `experiments/run_revision_csds.py` | `experiments/run_csds.py` |

The common-snapshot stage names `raw/common_snapshot_decisions.csv` as its output. The
diagnostic writes `raw/common_snapshot_records.jsonl` instead, one record per evaluated
snapshot, 10,936 records for the 120 planned jobs.

`experiments/run_adversarial.py` was edited at 05:44 on 2026-09-25, after the adaptive
sweep finished at 03:04 and before the scripted contrast started. The edit added a
scenario axis. A rerun with the current code reproduces every field of the retained
adaptive rows and attempts, tested on sampled episodes, and adds a `scenario` column to
the attempt file and a `scenarios` key to the summary.

The pipeline runner of the reproducibility specification
(`experiments/run_revision_pipeline.py`), which was to refuse to start on a hash
mismatch and to write per-job metadata, was never built, and the `manifests/` and
`logs/` directories it describes were never created. The main-matrix and
persistence-service rows carry the frozen plan's canonical hash in `plan_hash`. The
replication package's `MANIFEST.json` records every stage's commands, outputs, row
counts and SHA-256 values.

The replication package renames the system for double-anonymous review. The experiment
plan's `result_root` contains the working name, so the packaged plan differs from the
frozen file in that one string. `plan/ANONYMIZATION.json` in the package records the
frozen and packaged hashes, and the packaging script checks the original against the
freeze manifest before it renames.

## Phase 15 clean-environment amendments, 2026-09-27

Neither machine-readable configuration file and neither lock recorded in the freeze
manifest was edited.

The frozen lock, `requirements-revision.lock`, was written as the transitive closure of
the direct requirements. The interpreter that produced every corrected result held 454
packages, and one of them changes results: `numba` 0.64.0. pandapower's `runpp`
compiles its power-flow kernels with numba whenever numba can be imported. A fresh
environment built from the frozen lock alone regenerated every table, figure and prose
value from the retained rows, but 9 of the 18 bit-exact episode re-run tests failed in
the last bits of `dispatch_efficiency` and of three hazard severities. With `numba`
0.64.0 and `llvmlite` 0.46.0 installed, all 18 pass. The new
`requirements-revision.hashed.lock` pins the frozen lock plus these two packages, each
with the SHA-256 of every published file, and is the environment the replication
package installs.

Further faults surfaced on Linux and were repaired without any change to a result: a
path lookup in `run_revision_analysis.py` that failed with the package directly under
the file-system root, a verifier that compared bytes and so rejected Windows line
endings, a backslash input path, a signed zero in four figures' marker paths and
last-bit differences in 269 analysis values (largest relative 2.2e-14), and a Layer 3
NuSMV model that checked repeated application of the action instead of one transition.
No recorded episode used NuSMV. On Linux the sampled episode re-runs match every
decision, block, count and mode, and 17 of 541 compared values differ in their last
bits (largest relative 8.0e-14), so the re-run test stays bit-exact on the recording
platform and allows a relative 1e-10 for floats elsewhere. No prose value, table or
figure content differs on either platform.

## A-r2 (9 November 2026)

The analysis plan of the revision r2 experiments is recorded in `AMENDMENT_R2.md`, written
before any r2 result existed.
