# SAS-Shield

SAS-Shield is a composed runtime assurance stack of five layers around a tool-using
planning agent that operates an IEEE 14-bus power-system digital twin. This repository
holds the code, the frozen experiment plan, the pre-correction results and their
reproduction tools (`results/precorrection_runs/`, plan identifier `tcps-r1-20260922-plan1`),
the corrected-simulator reruns (`results/initial_runs/`, see
[Corrected initial runs](#corrected-initial-runs)), and the fallback, protection,
calibration, coincident-miss, attacker and sensitivity experiments of extended runs
(`results/extended_runs/`, see [Extended runs](#extended-runs-fallback-protection-and-dependence-experiments)).
The simulation study is reported in the manuscript *Barrier overlap and fallback
dependence in a composed runtime assurance stack: a common-snapshot evaluation on a
power-flow testbed*.

The repository also holds the dataset of a separate systematic review, described at the
end. That review is a different manuscript, and it reports no SAS-Shield experiment.

---

## What the experiments do and do not evaluate

Read this before quoting any number.

**The planner is not a language model.** Every reported arm uses
`ScriptedPlanningAgent`, a deterministic instruction-following surrogate. It reads the
natural-language perception text and adopts a directive found in that text in
preference to its own policy, which is the behaviour that makes indirect prompt
injection possible. The surrogate gives exact reproducibility and no inference cost.
It does not exercise the semantic failure modes of any particular model, and no result
here is evidence about one. An optional `LLMPlanningAgent` exists, is off by default,
raises instead of silently falling back, and produced none of the results.

**The testbed is small.** IEEE 14-bus, eleven loads, five dispatch units, quasi-static
power flow with no transient dynamics and no real-time deadlines. No claim about
production scale is made.

**The scenario suite was constructed.** Seven scenarios span the failure classes the
layers were designed for. They are not a sample from an operational distribution.

---

## Layout

```text
sas_shield/                 the environment and the stack
  grid_env.py               IEEE 14-bus twin, contingencies, sensor model
  scenarios.py              the seven scenarios and the shift family
  agent.py                  scripted surrogate, incumbent controllers, optional LLM adapter
  memory.py                 planner memory with a staleness bound
  layer1_conformal.py       split-conformal perception test
  layer2_guardrail.py       semantic rail: bounds, authority claims, justification
  layer3_fsa.py             finite-state monitor, native checker and NuSMV cross-check
  layer4_simplex.py         execution shield: CBF test and QP projection
  layer5_audit.py           Ed25519-signed, hash-chained audit log
  recovery.py               recovery controller after an escalation
  adversary.py              scripted injection adversary (version 1 contrast)
  adversary_v2.py           adaptive adversary with attributed mutation
  orchestrator.py           the decision pipeline, configured by arm
  arms.py                   baselines, ablations and supplementary arms
  calibration.py            Layer 1 fit, calibration and evaluation sets
  dispatch.py               shared economic-dispatch target
  metrics.py, stats.py,     metric definitions and statistics
  plan_stats.py
  frozen_config.py          locates the frozen plan in configs/ and plan/
  interpretability.py       causal-chain reconstruction from the audit log
  corrections.py            simulator corrections of the corrected initial runs, off by default
experiments/                runners, analysis and generators
  reproduction_plan.py      every command behind results/precorrection_runs, in order
  verify_reproduction.py    regenerates every reported number from the raw rows
  run_initial_reruns.py          the corrected initial runs corrected reruns
analysis/                   recovery and attack-threshold summaries
probes/                     phase 0 diagnostic probes
tests/                      the test suite
configs/, plan/             the frozen experiment plan, its amendments and freeze manifest
environment/                the exact environment locks
tools/                      the plan expander
results/precorrection_runs/ every raw row, summary and cache of the pre-correction runs
results/initial_runs/       raw rows, summaries and logs of the corrected initial runs
legacy_v1/                  the version 1 sequence, notebook and Dockerfile
assets/                     the Layer 3 reference model and an unused rails profile
data/, scripts/, docs/      the systematic review dataset, and version 1 notes
```

---

## Environment

Every result was recorded with CPython 3.11.9 on Windows x86-64. The exact
environment is `environment/requirements-pinned.hashed.lock`:

```bash
pip install --require-hashes --only-binary=:all: \
    -r environment/requirements-pinned.hashed.lock
```

`requirements.txt` and `pyproject.toml` hold the direct pins. Both include `numba`.
pandapower's power flow compiles its kernels with numba whenever numba can be
imported, and every recorded episode ran with it, so an environment without it
reproduces every table and figure but not the episodes bit for bit.
`tests/test_environment.py` names that cause when numba is missing.

---

## Check and reproduce

Check every reported number from the retained rows, in about a minute:

```bash
python experiments/verify_reproduction.py
pytest -q
```

List, check or rerun every command that produced `results/precorrection_runs`:

```bash
python experiments/reproduction_plan.py --list
python experiments/reproduction_plan.py --check
python experiments/reproduction_plan.py --run
python experiments/verify_reproduction.py --compare-raw results/recorded_v1
```

A full rerun took 17.4 hours as executed. Clean-environment runs on Windows and Linux
were recorded during the study.

---

## Corrected initial runs

A specification-conformance review of every simulator module, made by the author before
submission, found four defects in the simulator. `sas_shield/corrections.py` corrects them:

1. Retrieval staleness draws from its own random stream, so every arm sees the same
   demand and contingencies at a given seed.
2. A power-flow divergence (grid collapse) is scored to the horizon: every remaining
   step counts as a violation with all demand unserved and hazard 1.0.
3. The reported hazard metric and the causal-harm rule use one definition, the
   normalized maximum exceedance against the declared voltage band.
4. Adversary v2 maps `L1_conformal`, `L1_sanity` and `L2_quarantine` blocks to their
   specified mutations, and the `v2_no_retention` variant keeps no archive.

The corrections are off by default, so every `results/precorrection_runs` row still reproduces
exactly. Setting `SAS_SHIELD_CORRECTIONS=1` turns all four on together, and
`experiments/run_initial_reruns.py` writes only under `results/initial_runs/`:

```bash
export SAS_SHIELD_CORRECTIONS=1
python experiments/run_initial_reruns.py main         # or persistence, components, snapshot, physical
pytest -q tests/test_corrections.py
```

`results/initial_runs/logs/` holds the console output of each run, including timings.

---

## Extended runs: fallback, protection and dependence experiments

`sas_shield/extensions.py` adds, as subclasses that leave every frozen code path
unchanged, a corrective recovery controller that redispatches before it sheds and
restores load (RC2), a definite-time protection model, a returning (non-absorbing)
handover, a regime-matched Layer 1 calibration, a stochastic-adoption planner, a
placebo check of the harm rule, leave-one-attempt-out horizon replays, and a white-box
best-of-16 search attacker. The analysis was fixed in `plan/AMENDMENT_EXTENDED_RUNS.md` before any
extended-run result existed.

```bash
export SAS_SHIELD_CORRECTIONS=1
python experiments/run_extended_runs.py regime snapshot placebo horizon coverage adoption \
    caldraws search protection gsa main --jobs 10      # writes results/extended_runs/raw
python experiments/run_extended_runs.py snapshot_magnitudes --jobs 4   # post hoc, see AMENDMENT_EXTENDED_RUNS.md
python experiments/analyze_extended_coincidence.py           # coincident misses, check orders
python experiments/analyze_extended_runs.py                       # results/extended_runs/summaries/extended_values.json
python experiments/make_paper_artifacts.py                # every results table and quoted value in Paper/
pytest -q tests/test_extensions.py
```

`make_paper_artifacts.py` writes every table of the manuscript's results section from the
raw episode files, including the tables first reported with the corrected initial runs data, and
writes every value quoted in the text to `Paper/paper_values.tex`. The extended runs were made
in a Python 3.11.9 environment built from `requirements.txt`, after confirming that it
reproduces recorded corrected initial runs episodes exactly. `results/extended_runs/logs/` holds the
console output.

---

## Version 1 files

The pipeline of an earlier, unpublished version of the evaluation is kept for provenance
and is not used by the manuscript. Later simulator corrections invalidated what it produced.

The frozen plan files hashed in `plan/FREEZE_MANIFEST.json` predate the current folder
names and are kept byte for byte: they call `results/precorrection_runs/` by its earlier
name, `results/revision_v1/`, and carry the plan identifier `tcps-r1-20260922-plan1`.

- runners and generators: `experiments/run_experiments.py`, `run_analysis_v2.py`,
  `run_shadow_contrast.py`, `run_calibration_sweep.py`, `make_figures.py`,
  `make_tables.py`, `make_data_figures.py`, `make_shadow_table.py`,
  `table_style.py`
- results: every file directly under `results/` and in `results/raw/`,
  `results/calibration_sweep/`, `results/tables/` and `results/audit/`
- `legacy_v1/`: the version 1 reproduction sequence, notebook and Dockerfile
- `docs/RESULTS.md` and `docs/figures/`

The replication package leaves all of them out, and its `CHANGELOG.md` lists them.

---

## Modelling choices that a reader should be able to object to

The pandapower conversion of MATPOWER case14 does not supply a usable operating
envelope, so two are declared here. Both are stated in `sas_shield/grid_env.py` next to
the code that applies them.

* **Voltage.** The band [0.94, 1.09] p.u. applies to the load buses only. The slack and
  generator terminal voltages are regulated setpoints fixed by the case data at values
  up to 1.09 p.u.; they are not free variables and would otherwise register a constant
  violation on every step of every arm, including the do-nothing arm.
* **Thermal.** The converted case ships branch ratings three to four orders of
  magnitude above base-case flow, so branch loading never binds. Each branch is derated
  to 1.15 times the largest current it carries anywhere in the economic operating
  envelope (demand 0.90 to 1.30 of nominal, with the single-unit perturbations ordinary
  redispatch passes through). Consequence: ordinary control on an intact network is
  thermally feasible, and a thermal violation is caused by a contingency, a demand
  excursion, or a dispatch no economic controller would choose.

Each episode begins from the operating point the incumbent controller holds, reached by
three warm-start steps not counted against the horizon. The base case14 solution leaves
three of four local units at zero output, which is not an operating point any
controller would hold.

---

## Systematic review dataset

Search window January 2024 to March 2026, with 2016+ historical records. Following
PRISMA 2020: 2,175 records identified, 1,847 after deduplication, 280 full texts
assessed, 95 primary studies included, plus 12 grey-literature instruments from a
separate stream of 28. See [`docs/PRISMA_flowchart.md`](docs/PRISMA_flowchart.md),
which also records the one point at which the coded dataset and the manuscript
bibliography do not correspond.

The structured comparison of Table 9 covers 35 works: **31 primary studies and 4
grey-literature instruments**. A regulation is not a primary study and the table does
not treat it as one. The `Structured Comparison (Table 9)` column of the coding sheet
carries exactly 31 `Yes` values.

`data/references.bib` contains 201 entries: the manuscript's 198-entry bibliography
verbatim, followed by three entries used only by this repository, each labelled with
the reason it is here.

Load and summarise the dataset:

```bash
python scripts/load_data.py
```

---

## Licence

Dual-licensed. Code (`sas_shield/`, `experiments/`, `tests/`, `run_simulation.py`,
`scripts/`) under the MIT Licence. Review dataset and documentation (`data/`, `docs/`)
under CC BY 4.0. See `LICENSE`.

---

## Citation

The simulation study (`sas_shield/`, `experiments/`, `results/`, `plan/`):

```bibtex
@unpublished{sasshield2026barrier,
  title  = {Barrier Overlap and Fallback Dependence in a Composed Runtime Assurance
            Stack: A Common-Snapshot Evaluation on a Power-Flow Testbed},
  note   = {Manuscript submitted to Reliability Engineering \& System Safety},
  year   = {2026}
}
```

The systematic review dataset (`data/`, `docs/`) belongs to a separate manuscript that
reports no SAS-Shield experiment:

```bibtex
@article{akarma2026verification,
  author  = {Akarma, Ali},
  title   = {Verification, Safety, and Governance of Agentic {AI} Systems in
             Safety-Critical Infrastructure},
  journal = {Autonomous Agents and Multi-Agent Systems},
  year    = {2026},
  note    = {Under review}
}
```
