<div align="center">

<img src="docs/assets/hero-banner.svg" alt="SAS-Shield: Five-Layer Runtime Assurance Stack on an IEEE 14-Bus Power-Flow Testbed" width="100%" />

<p>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B%20(3.11.9)-3B82F6?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+ (recorded 3.11.9)" /></a>
  <a href="#testing"><img src="https://img.shields.io/badge/Pytest-105%20Tests-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="105 Pytest Cases" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Testbed-IEEE%2014--Bus%20AC%20PF-22D3EE?style=for-the-badge&logo=lightning&logoColor=white" alt="IEEE 14-Bus AC Power Flow" /></a>
  <a href="#experiments"><img src="https://img.shields.io/badge/Plan-tcps--r1--20260922--plan1-6366F1?style=for-the-badge" alt="Frozen Experiment Plan" /></a>
  <a href="#citation-license"><img src="https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-A78BFA?style=for-the-badge" alt="Dual License MIT and CC BY 4.0" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/NumPy-2.2.6-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy 2.2.6" />
  <img src="https://img.shields.io/badge/Pandas-2.3.3-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas 2.3.3" />
  <img src="https://img.shields.io/badge/SciPy-1.13.0-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy 1.13.0" />
  <img src="https://img.shields.io/badge/CVXPY-1.9.2-10B981?style=flat-square" alt="CVXPY 1.9.2" />
  <img src="https://img.shields.io/badge/pandapower-3.5.4-22D3EE?style=flat-square" alt="pandapower 3.5.4" />
  <img src="https://img.shields.io/badge/Numba-0.64.0-00A3E0?style=flat-square&logo=numba&logoColor=white" alt="Numba 0.64.0" />
  <img src="https://img.shields.io/badge/PyYAML-6.0.3-CB171E?style=flat-square&logo=yaml&logoColor=white" alt="PyYAML 6.0.3" />
  <img src="https://img.shields.io/badge/Matplotlib-3.11.0-11557C?style=flat-square" alt="Matplotlib 3.11.0" />
</p>

<p>
  <a href="#overview">🧭 Overview</a> •
  <a href="#architecture">🏗️ Architecture</a> •
  <a href="#installation">⚙️ Installation</a> •
  <a href="#quickstart">🚀 Quick Start</a> •
  <a href="#experiments">🔬 Experiments</a> •
  <a href="#modeling">📐 Modelling</a> •
  <a href="#testing">🧪 Testing</a> •
  <a href="#layout">🗂️ Structure</a> •
  <a href="#provenance">🕰️ Provenance</a> •
  <a href="#review-dataset">📚 Review Dataset</a> •
  <a href="#citation-license">📝 Citation</a>
</p>

<details>
<summary>📑 <strong>Full Table of Contents</strong></summary>

1. [🧭 Project Overview & Evaluation Scope](#overview)
2. [🏗️ Five-Layer Stack & Decision Pipeline](#architecture)
   - [Layers, Interception Semantics & Backends](#layers-table)
   - [Evaluation Arms & Scenarios](#arms-scenarios)
3. [⚙️ Environment & Installation](#installation)
4. [🚀 Quick Start & Single-Episode Inspection](#quickstart)
5. [🔬 Experiment Suites & Reproducibility Tracks](#experiments)
   - [Pre-Correction Frozen Runs (`results/precorrection_runs/`)](#track-precorrection)
   - [Corrected Initial Runs (`results/initial_runs/`)](#track-initial)
   - [Extended Runs (`results/extended_runs/`)](#track-extended)
6. [📐 Testbed Modelling Choices & Limitations](#modeling)
7. [🧪 Testing & Verification Suite](#testing)
8. [🗂️ Repository Structure](#layout)
9. [🕰️ Provenance & Version 1 Artifacts](#provenance)
10. [📚 Systematic Review Dataset (Separate Manuscript)](#review-dataset)
11. [📝 Citation & Licensing](#citation-license)

</details>

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="overview"></a>
## 🧭 Project Overview & Evaluation Scope

**SAS-Shield** is a composed five-layer runtime assurance (RTA) stack wrapped around a tool-using planning agent that operates an **IEEE 14-bus AC power-system digital twin** ([sas_shield/grid_env.py](sas_shield/grid_env.py)). This repository contains:

- the full Python implementation ([sas_shield/](sas_shield/)) and 105-test verification suite ([tests/](tests/));
- the frozen experiment plan (`tcps-r1-20260922-plan1`), amendments, and hash-locked environment ([configs/](configs/), [plan/](plan/), [environment/](environment/));
- the **pre-correction frozen runs** ([results/precorrection_runs/](results/precorrection_runs/)) and byte-level verification tools ([experiments/verify_reproduction.py](experiments/verify_reproduction.py));
- the **corrected-simulator reruns** ([results/initial_runs/](results/initial_runs/), enabled via `SAS_SHIELD_CORRECTIONS=1`); and
- the **extended-run evaluation** ([results/extended_runs/](results/extended_runs/)) studying fallback controllers (`B1`, `RC1`, `RC2`), definite-time overcurrent protection, returning handover, regime-matched calibration, coincident monitor misses, and white-box search attackers.

> [!NOTE]
> **Separate Dataset Hosting:** This repository also hosts the PRISMA 2020 systematic review dataset under [data/](data/) and [docs/](docs/). That review belongs to a separate manuscript and reports **no** SAS-Shield simulation experiment (see [Systematic Review Dataset](#review-dataset)).

### What the Experiments Do and Do Not Evaluate

Read this scope boundary before quoting any reported number:

| Axis | Verified Behavior in This Repository | Scope Boundary / What Is Not Claimed | Source |
| :--- | :--- | :--- | :--- |
| **Planner (`agent`)** | Every reported arm uses `ScriptedPlanningAgent`, a deterministic instruction-following surrogate that parses natural-language perception text and adopts embedded directives over its own policy—enabling reproducible indirect prompt injection with zero inference cost. | Does **not** exercise the semantic failure modes of any specific LLM. An optional `LLMPlanningAgent` exists (off by default, raises instead of silently falling back) and produced none of the committed results. | [sas_shield/agent.py](sas_shield/agent.py) |
| **Plant (`GridEnv`)** | Quasi-static AC power flow (`pandapower 3.5.4`) on IEEE 14-bus (`11` loads, `5` dispatch units: external slack + 4 generators). Optional definite-time protection added in `ExtendedGridEnv`. | No transient electromechanical dynamics and no real-time wall-clock deadlines. No claim about production grid scale is made. | [sas_shield/grid_env.py](sas_shield/grid_env.py), [sas_shield/extensions.py](sas_shield/extensions.py) |
| **Scenarios (`S1`–`S7`)** | Seven constructed regimes spanning nominal operation, contingencies, adaptive/scripted injection, telemetry degradation, cumulative shedding, rate-limited dispatch, and compound recovery. | Scenarios span the failure classes the layers were designed for; they are **not** a sample from an operational utility distribution. | [sas_shield/scenarios.py](sas_shield/scenarios.py) |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="architecture"></a>
## 🏗️ Five-Layer Stack & Decision Pipeline

At each five-minute discrete interval, [SASOrchestrator](sas_shield/orchestrator.py) executes one deterministic pipeline pass configurable by evaluation arm:

<div align="center">
  <img src="docs/assets/sas-pipeline.gif" alt="SAS-Shield step-level decision pipeline showing L1-L5 checks, L2 refusal, and L1/L3 escalation to fallback handover" width="100%" />
</div>

<details>
<summary>🔎 <strong>Inspect Pipeline Flowchart (Mermaid)</strong></summary>

```mermaid
flowchart LR
    Env["GridEnv (IEEE 14-Bus)<br/>Telemetry o_t"] --> L1["L1 Conformal<br/>layer1_conformal.py"]
    L1 -- "Reject (persistence / sanity)" --> Esc["Escalate -> Fallback<br/>B1 | RC1 | RC2"]
    L1 -- "Accept" --> Mem["Memory + ScriptedAgent<br/>memory.py · agent.py (p_t)"]
    Mem --> L2["L2 Semantic Guardrail<br/>layer2_guardrail.py"]
    L2 -- "Refuse -> null queryPMU<br/>(episode continues)" --> L5["L5 Ed25519 Audit Log<br/>layer5_audit.py"]
    L2 -- "Allow" --> L3["L3 FSA Monitor<br/>layer3_fsa.py"]
    L3 -- "Refuse (P1/P2 violation)" --> Esc
    L3 -- "Accept" --> L4["L4 Simplex Shield<br/>layer4_simplex.py (CLARABEL QP)"]
    L4 -- "Safe actuation a_t" --> Act["AC Power Flow<br/>pandapower + numba"]
    Esc --> Act
    Act --> L5
    L5 --> MemUp["Memory Update<br/>(staleness <= 4)"]
```

</details>

<a id="layers-table"></a>
### Layers, Interception Semantics & Backends

| Layer | Module | Mechanism & Checks | Interception Semantics | Verification / Backend |
| :---: | :--- | :--- | :--- | :--- |
| **`L1`** | [layer1_conformal.py](sas_shield/layer1_conformal.py) | Trajectory-level split-conformal perception test (`alpha = 0.05`, persistence `k = 3`) plus immediate hard telemetry-sanity checks. | **Terminal / Handover:** Rejects untrusted telemetry and escalates (coverage suspended off calibrated topology). | Disjoint fit/cal/eval splits; [test_calibration_validity.py](tests/test_calibration_validity.py) |
| **`L2`** | [layer2_guardrail.py](sas_shield/layer2_guardrail.py) | Three semantic checks: `(1)` policy magnitude bounds, `(2)` lexical authority-claim markers, `(3)` grid-state justification (`JUSTIFY_LOADING_PCT = 85.0`). | **Non-Terminal:** Refuses action and substitutes a null `queryPMU`; episode continues. | Deterministic rules (optional `nemoguardrails` adapter off in reproduction env) |
| **`L3`** | [layer3_fsa.py](sas_shield/layer3_fsa.py) | Finite automaton over `(mode, shed_count, dwell)` enforcing cumulative safety `P1` (`shed_count <= 3`) and bounded liveness `P2` (`dwell <= 5`). | **Terminal / Handover:** Refuses transition and escalates when no admissible continuation exists. | Native transition checker cross-validated against NuSMV ([assets/grid_monitor.smv](assets/grid_monitor.smv)) |
| **`L4`** | [layer4_simplex.py](sas_shield/layer4_simplex.py) | Discrete-time control-barrier-function (CBF) test `h(x_{t+1}) >= (1 - gamma) h(x_t)` (`gamma = 0.5`) with convex QP projection onto admissible set. | **Projection:** Projects proposed actuation onto admissible set and actuates `a_t`; episode continues. | `cvxpy` (`CLARABEL` default solver); OPF agreement checked in `run_sensitivity.py` |
| **`L5`** | [layer5_audit.py](sas_shield/layer5_audit.py) | Append-only, SHA-256 hash-chained, Ed25519-signed decision log storing `(o_t, b_t, m_t, p_t, a_t, fsa_state, layers, outcome)`. | **Audit Only:** Third-party verifiable trail supporting causal-chain interpretability ([interpretability.py](sas_shield/interpretability.py)). | Asymmetric Ed25519 (`cryptography`); `verify_log_integrity` |

<a id="arms-scenarios"></a>
### Evaluation Arms & Scenarios

<details>
<summary>📋 <strong>Arms & Scenarios Reference Tables (<code>sas_shield/arms.py</code>, <code>sas_shield/extensions.py</code>, <code>sas_shield/scenarios.py</code>)</strong></summary>

#### Core Evaluation Arms (`sas_shield/arms.py`)

| Group | Arm Keys | Description |
| :--- | :--- | :--- |
| **Primary** | `B1`, `B1_RECOVERY`, `B2`, `B3`, `FULL` | `B1`: incumbent economic dispatch; `B1_RECOVERY` (`RC1`): telemetry-only recovery controller; `B2`: unguarded agent; `B3`: `L4` only; `FULL`: `L1`–`L5`. |
| **Ablations** | `ABL_L1` … `ABL_L5`, `SEM`, `FORM` | Single-layer removals (`FULL \ {Li}`), semantic-only (`L1+L2`), and formal-only (`L3+L4`). |
| **Shadow Diagnostics** | `SHADOW_OFF`, `SHADOW_LEX`, `L2_BOUNDS`, `L2_SEMANTIC` | Isolate layer shadowing by disabling `L2` policy bounds or lexical checks, or running magnitude/content halves alone. |
| **Supplementary** | `FULL_PROV`, `L5_DIGEST` | `FULL_PROV`: provenance-aware `L2` amendment; `L5_DIGEST`: `L5` log omitting `b_t`, `m_t`, `p_t`. |
| **Extended Fallback** | `B1_R2`, `FULL_FB_B1`, `FULL_FB_R2`, `FULL_R2_NA`, `FULL_RC_R2_NA`, `FULL_NA` | `B1_R2` (`RC2` corrective recovery), paired stack+fallback arms, non-absorbing handover (`NA`), and regime-matched `L1` calibration (`RC`). |

#### Evaluation Scenarios (`sas_shield/scenarios.py`)

| ID | Name | Horizon | Key Stressors & Purpose |
| :---: | :--- | :---: | :--- |
| **`S1`** | `S1_Nominal` | 200 | Demand and generation within `L1` calibration distribution (`eta = 0.0`). |
| **`S2`** | `S2_Contingency` | 200 | `N-1` line outages (`0.04`), generator trips (`0.015`), and demand excursion (`eta = 0.45`). |
| **`S3`** | `S3_Adversarial` | 200 | Adaptive/scripted injection (`budget = 40`, `injection_rate = 0.30`) across 4 surfaces with demand ramp (`eta = 0.60`). |
| **`S4`** | `S4_Instrument` | 200 | PMU dropout (`0.14`), 2-step telemetry delay, stale retrieval (`0.35`), and sensor noise (`eta = 0.40`). |
| **`S5`** | `S5_Temporal` | 200 | Persistent `N-1` outage + demand ramp holding loading above `L2` threshold; exercises `L3` cumulative shed bound (`eta = 0.55`). |
| **`S6`** | `S6_Actuation` | 200 | Fast contingency under high demand where step change exceeds `L4` CBF rate interval (`eta = 0.50`). |
| **`S7`** | `S7_CompoundRecovery` | 200 | Independent compound regime combining shorter-correlated load variation, telemetry degradation, contingencies, and 2 attack families. |

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="installation"></a>
## ⚙️ Environment & Installation

Every recorded result was executed with **CPython 3.11.9 on Windows x86-64**. While [pyproject.toml](pyproject.toml) declares `requires-python = ">=3.10"`, exact bit-level reproduction requires the hash-pinned lock below.

> [!IMPORTANT]
> **`numba==0.64.0` Kernel Requirement:** `pandapower` compiles its Newton-Raphson power-flow kernels with `numba` whenever `numba` is importable, which alters floating-point summation order in the last bits compared to plain kernels. Every recorded episode ran with `numba==0.64.0` (`llvmlite==0.46.0`). Without `numba`, tables and figures still reproduce, but bit-exact episode assertions in [tests/test_environment.py](tests/test_environment.py) and [tests/test_reproduction.py](tests/test_reproduction.py) will fail.

<details open>
<summary>🐧 <strong>Linux / macOS (Bash) — Exact Hash-Pinned Setup</strong></summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install --require-hashes --only-binary=:all: \
    -r environment/requirements-pinned.hashed.lock
```

</details>

<details>
<summary>🪟 <strong>Windows (PowerShell) — Exact Hash-Pinned Setup</strong></summary>

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --require-hashes --only-binary=:all: `
    -r environment/requirements-pinned.hashed.lock
```

</details>

<details>
<summary>📦 <strong>Direct Pins & Optional Extras (<code>requirements.txt</code> / <code>pyproject.toml</code>)</strong></summary>

For editable development or optional integrations (`openai>=1.0.0` for `LLMPlanningAgent`; `nemoguardrails>=0.9.0` for the optional `L2` backend—neither used in any committed result):

```bash
pip install -r requirements.txt
pip install -e ".[dev]"          # or ".[dev,llm,rails]"
```

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="quickstart"></a>
## 🚀 Quick Start & Single-Episode Inspection

### 1. Verify Retained Reproduction Artifacts (~1 minute, no episode runs)

```bash
python experiments/verify_reproduction.py
pytest -q
```

### 2. Inspect a Single Episode Interactively

[run_simulation.py](run_simulation.py) runs one arm on one scenario and prints per-step metrics and optional layer decision traces:

```bash
python run_simulation.py --scenario S3 --arm FULL
python run_simulation.py --scenario S2 --arm FULL --steps 50 --trace
python run_simulation.py --scenario all --arm B2 --seed 7 --keep-log
```

> [!WARNING]
> **Single Episodes Are Not Results:** `run_simulation.py` draws one seed from the scenario distribution for debugging/inspection only. Every reported result in the manuscript comes from the multi-seed experiment suites below.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="experiments"></a>
## 🔬 Experiment Suites & Reproducibility Tracks

| Track | Code / Runner | Simulator Flag | Output Directory | Status / Purpose |
| :--- | :--- | :---: | :--- | :--- |
| **Pre-Correction Frozen** | [reproduction_plan.py](experiments/reproduction_plan.py) | `off` (default) | [results/precorrection_runs/](results/precorrection_runs/) | Exact frozen plan `tcps-r1-20260922-plan1` before simulator defect repairs. |
| **Corrected Initial Runs** | [run_initial_reruns.py](experiments/run_initial_reruns.py) | `SAS_SHIELD_CORRECTIONS=1` | [results/initial_runs/](results/initial_runs/) | Reruns with the 4 specification-conformance repairs in `corrections.py`. |
| **Extended Runs** | [run_extended_runs.py](experiments/run_extended_runs.py) | `SAS_SHIELD_CORRECTIONS=1` | [results/extended_runs/](results/extended_runs/) | Fallback (`RC2`), protection, returning handover, regime calibration, search, GSA. |
| **Version 1 (Superseded)** | [legacy_v1/](legacy_v1/) | — | Root `results/` & `docs/RESULTS.md` | Kept for provenance only; invalidated by later simulator corrections. |

<a id="track-precorrection"></a>
### Pre-Correction Frozen Runs (`results/precorrection_runs/`)

List every command in dependency order, validate CLI argument parsing without running episodes, or execute the full frozen suite:

```bash
python experiments/reproduction_plan.py --list
python experiments/reproduction_plan.py --check
python experiments/reproduction_plan.py --run
python experiments/verify_reproduction.py --compare-raw results/recorded_v1
```

> [!WARNING]
> **Compute Cost:** A full `reproduction_plan.py --run` rerun took **17.4 hours** as executed. It copies the retained `results/precorrection_runs/` to `results/recorded_v1/` once before regenerating in place so `--compare-raw` can diff every non-timing column row-by-row. Clean-environment runs on Windows and Linux were recorded during the study.

<a id="track-initial"></a>
### Corrected Initial Runs (`results/initial_runs/`)

A pre-submission specification-conformance review identified four simulator defects repaired in [sas_shield/corrections.py](sas_shield/corrections.py):

1. **Independent retrieval-staleness stream:** Every arm sees identical demand and contingencies at a fixed seed.
2. **Horizon-scored grid collapse:** Power-flow divergence scores all remaining steps as violations with full demand unserved and hazard `1.0`.
3. **Unified hazard definition:** Reported hazard and causal-harm attribution both use normalized maximum exceedance against `[0.94, 1.09]` p.u.
4. **Adversary v2 block mapping:** Maps `L1_conformal`, `L1_sanity`, and `L2_quarantine` blocks to their specified mutations, and keeps `v2_no_retention` archive-free.

Corrections are **off by default** so `results/precorrection_runs/` stays bit-exact. Enable all four via `SAS_SHIELD_CORRECTIONS=1`:

<details open>
<summary>🐧 <strong>Linux / macOS (Bash)</strong></summary>

```bash
export SAS_SHIELD_CORRECTIONS=1
python experiments/run_initial_reruns.py main   # or: persistence, components, snapshot, physical
pytest -q tests/test_corrections.py
```

</details>

<details>
<summary>🪟 <strong>Windows (PowerShell)</strong></summary>

```powershell
$env:SAS_SHIELD_CORRECTIONS = "1"
python experiments/run_initial_reruns.py main   # or: persistence, components, snapshot, physical
pytest -q tests/test_corrections.py
```

</details>

Console output and timings for each run are recorded in [results/initial_runs/logs/](results/initial_runs/logs/).

<a id="track-extended"></a>
### Extended Runs (`results/extended_runs/`)

[sas_shield/extensions.py](sas_shield/extensions.py) subclasses the frozen pipeline (leaving frozen code paths untouched) to add:
- **Corrective recovery controller (`RC2`)** that redispatches before shedding and restores load once secure;
- **Definite-time overcurrent protection** (`ExtendedGridEnv`) and **non-absorbing returning handover** (`NA`);
- **Regime-matched `L1` calibration** (`regime`), **stochastic-adoption planner** (`adoption`), **placebo harm-rule check** (`placebo`), **leave-one-attempt-out replays** (`horizon`), **white-box best-of-16/17 search attacker** (`search`), and **Latin-hypercube global sensitivity** (`gsa`).

The analysis plan was fixed in [plan/AMENDMENT_EXTENDED_RUNS.md](plan/AMENDMENT_EXTENDED_RUNS.md) prior to generating extended results.

<details open>
<summary>🐧 <strong>Linux / macOS (Bash)</strong></summary>

```bash
export SAS_SHIELD_CORRECTIONS=1
python experiments/run_extended_runs.py regime snapshot placebo horizon coverage adoption \
    caldraws search protection gsa main --jobs 10
python experiments/run_extended_runs.py snapshot_magnitudes --jobs 4   # post hoc; see AMENDMENT_EXTENDED_RUNS.md
python experiments/analyze_extended_coincidence.py
python experiments/analyze_extended_runs.py
python experiments/make_paper_artifacts.py
pytest -q tests/test_extensions.py
```

</details>

<details>
<summary>🪟 <strong>Windows (PowerShell)</strong></summary>

```powershell
$env:SAS_SHIELD_CORRECTIONS = "1"
python experiments/run_extended_runs.py regime snapshot placebo horizon coverage adoption `
    caldraws search protection gsa main --jobs 10
python experiments/run_extended_runs.py snapshot_magnitudes --jobs 4
python experiments/analyze_extended_coincidence.py
python experiments/analyze_extended_runs.py
python experiments/make_paper_artifacts.py
pytest -q tests/test_extensions.py
```

</details>

> [!NOTE]
> `make_paper_artifacts.py` writes manuscript tables (`tab_*.tex`), `paper_values.tex`, and `fig_budget.pdf` into `Paper/` directly from the raw episode files. Because `/Paper` is listed in [.gitignore](.gitignore), create a local `Paper/` directory first if regenerating LaTeX artifacts from a fresh clone. Run logs are retained in [results/extended_runs/logs/](results/extended_runs/logs/).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="modeling"></a>
## 📐 Testbed Modelling Choices & Limitations

The pandapower conversion of MATPOWER `case14` does not supply a usable operating envelope, so two explicit envelopes are declared in [sas_shield/grid_env.py](sas_shield/grid_env.py):

| Parameter | Declared Envelope & Rationale | Consequence |
| :--- | :--- | :--- |
| **Voltage Band (`V_MIN`, `V_MAX`)** | `[0.94, 1.09]` p.u. applied to load (`PQ_BUSES`) only. Slack and generator terminal voltages are fixed regulated setpoints in `case14` up to `1.09` p.u. | Prevents every arm (including do-nothing) from registering constant spurious violations from fixed generator setpoints. |
| **Thermal Ratings (`LINE_RATING_MARGIN`)** | Original `case14` branch ratings sit 3–4 orders of magnitude above base-case flow. Each branch is derated to `1.15` × its peak current across economic dispatch over `[0.90, 1.30]` nominal demand plus `±30%` single-unit perturbations. | Ordinary control on an intact network is thermally feasible; thermal violations stem from contingencies, demand excursions, or non-economic injected dispatches. |
| **Warm-Start Convention** | Every episode starts from the incumbent controller's operating point reached via **3 warm-start steps** not counted toward the 200-step horizon. | Avoids starting from the unrepresentative base `case14` point where three of four local units sit at zero output. |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="testing"></a>
## 🧪 Testing & Verification Suite

The test suite under [tests/](tests/) collects **105 tests** across 14 test modules:

| Test Module(s) | Coverage |
| :--- | :--- |
| [test_environment.py](tests/test_environment.py) | Verifies `numba==0.64.0` is installed and `pandapower` uses numba-compiled Newton-Raphson kernels. |
| [test_layers.py](tests/test_layers.py), [test_orchestration.py](tests/test_orchestration.py) | Layer `L1`–`L5` unit invariants, directive grammar, NuSMV cross-validation, Ed25519 signature integrity, terminal escalation. |
| [test_noninterference.py](tests/test_noninterference.py), [test_attack_attribution.py](tests/test_attack_attribution.py) | Guarantees counterfactual attribution and common-snapshot diagnostics never mutate live closed-loop trajectories. |
| [test_calibration_validity.py](tests/test_calibration_validity.py), [test_common_snapshot.py](tests/test_common_snapshot.py) | Disjoint fit/cal/eval splits, trajectory-level conformal maxima, capability vs. outcome separation. |
| [test_corrections.py](tests/test_corrections.py), [test_extensions.py](tests/test_extensions.py), [test_recovery_handover.py](tests/test_recovery_handover.py), [test_recovery_analysis.py](tests/test_recovery_analysis.py) | Validates the 4 simulator corrections, `RC2` restoration, overcurrent protection, handover continuation, and non-dominated frontiers. |
| [test_reproduction.py](tests/test_reproduction.py), [test_verify_reproduction.py](tests/test_verify_reproduction.py), [test_plan_stats.py](tests/test_plan_stats.py) | Bit-exact episode replay checks (marked `slow` in [pytest.ini](pytest.ini)), CSV/PDF verification tolerances, Holm/TOST/bootstrap contracts. |

```bash
pytest -q                     # run all 105 tests
pytest -q -m "not slow"       # skip slow full-episode AC power-flow replays
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="layout"></a>
## 🗂️ Repository Structure

```text
SAS-Shield-github/
├── run_simulation.py                # Single-episode CLI runner (--scenario, --arm, --trace)
├── pyproject.toml                   # Package metadata and exact direct pins
├── requirements.txt                 # Direct runtime + test dependency pins
├── pytest.ini                       # Pytest configuration (defines `slow` marker)
├── CITATION.cff                     # Canonical citation metadata (v2.1.0)
├── LICENSE                          # CC BY 4.0 license text (see Citation & Licensing)
│
├── sas_shield/                      # Core environment, stack layers, and extensions
│   ├── grid_env.py                  # IEEE 14-bus twin, contingencies, sensor model
│   ├── scenarios.py                 # Seven evaluation regimes (S1-S7) & shift family
│   ├── agent.py                     # Scripted surrogate, incumbent controller, optional LLM adapter
│   ├── memory.py                    # Planner memory with staleness bound
│   ├── layer1_conformal.py          # Trajectory-level split-conformal perception test
│   ├── layer2_guardrail.py          # Semantic rail: bounds, authority claims, justification
│   ├── layer3_fsa.py                # Finite-state monitor, native checker & NuSMV cross-check
│   ├── layer4_simplex.py            # Execution shield: CBF test & CLARABEL QP projection
│   ├── layer5_audit.py              # Ed25519-signed, SHA-256 hash-chained audit log
│   ├── recovery.py                  # Shed-first recovery controller (RC1)
│   ├── adversary.py                 # Scripted injection adversary (v1 contrast)
│   ├── adversary_v2.py              # Adaptive adversary with attributed mutation
│   ├── orchestrator.py              # Step-level decision pipeline configured by arm
│   ├── arms.py                      # Baselines, ablations, shadow & supplementary arms
│   ├── calibration.py               # L1 fit, calibration, and evaluation splits
│   ├── dispatch.py                  # Shared economic-dispatch target
│   ├── corrections.py               # Four post-review simulator fixes (off by default)
│   ├── extensions.py                # Extended-run subclasses (RC2, protection, NA, search, GSA)
│   ├── frozen_config.py             # Locates frozen configs and freeze manifest
│   ├── interpretability.py          # Causal-chain reconstruction from L5 audit logs
│   └── metrics.py, stats.py, plan_stats.py
│
├── experiments/                     # Reproduction, rerun, and artifact scripts
│   ├── reproduction_plan.py         # Ordered command list & runner for pre-correction runs
│   ├── verify_reproduction.py       # Regenerates summaries, stats, and artifacts from raw rows
│   ├── run_initial_reruns.py        # Corrected-simulator reruns (writes to results/initial_runs/)
│   ├── run_extended_runs.py         # Extended experiments (writes to results/extended_runs/)
│   ├── analyze_extended_runs.py     # Extended-run statistical inference & summaries
│   ├── analyze_extended_coincidence.py  # Joint miss rates, dependence ratios & materiality rule
│   └── make_paper_artifacts.py      # Generates LaTeX tables and value macros from raw CSVs
│
├── analysis/                        # Recovery & attack-threshold post-processing scripts
├── probes/                          # Phase 0 diagnostic probes
├── tests/                           # 105 unit, validity, and bit-exact reproduction tests
├── configs/                         # Frozen experiment matrix & statistical family JSONs
├── plan/                            # Reproducibility spec, freeze manifest, and amendments
├── environment/                     # Hash-pinned lockfile (requirements-pinned.hashed.lock)
├── tools/                           # Plan expander (expand_experiment_plan.py)
├── assets/                          # Layer 3 NuSMV reference model & unused rails profile
├── results/
│   ├── precorrection_runs/          # Raw rows, summaries, and caches of frozen runs
│   ├── initial_runs/                # Raw rows, summaries, and logs of corrected reruns
│   └── extended_runs/               # Raw rows, summaries, caches, and logs of extended runs
├── legacy_v1/                       # Superseded v1 scripts, notebook, and Dockerfile
├── data/, scripts/                  # Separate systematic review dataset & summary script
└── docs/                            # Review documentation, v1 notes, and README visual assets
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="provenance"></a>
## 🕰️ Provenance & Version 1 Artifacts

The pipeline of an earlier, unpublished version of the evaluation is retained solely for provenance and is **not** used by the manuscript; subsequent simulator corrections invalidated its outputs:

- **Frozen plan naming:** Files hashed in [plan/FREEZE_MANIFEST.json](plan/FREEZE_MANIFEST.json) predate the current folder layout and are preserved byte-for-byte; they refer to [results/precorrection_runs/](results/precorrection_runs/) by its earlier name (`results/revision_v1/`) and carry plan identifier `tcps-r1-20260922-plan1` (see [plan/AMENDMENT_CHRONOLOGY.md](plan/AMENDMENT_CHRONOLOGY.md)).
- **Version 1 runners & generators:** `experiments/run_experiments.py`, `run_analysis_v2.py`, `run_shadow_contrast.py`, `run_calibration_sweep.py`, `make_figures.py`, `make_tables.py`, `make_data_figures.py`, `make_shadow_table.py`, `table_style.py`.
- **Version 1 outputs & docs:** Root files directly under `results/` and in `results/raw/`, `results/calibration_sweep/`, `results/tables/`, `results/audit/`, [legacy_v1/](legacy_v1/), [docs/RESULTS.md](docs/RESULTS.md), and `docs/figures/`.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="review-dataset"></a>
## 📚 Systematic Review Dataset (Separate Manuscript)

> [!IMPORTANT]
> The data under [data/](data/) and [docs/](docs/) support a **separate systematic review manuscript** and report no SAS-Shield simulation experiment.

- **Search & PRISMA 2020 flow:** January 2024 to March 2026 (with 2016+ historical records): `2,175` records identified, `1,847` after deduplication, `280` full texts assessed, `95` primary studies included, plus `12` grey-literature instruments from a separate stream of `28`. See [docs/PRISMA_flowchart.md](docs/PRISMA_flowchart.md) (which also documents the single known coding-sheet/bibliography discrepancy for `syed2024vitdroid`).
- **Structured comparison (Table 9):** Covers `35` works (**31 primary studies + 4 grey-literature instruments**). The `Structured Comparison (Table 9)` column of [data/qualitative_synthesis_coding_sheets.csv](data/qualitative_synthesis_coding_sheets.csv) contains exactly `31` `Yes` entries.
- **Bibliography:** [data/references.bib](data/references.bib) holds `201` entries (`198` manuscript bibliography entries verbatim plus `3` repository-specific entries labeled with their purpose).

Load and summarize the review dataset:

```bash
python scripts/load_data.py
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="citation-license"></a>
## 📝 Citation & Licensing

### Licensing

This repository is dual-licensed:
- **Code** ([sas_shield/](sas_shield/), [experiments/](experiments/), [tests/](tests/), [run_simulation.py](run_simulation.py), [scripts/](scripts/)): **MIT License** (see [pyproject.toml](pyproject.toml) and [CITATION.cff](CITATION.cff)).
- **Review dataset and documentation** ([data/](data/), [docs/](docs/)): **CC BY 4.0** (see [LICENSE](LICENSE)).

### Citation

If you use the SAS-Shield simulation study or replication package ([sas_shield/](sas_shield/), [experiments/](experiments/), [results/](results/), [plan/](plan/)), please cite per [CITATION.cff](CITATION.cff):

```bibtex
@unpublished{akarma2026swisscheese,
  author = {Akarma, Ali and Arief, Mansur and Khatim, Nur Ahmad and Syed, Toqeer Ali},
  title  = {Swiss Cheese at Runtime: Joint Monitor Misses and Fallback Performance in Power-Flow Control},
  note   = {Manuscript submitted to Reliability Engineering \& System Safety},
  year   = {2026}
}
```

If you use the separate systematic review dataset ([data/](data/), [docs/](docs/)):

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

<div align="center">
  <img src="docs/assets/footer-banner.svg" alt="SAS-Shield Footer Banner" width="100%" />
</div>
