# Phase 1 Reproducibility Specification

Revision: `tcps-r1-20260922-plan1`

## Frozen platform

- OS: Windows 10 build 26200, x86-64
- CPU: AMD Ryzen 5 5600H with Radeon Graphics
- RAM: 13.9 GiB
- Python: 3.11.9
- pdfTeX: 1.40.26, TeX Live 2024
- BibTeX: 0.99d, TeX Live 2024
- CVXPY: 1.9.2
- Available solvers: CLARABEL, SCS, SCIPY, HIGHS, OSQP
- Primary convex solver: OSQP 1.1.3 where supported, with solver name/status recorded per call

Direct pins are in `revision/environment/requirements-revision.in`. The exact installed transitive closure is in `revision/environment/requirements-revision.lock`. The lock is platform-specific. A clean-environment installation test is required before Phase 9.

## Configuration authorities

- Experiment matrix: `revision/configs/final_experiment_plan.json`
- Statistical families: `revision/configs/statistical_families.json`
- Prose plan: `revision/STATISTICAL_PLAN_FINAL.md`

## Plan validation and expansion

From the workspace root:

```powershell
$py = 'C:\Users\Ali Akarma\.pyenv\pyenv-win\versions\3.11.9\python.exe'
& $py revision\tools\expand_experiment_plan.py revision\configs\final_experiment_plan.json
& $py revision\tools\expand_experiment_plan.py revision\configs\final_experiment_plan.json --write-jobs revision\phase1\planned_jobs.jsonl
```

The first command validates the frozen matrix without writing results. The second materializes every configured execution job with a deterministic job ID and plan hash. The generated job file is not a scientific result.

## Final run command contract

Phase-specific runners will use this common interface before Phase 9:

```powershell
& $py experiments\sas-shield\experiments\run_revision_pipeline.py `
  --plan revision\configs\final_experiment_plan.json `
  --jobs revision\phase1\planned_jobs.jsonl `
  --result-root experiments\sas-shield\results\revision_v1 `
  --workers 11
```

The runner must refuse to start if the plan hash, statistics hash, environment-lock hash, or source hash differs from the frozen manifest. It must support resumable job IDs without deleting prior output.

## Output contract

All new output is rooted at `experiments/sas-shield/results/revision_v1`:

- `raw/`: one row per episode, attempt, common snapshot, calibration realization, audit validation, or timing sample as appropriate
- `summaries/`: generated JSON summaries
- `manifests/`: run, environment, configuration, source, command, and output hashes
- `logs/`: console and worker logs with secrets and personal absolute paths removed before packaging
- `audit/`: signed test-fixture logs plus expected terminal statements
- `tables/`: generated revision tables
- `figures/`: generated revision figures

No old result outside this root may be overwritten.

## Run metadata required per job

- revision and job ID
- complete command
- plan and statistics hashes
- source-tree hash
- environment-lock hash
- OS, CPU, RAM, Python, package, and solver versions
- start/end time and wall duration
- scenario, arm, seed, horizon, and all varied parameters
- RNG stream seeds and names
- convergence and failure status
- raw output hash

## Random seeds

- Main, attack, persistence, common-snapshot, and physical comparisons: 1000 through 1029
- CSDS: 5000 through 5029
- Timing: 8000 through 8009
- Calibration fit: 410000 through 410029
- Primary calibration: 420000 through 420079
- Calibration sensitivity: declared formula beginning at 430000
- Fixed calibration evaluation: 490000 through 490099
- Statistical bootstrap: 230922

Calibration seeds do not overlap evaluation or deployment seeds. Shared seeds within a comparison are intentional common random numbers.

## Clean reproduction gate

Before final experiments:

1. Create a new Python 3.11.9 virtual environment.
2. Install the platform lock.
3. Run all tests, including new validity tests.
4. Expand the plan and compare hashes with the frozen manifest.
5. Execute a one-seed smoke subset into a disposable directory.
6. Confirm no old result path changed.

The existing WSL-based `build/build.sh` does not currently select this environment. That defect must be corrected before the final reproduction guide is accepted.
