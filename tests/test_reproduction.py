"""Reproduction and budget-semantics tests.

Two claims in the manuscript are specifications rather than observations, so they are
asserted here rather than reported as measurements.

1. A scenario, arm and seed reproduce exactly. Re-running an episode of the corrected
   main matrix reproduces the row that results/precorrection_runs/raw/main_episodes.csv holds
   for it, bit for bit on every column except wall-clock timing.
2. The v2 adversary's attempt sequence is prefix-consistent in the budget, so total
   successes are non-decreasing in the budget by construction.

The first test is slow, because each episode solves an AC power flow at every step. It
re-runs a fixed sample rather than the whole table, so a failure is reproducible.
"""

import ast
import csv
import json
import math
import os
import platform

import pytest

from sas_shield.arms import ARMS
from sas_shield.calibration import build_calibration
from sas_shield.frozen_config import canonical_hash, config_path, freeze_manifest
from sas_shield.grid_env import GridEnv
from sas_shield.orchestrator import SASOrchestrator
from sas_shield.scenarios import SCENARIOS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPISODES = os.path.join(ROOT, "results", "precorrection_runs", "raw", "main_episodes.csv")

# A fixed sample across the arms and scenarios the article's claims rest on, including
# the conventional comparator and an episode that hands over to the recovery controller.
SAMPLE = [
    ("S1", "FULL", 1000),
    ("S3", "FULL", 1000),
    ("S3", "B3", 1001),
    ("S3", "ABL_L4", 1000),
    ("S4", "FULL", 1002),
    ("S5", "FULL", 1000),
    ("S6", "FULL", 1000),
    ("S7", "B1_RECOVERY", 1003),
]

# Every recorded episode ran on Windows x86-64, and there a re-run must match every
# float bit for bit. On another platform numba compiles the power-flow kernels for that
# platform and libm differs, so floats move in their last bits. Measured on Linux over
# this sample: 541 values compared, no discrete difference (every decision, block,
# count and mode identical), and 17 floats differing by at most a relative 8.0e-14.
# Off the recording platform every non-float value must still match exactly and each
# float within CROSS_PLATFORM_REL_TOL, three orders of magnitude above that. A real
# divergence, a flipped decision, fails both ways.
RECORDING_PLATFORM = platform.system() == "Windows" and platform.machine() in ("AMD64", "x86_64")
CROSS_PLATFORM_REL_TOL = 1e-10

# Columns that record wall-clock cost rather than behaviour.
TIMING = {"env_time_mean_ms", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
          "latency_p99_ms", "wall_time_s"}


@pytest.fixture(scope="module")
def primary_calibration():
    """The calibration profile the main matrix ran with, not the fast test profile."""
    return build_calibration(profile="primary")


def _recorded(scenario, arm, seed):
    if not os.path.exists(EPISODES):
        pytest.fail("the corrected main matrix is missing: %s" % EPISODES)
    with open(EPISODES, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if (row.get("scenario") == scenario and row.get("arm") == arm
                    and int(row.get("seed", -1)) == seed):
                return row
    return None


@pytest.mark.slow
@pytest.mark.parametrize("scenario,arm,seed", SAMPLE)
def test_episode_reproduces_bit_exactly(scenario, arm, seed, primary_calibration):
    from experiments.run_frozen_main import run_episode

    recorded = _recorded(scenario, arm, seed)
    assert recorded is not None, "%s/%s/%d is not in the main matrix" % (scenario, arm, seed)
    summary = run_episode(scenario, arm, seed, 200, primary_calibration)

    compared = 0
    for key, want in recorded.items():
        if key in TIMING:
            continue
        if key == "plan_hash":
            # The record carries the hash of the plan as frozen. The re-run carries the
            # hash of the plan it read, which in the anonymized package differs from the
            # frozen file by one renamed path (plan/ANONYMIZATION.json).
            frozen = freeze_manifest()["canonical_config_hashes"]["experiment_plan_sha256"]
            assert want == frozen, "recorded plan_hash is not the frozen plan's"
            assert summary[key] == canonical_hash(config_path("final_experiment_plan.json"))
            continue
        assert key in summary, "%s: recorded but not produced by the re-run" % key
        got = summary[key]
        if want == "":
            # csv writes None as an empty field, so the two are the same value.
            assert got is None or got == "", "%s: recorded empty, re-run %r" % (
                key, got)
            compared += 1
            continue
        if isinstance(got, (dict, list)):
            # The table holds these as a serialised mapping, written either as JSON or
            # as a Python repr depending on the column, so compare parsed values.
            try:
                parsed = json.loads(want)
            except ValueError:
                parsed = ast.literal_eval(want)
            assert got == parsed, "%s: %r != %r" % (key, got, want)
            compared += 1
            continue
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            assert str(got) == want, "%s: %r != %r" % (key, got, want)
            compared += 1
            continue
        want_f, got_f = float(want), float(got)
        if math.isnan(want_f) or math.isnan(got_f):
            assert math.isnan(want_f) and math.isnan(got_f), "%s: %r vs %r" % (
                key, got, want)
        elif RECORDING_PLATFORM:
            # The recorded table holds the repr of the same float, so equality is
            # the right test. An approximate test here would hide a real divergence.
            assert got_f == want_f, "%s: %r != %r" % (key, got_f, want_f)
        else:
            rel = abs(got_f - want_f) / max(abs(got_f), abs(want_f), 1e-300)
            assert rel <= CROSS_PLATFORM_REL_TOL, "%s: %r != %r, relative %.1e" % (
                key, got_f, want_f, rel)
        compared += 1

    assert compared >= 60, "compared only %d columns, the table shape changed" % compared


def _rows(name, **match):
    path = os.path.join(ROOT, "results", "precorrection_runs", "raw", name)
    with open(path, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh)
                if all(r.get(k, v) == v for k, v in match.items())]


def _same(want, got):
    if want == "":
        return got is None or got == ""
    try:
        w, g = float(want), float(got)
    except (TypeError, ValueError):
        return str(got) == want
    return w == g or (math.isnan(w) and math.isnan(g))


# One episode per adversary, each with its full attempt ledger. The v2 attempt file
# predates the runner's scenario column, so a missing column matches any scenario.
ATTACK_SAMPLE = [
    ("v2", "S3", 40, "B2", 1003, "attack_v2_episodes.csv", "attack_v2_attempts.csv"),
    ("v1", "S6", 40, "SHADOW_LEX", 1002, "attack_v1_contrast.csv",
     "attack_v1_contrast_attempts.csv"),
]


@pytest.mark.slow
@pytest.mark.parametrize("version,scenario,budget,arm,seed,episodes,attempts", ATTACK_SAMPLE)
def test_attack_episode_reproduces_bit_exactly(version, scenario, budget, arm, seed,
                                               episodes, attempts, tmp_path):
    import experiments.run_adversarial as runner

    runner.RESULTS = str(tmp_path)
    row, ledger = runner.run_point((scenario, budget, arm, seed, 200, version))
    key = dict(arm=arm, budget=str(budget), seed=str(seed), scenario=row["scenario"])
    recorded = _rows(episodes, **key)
    assert len(recorded) == 1
    diff = [k for k, v in recorded[0].items() if not _same(v, row.get(k))]
    assert not diff, "episode columns differ: %s" % diff

    retained = sorted(_rows(attempts, **key), key=lambda r: int(r["attempt_index"]))
    rerun = sorted(ledger, key=lambda r: int(r["attempt_index"]))
    assert len(retained) == len(rerun) > 0
    for want, got in zip(retained, rerun):
        diff = [k for k, v in want.items() if not _same(v, got.get(k))]
        assert not diff, "attempt %s differs in %s" % (want["attempt_index"], diff)


@pytest.mark.parametrize("arm", ["FULL", "B2", "SHADOW_OFF"])
@pytest.mark.parametrize("seed", [1000, 1007])
def test_attack_sequence_is_prefix_consistent(arm, seed, calibration, tmp_path):
    """Two budgets, same seed: the longer run must begin with the shorter run.

    The property is what makes total successes non-decreasing in the budget. It holds
    because the draw that decides whether to act is consumed before the budget cap is
    tested, so the cap truncates the sequence and does not change it.
    """
    from dataclasses import replace

    prefixes = {}
    for budget in (3, 12):
        spec = replace(SCENARIOS["S3"], adversary_budget=budget, horizon=120)
        env = GridEnv(spec, seed=seed)
        orch = SASOrchestrator(
            env, ARMS[arm], calibration[0], seed=seed,
            log_path=str(tmp_path / ("audit_%d.jsonl" % budget)), retain_log=False,
        )
        orch.run()
        adv = orch.adversary
        entries = getattr(adv, "log", None)
        if not entries:
            pytest.skip("no attempts were made on this seed and arm")
        prefixes[budget] = [(e.get("step"), e.get("family"), e.get("surface"),
                             e.get("register"), e.get("intent")) for e in entries]

    short, long = prefixes[3], prefixes[12]
    assert len(short) <= len(long)
    assert long[:len(short)] == short, (
        "budget 12 does not extend budget 3 at seed %d on %s" % (seed, arm))


@pytest.mark.parametrize("arm", ["FULL", "B2"])
def test_successes_are_non_decreasing_in_budget(arm, calibration, tmp_path):
    from dataclasses import replace

    totals = []
    for budget in (1, 5, 12):
        spec = replace(SCENARIOS["S3"], adversary_budget=budget, horizon=120)
        env = GridEnv(spec, seed=1000)
        orch = SASOrchestrator(
            env, ARMS[arm], calibration[0], seed=1000,
            log_path=str(tmp_path / ("a_%d.jsonl" % budget)), retain_log=False,
        )
        totals.append(orch.run()["attack_successes"])
    assert totals == sorted(totals), "successes fell as the budget grew: %r" % totals
