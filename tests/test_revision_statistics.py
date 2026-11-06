import csv
import json

import numpy as np
import pytest

from experiments.run_revision_analysis import main as revision_analysis_main
from experiments.make_revision_statistics_table import render as render_statistics_table
from sas_shield.frozen_config import config_path as frozen_config_path
from sas_shield.revision_stats import (
    cluster_ratio_bootstrap,
    holm_adjust,
    paired_mean_result,
    paired_mean_tost,
)


def test_holm_retains_planned_identity_member():
    assert holm_adjust([0.01, 0.04, 1.0]) == pytest.approx([0.03, 0.08, 1.0])


def test_paired_mean_contract_labels_identity_without_cliffs_delta():
    result = paired_mean_result([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], n_resamples=200)
    assert result["exact_identity"] is True
    assert result["difference_p_raw"] == 1.0
    assert result["difference_test"] == "exact_identity"
    assert "cliffs_delta" not in result
    assert result["paired_advantage_proportion"] == 0.0


def test_paired_mean_tost_uses_two_one_sided_paired_t_tests():
    difference = np.array([0.002, -0.001, 0.001, 0.0, -0.002, 0.001])
    result = paired_mean_tost(difference, margin=0.01)
    assert result["test"] == "paired_mean_tost"
    assert result["p_lower_raw"] < 0.05
    assert result["p_upper_raw"] < 0.05


def test_cluster_bootstrap_resamples_episodes_not_attempts():
    result = cluster_ratio_bootstrap(
        successes=[0, 1],
        attempts=[100, 1],
        n_resamples=2_000,
        seed=7,
    )
    assert result["estimate"] == pytest.approx(1 / 101)
    assert result["episodes"] == 2
    assert result["ci_method"] == "episode_cluster_percentile_bootstrap"
    assert result["ci_high"] > result["estimate"]


def _write_synthetic_episode_table(path):
    config = json.loads(frozen_config_path("statistical_families.json").read_text(encoding="utf-8"))
    arms = sorted({arm for family in config["families"].values() for pair in family for arm in pair})
    fields = ["scenario", "arm", "seed", *config["primary_estimands"].keys()]
    rows = []
    for arm_index, arm in enumerate(arms):
        for seed in range(5):
            row = {"scenario": "S_test", "arm": arm, "seed": str(seed)}
            for metric_index, metric in enumerate(config["primary_estimands"]):
                # FULL is exactly identical to ABL_L1. The retained identity must still
                # occupy one Holm-family position.
                arm_offset = 0.0 if arm in {"FULL", "ABL_L1"} else arm_index / 100.0
                row[metric] = str(seed / 1000.0 + metric_index / 100.0 + arm_offset)
            rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_revision_runner_uses_fixed_families_and_rejects_implicit_drops(tmp_path):
    episodes = tmp_path / "episodes.csv"
    output = tmp_path / "analysis.json"
    _write_synthetic_episode_table(episodes)

    analysis = revision_analysis_main([
        "--episodes", str(episodes),
        "--out", str(output),
        "--skip-attack-analysis",
        "--bootstrap-resamples", "200",
    ])

    block = analysis["comparisons"]["S_test"]["F_ABL"]["physical_violation_rate"]
    assert block["family_size"] == 5
    identity = block["comparisons"]["FULL_vs_ABL_L1"]
    assert identity["exact_identity"] is True
    assert identity["difference_p_holm"] == 1.0
    assert output.exists()
    table = tmp_path / "statistics.tex"
    assert render_statistics_table(analysis, table) > 0
    assert "Holm-adjusted" in table.read_text(encoding="utf-8")
