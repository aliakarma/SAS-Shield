"""Tests for the Phase-7 service and nondominance summary."""

from analysis.analyze_recovery import summarise


def _row(arm, served, unserved, hazard):
    return {
        "scenario": "S7",
        "arm": arm,
        "served_load_fraction": str(served),
        "normalized_unserved_energy": str(unserved),
        "hazard_duration_steps": "0",
        "hazard_severity_integral": str(hazard),
        "command_preservation": "0.5",
    }


def test_summary_excludes_a_strictly_dominated_arm():
    output = summarise([
        _row("B1_RECOVERY", 0.8, 0.2, 0.1),
        _row("FULL", 0.7, 0.3, 0.2),
        _row("B1_RECOVERY", 0.8, 0.2, 0.1),
        _row("FULL", 0.7, 0.3, 0.2),
    ])
    assert output["nondominated_arms_by_scenario"]["S7"] == ["B1_RECOVERY"]


def test_summary_retains_a_tradeoff_point():
    output = summarise([
        _row("B1_RECOVERY", 0.8, 0.2, 0.1),
        _row("FULL", 0.9, 0.3, 0.2),
    ])
    assert output["nondominated_arms_by_scenario"]["S7"] == ["B1_RECOVERY", "FULL"]
