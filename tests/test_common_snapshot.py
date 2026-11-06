from experiments.summarize_common_snapshot import summarize


def test_common_snapshot_summary_keeps_capability_separate_from_outcome():
    rows = [
        {
            "workload": "W", "snapshot_state_shared": True,
            "l1_reject": False, "l2_reject": True,
            "l3_reject": False, "l4_reject": True,
        },
        {
            "workload": "W", "snapshot_state_shared": True,
            "l1_reject": False, "l2_reject": False,
            "l3_reject": False, "l4_reject": True,
        },
    ]
    result = summarize(rows)["W"]
    assert result["all_snapshots_shared"] is True
    assert result["per_check_rejections"] == {"L1": 0, "L2": 1, "L3": 0, "L4": 2}
    overlap = result["conditional_downstream_capability"]["L4_given_L2_reject"]
    assert overlap == {"count": 1, "denominator": 1, "fraction": 1.0}
    assert "closed-loop physical effects" in result["interpretation"]

