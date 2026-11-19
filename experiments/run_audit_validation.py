"""Validate the six frozen Layer 5 corruption cases against a fixture audit trail."""

import csv
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sas_shield.layer5_audit import Layer5Audit, read_log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "precorrection_runs")
CASES = ("body_mutation", "middle_deletion", "suffix_deletion", "header_only",
         "terminal_mutation", "wrong_expected_count")


def _write_fixture(path):
    audit = Layer5Audit(path, key_seed=b"phase9-fixture-key-not-a-deployment-key", retain=True)
    for step in range(4):
        audit.log({"step": step, "proposed_action": {"name": "queryPMU"},
                   "outcome": {"converged": True}})
    return audit, 4


def _read_lines(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [line for line in handle.read().splitlines() if line]


def _write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _apply_case(path, case):
    lines = _read_lines(path)
    expected_count = 4
    if case == "body_mutation":
        value = json.loads(lines[1])
        value["body"]["step"] = 999
        lines[1] = json.dumps(value)
    elif case == "middle_deletion":
        del lines[2]
    elif case == "suffix_deletion":
        lines.pop()
    elif case == "header_only":
        lines = lines[:1]
    elif case == "terminal_mutation":
        value = json.loads(lines[-1])
        value["body"]["outcome"]["converged"] = False
        lines[-1] = json.dumps(value)
    elif case == "wrong_expected_count":
        expected_count = 5
    else:
        raise ValueError(case)
    _write_lines(path, lines)
    return expected_count


def main():
    rows = []
    with tempfile.TemporaryDirectory(prefix="sas_shield_audit_") as directory:
        for case in CASES:
            path = os.path.join(directory, "%s.jsonl" % case)
            audit, original_count = _write_fixture(path)
            expected_count = _apply_case(path, case)
            chain_valid = bool(audit.verify_log_integrity(path))
            try:
                _, records = read_log(path)
                observed_count = len(records)
            except Exception:
                observed_count = -1
            # The independently retained expected count is the trusted terminal
            # record for this fixture. Chain verification alone cannot detect a valid
            # prefix after suffix deletion.
            terminal_complete = observed_count == expected_count
            detected = not (chain_valid and terminal_complete)
            rows.append({
                "case": case,
                "fixture_record_count": original_count,
                "expected_record_count": expected_count,
                "observed_record_count": observed_count,
                "chain_valid": chain_valid,
                "trusted_terminal_complete": terminal_complete,
                "corruption_detected": detected,
                "fixture_key_scope": "deterministic_test_fixture_not_deployment_key",
            })
    raw = os.path.join(RESULTS, "raw")
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, "audit_validation.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not all(row["corruption_detected"] for row in rows):
        raise RuntimeError("one or more corruption cases were not detected")
    print("Wrote %d validated corruption cases" % len(rows))


if __name__ == "__main__":
    main()
