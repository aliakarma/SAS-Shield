"""The reproduction checks must fail when the evidence changes.

verify_reproduction.py --compare-raw decides whether a full rerun reproduced the
retained rows, and reproduction_plan.py --check decides whether the documented commands
are the ones the runners accept. A check that passes on a changed value would make the
reproduction guide worthless, so each one is tested against a planted change here.
"""

import csv
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "experiments"))

import reproduction_plan  # noqa: E402
import verify_reproduction  # noqa: E402

FIELDS = ["arm", "seed", "served", "wall_time_s"]
ROWS = [["FULL", "1000", "0.97", "8.1"], ["B2", "1000", "0.91", "7.9"]]


def _write(root, rows, fields=FIELDS, name="main_episodes.csv"):
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        w.writerows(rows)


def _compare(tmp_path, monkeypatch, old, new, new_fields=FIELDS):
    recorded, rerun = tmp_path / "recorded", tmp_path / "rerun"
    _write(str(recorded), old)
    _write(str(rerun / "results" / "precorrection_runs"), new, new_fields)
    monkeypatch.setattr(verify_reproduction, "HERE", str(rerun))
    return verify_reproduction.compare_raw(str(recorded))


def test_identical_rows_in_another_order_pass(tmp_path, monkeypatch):
    fails, _ = _compare(tmp_path, monkeypatch, ROWS, ROWS[::-1])
    assert fails == []


def test_wall_clock_columns_are_ignored(tmp_path, monkeypatch):
    slower = [r[:3] + ["99.0"] for r in ROWS]
    fails, _ = _compare(tmp_path, monkeypatch, ROWS, slower)
    assert fails == []


def test_a_changed_outcome_fails(tmp_path, monkeypatch):
    changed = [ROWS[0], ["B2", "1000", "0.92", "7.9"]]
    fails, _ = _compare(tmp_path, monkeypatch, ROWS, changed)
    assert len(fails) == 1 and "differ" in fails[0]


def test_a_missing_row_fails(tmp_path, monkeypatch):
    fails, _ = _compare(tmp_path, monkeypatch, ROWS, ROWS[:1])
    assert len(fails) == 1


def test_an_added_column_is_reported_and_a_dropped_one_fails(tmp_path, monkeypatch):
    wider = [r + ["S3"] for r in ROWS]
    fails, notes = _compare(tmp_path, monkeypatch, ROWS, wider, FIELDS + ["scenario"])
    assert fails == [] and any("adds ['scenario']" in n for n in notes)
    narrower = [r[:2] + r[3:] for r in ROWS]
    fails, _ = _compare(tmp_path, monkeypatch, ROWS, narrower,
                        ["arm", "seed", "wall_time_s"])
    assert len(fails) == 1 and "lacks ['served']" in fails[0]


def test_the_documented_commands_parse():
    assert reproduction_plan.check_commands() == []


def test_a_wrong_flag_is_caught(monkeypatch):
    stages = [dict(s, commands=[list(c) for c in s["commands"]])
              for s in reproduction_plan.STAGES]
    stages[1]["commands"][0].append("--no-such-flag")
    stages[9]["commands"][0].append("--seeds")
    monkeypatch.setattr(reproduction_plan, "STAGES", stages)
    fails = reproduction_plan.check_commands()
    assert len(fails) == 2
    assert "rejected its arguments" in fails[0] and "takes no arguments" in fails[1]


def test_every_retained_raw_file_is_produced_by_a_stage():
    """No file under results/precorrection_runs/raw is left without a documented command."""
    produced = {os.path.basename(o) for s in reproduction_plan.STAGES for o in s["outputs"]}
    pilots = {"phase7_pilot_v2_episodes.csv", "phase8_pilot.csv"}
    raw = os.path.join(HERE, "results", "precorrection_runs", "raw")
    data = {f for f in os.listdir(raw) if f.endswith((".csv", ".jsonl"))}
    assert data - produced - pilots == set()


# ------------------------------------------------ platform differences without content
# Phase 15 ran the package on Linux. The recorded JSON summaries carry Windows line
# endings, and matplotlib writes one vertex of the diamond marker as -0 on Linux. The
# verifier accepts exactly those two differences, so each is planted here next to a
# change of content that must still fail.
MARKER = b"0 j\n0 J\n0 -1.979899 m\n1.979899 0 l\n0 1.979899 l\n-1.979899 0 l\nh\n\nB\n"


def _pdf(path, body):
    import zlib
    stream = zlib.compress(body)
    data = (b"%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Form /Length "
            + str(len(stream)).encode() + b"\n/Filter /FlateDecode >>\nstream\n"
            + stream + b"\nendstream\nendobj\nxref\n0 2\n0000000000 65535 f \n"
            + b"trailer\n<< /Size 2 >>\nstartxref\n" + str(len(stream)).encode()
            + b"\n%%EOF\n")
    path.write_bytes(data)
    return str(path)


def test_a_signed_zero_in_a_marker_path_is_accepted(tmp_path):
    want = _pdf(tmp_path / "want.pdf", MARKER)
    got = _pdf(tmp_path / "got.pdf", MARKER.replace(b"\n0 -1.979899 m", b"\n-0 -1.979899 m"))
    assert verify_reproduction.equivalent(got, want) == "signed zero"


def test_a_moved_vertex_in_a_pdf_fails(tmp_path):
    want = _pdf(tmp_path / "want.pdf", MARKER)
    for changed in (MARKER.replace(b"\n0 -1.979899 m", b"\n-0.5 -1.979899 m"),
                    MARKER.replace(b"1.979899 0 l", b"1.979898 0 l"),
                    MARKER.replace(b"\n0 -1.979899 m", b"\n-0.0 -1.979899 m")):
        got = _pdf(tmp_path / "got.pdf", changed)
        assert verify_reproduction.equivalent(got, want) is None, changed


def test_crlf_line_endings_are_accepted_and_a_changed_digit_is_not(tmp_path):
    want = tmp_path / "want.json"
    want.write_bytes(b'{\r\n  "served": 0.97\r\n}')
    same = tmp_path / "same.json"
    same.write_bytes(b'{\n  "served": 0.97\n}')
    changed = tmp_path / "changed.json"
    changed.write_bytes(b'{\n  "served": 0.98\n}')
    assert verify_reproduction.equivalent(str(same), str(want)) == "line endings"
    assert verify_reproduction.equivalent(str(changed), str(want)) is None
    assert verify_reproduction.equivalent(str(want), str(want)) == "bytes"


def _json(path, obj):
    import json
    path.write_text(json.dumps(obj), encoding="utf-8")
    return str(path)


def test_a_backslash_source_path_is_accepted_only_in_the_source_field(tmp_path):
    want = _json(tmp_path / "want.json", {"source": r"results\precorrection_runs\raw\a.csv",
                                          "rate": 0.5})
    same = _json(tmp_path / "same.json", {"source": "results/precorrection_runs/raw/a.csv",
                                          "rate": 0.5})
    assert verify_reproduction.equivalent(same, want).startswith("line endings and path")
    other = _json(tmp_path / "other.json", {"source": "results/precorrection_runs/raw/b.csv",
                                            "rate": 0.5})
    assert verify_reproduction.equivalent(other, want) is None
    elsewhere_want = _json(tmp_path / "ew.json", {"note": r"a\b", "rate": 0.5})
    elsewhere_got = _json(tmp_path / "eg.json", {"note": "a/b", "rate": 0.5})
    assert verify_reproduction.equivalent(elsewhere_got, elsewhere_want) is None


def test_analysis_tolerance_accepts_last_bits_and_nothing_larger(tmp_path):
    want = _json(tmp_path / "want.json", {"p": [0.0020897566749768187, 6.1e-40], "n": 30})
    last_bits = _json(tmp_path / "bits.json", {"p": [0.002089756674976818, 6.1e-40], "n": 30})
    d = verify_reproduction.json_differences(
        last_bits, want, rel_tol=verify_reproduction.ANALYSIS_REL_TOL)
    assert not d["value"] and len(d["float"]) == 1
    for changed in ({"p": [0.0020897566749, 6.1e-40], "n": 30},
                    {"p": [0.0020897566749768187, 6.1e-40], "n": 31},
                    {"p": [0.0020897566749768187], "n": 30}):
        d = verify_reproduction.json_differences(
            _json(tmp_path / "c.json", changed), want,
            rel_tol=verify_reproduction.ANALYSIS_REL_TOL)
        assert d["value"] or d["structural"], changed
    # Outside the analysis no float tolerance applies.
    assert verify_reproduction.equivalent(last_bits, want) is None
