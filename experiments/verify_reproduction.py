"""Check that the retained results regenerate every reported number.

Revision tcps-r1-20260922-plan1. The default check takes about a minute and runs no
episode. It confirms five things:

  1. the two frozen configuration files carry the SHA-256 the freeze manifest records
  2. every retained raw file holds the row count the frozen plan fixes
  3. the summaries derived from raw rows regenerate byte for byte
  4. the statistical analysis regenerates from the raw episodes
  5. every table, figure and prose value regenerates with the SHA-256 recorded in
     results/revision_v1/summaries/artifact_manifest.json

On another platform, differences without content are accepted and reported, and
nothing else: CRLF line endings in a text file, backslashes in the path a summary
records as its source, a signed zero in a PDF content stream (see equivalent()), and
p-values and interval bounds of the statistical analysis that differ by at most a
relative ANALYSIS_REL_TOL. Every prose value must still match exactly, and every file
that needs a tolerance is named in the output.

    python experiments/verify_reproduction.py
    python experiments/verify_reproduction.py --compare-raw results/recorded_v1
    python experiments/verify_reproduction.py --check-manifest

--compare-raw is for after a full rerun (reproduction_plan.py --run). It compares every
raw file in results/revision_v1 with the retained copy, row by row, on every column
except wall-clock timing. Row order is ignored, and a column the rerun adds is reported
but not counted as a difference.

--check-manifest confirms that an unpacked package matches the size and SHA-256 that
MANIFEST.json records for every file.

Nothing under results/ is written. Regenerated files go to a temporary directory.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "experiments"))

from reproduction_plan import RV, STAGES  # noqa: E402
from sas_shield.frozen_config import config_path, freeze_manifest  # noqa: E402

TIMING = {"env_time_mean_ms", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
          "latency_p99_ms", "wall_time_s"}
# Metadata that names where a file sat, not what it holds. The configuration sits in
# configs/ in the package and in revision/configs/ in the working tree.
PROVENANCE_FIELDS = {"source_episodes", "statistical_authority"}
COMMON_SNAPSHOT_RECORDS = 10936


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Two differences between platforms carry no content, and the checks below accept these
# two and nothing else. Phase 15 found both by running the package on Linux.
#   Line endings. The recorded JSON summaries were written on Windows with CRLF.
#   Signed zero. matplotlib rotates the diamond marker with the platform's libm, and on
#   Linux one vertex of its path is written as -0 where Windows writes 0.
_SIGNED_ZERO = re.compile(rb"(?<![\d.])-0(?![\d.])")
_STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)
_LENGTH = re.compile(rb"/Length \d+")


def same_text(a, b):
    """Equal bytes once CRLF is read as LF."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read().replace(b"\r\n", b"\n") == fb.read().replace(b"\r\n", b"\n")


def _pdf_parts(path):
    with open(path, "rb") as fh:
        data = fh.read()
    streams = []
    for raw in _STREAM.findall(data):
        try:
            body = zlib.decompress(raw)
        except zlib.error:
            body = raw
        streams.append(_SIGNED_ZERO.sub(b"0", body))
    # Outside the streams only the /Length entries and the byte offsets in the
    # cross-reference table can move when a stream's compressed size moves.
    skeleton = _LENGTH.sub(b"/Length", _STREAM.sub(b"stream", data))
    skeleton = re.sub(rb"xref.*", b"", skeleton, flags=re.S)
    return streams, skeleton


def same_pdf(a, b):
    """Equal PDFs once a signed zero in a content stream is read as zero."""
    return _pdf_parts(a) == _pdf_parts(b)


# A derived summary records the raw file it read in "source". Written on Windows, that
# path carries backslashes. It names where the input sat, not what it held.
PATH_FIELDS = {"source"}
# The statistical analysis is a large set of p-values and interval bounds, and the
# floating-point summation order differs between platforms' math libraries. Measured on
# Linux against the Windows record: 269 of them moved, the largest by a relative
# 2.2e-14. The analysis is accepted within this relative tolerance, and no prose value
# may move at all (check_artifacts).
ANALYSIS_REL_TOL = 1e-12


def _json_diff(a, b, path, out, rel_tol=0.0):
    """Collect the differences between two parsed JSON values into out."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out["structural"].append("%s/%s" % (path, k))
            elif (k in PATH_FIELDS and isinstance(a[k], str) and isinstance(b[k], str)
                  and a[k].replace("\\", "/") == b[k].replace("\\", "/")):
                continue
            else:
                _json_diff(a[k], b[k], "%s/%s" % (path, k), out, rel_tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["structural"].append(path)
        for i, (x, y) in enumerate(zip(a, b)):
            _json_diff(x, y, "%s[%d]" % (path, i), out, rel_tol)
    elif (isinstance(a, float) and isinstance(b, float) and a != b
          and math.isfinite(a) and math.isfinite(b)):
        rel = abs(a - b) / max(abs(a), abs(b))
        out["float" if rel <= rel_tol else "value"].append((rel, path))
    elif a != b or type(a) is not type(b):
        out["value"].append((None, path))


def json_differences(got, want, rel_tol=0.0, drop=()):
    with open(got, encoding="utf-8") as fg, open(want, encoding="utf-8") as fw:
        a, b = json.load(fg), json.load(fw)
    for key in drop:
        a.pop(key, None)
        b.pop(key, None)
    out = {"structural": [], "value": [], "float": []}
    _json_diff(a, b, "", out, rel_tol)
    return out


def equivalent(got, want):
    """How got matches want: 'bytes', 'line endings', 'signed zero', 'path
    separators', or None."""
    if sha256(got) == sha256(want):
        return "bytes"
    if want.endswith(".pdf"):
        return "signed zero" if same_pdf(got, want) else None
    if same_text(got, want):
        return "line endings"
    if want.endswith(".json"):
        d = json_differences(got, want)
        if not d["structural"] and not d["value"] and not d["float"]:
            return "line endings and path separators in %s" % "/".join(sorted(PATH_FIELDS))
    return None


def count_rows(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    with open(path, newline="", encoding="utf-8") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def python(args):
    return subprocess.run([sys.executable, "-W", "ignore"] + args, cwd=HERE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)


# ------------------------------------------------------------------ checks
def check_configs(fails):
    """Each frozen file must carry its freeze-time SHA-256.

    The anonymized package renames the system in one path string of the experiment
    plan, so there the file cannot match byte for byte. plan/ANONYMIZATION.json then
    records the frozen and the packaged hash of each renamed file, written by the
    packaging script after it checked the original against the freeze manifest.
    """
    recorded = freeze_manifest()["file_hashes"]
    anon_path = os.path.join(HERE, "plan", "ANONYMIZATION.json")
    anon = (json.load(open(anon_path, encoding="utf-8"))["files"]
            if os.path.isfile(anon_path) else {})
    renamed = 0
    for name in ("final_experiment_plan.json", "statistical_families.json"):
        want = recorded["revision/configs/" + name]
        got = sha256(config_path(name))
        if got == want:
            continue
        entry = anon.get("configs/" + name)
        if entry and entry["frozen_sha256"] == want and entry["packaged_sha256"] == got:
            renamed += 1
            continue
        fails.append("config %s: sha256 %s, frozen %s" % (name, got, want))
    return ("frozen configuration matches the freeze manifest"
            + (", %d file renamed for anonymity as recorded" % renamed if renamed else ""))


def check_rows(fails):
    plan = json.load(open(config_path("final_experiment_plan.json"), encoding="utf-8"))
    n = 0
    for s in STAGES:
        for out, want in s["rows"].items():
            path = os.path.join(HERE, out)
            if not os.path.isfile(path):
                fails.append("%s: missing %s" % (s["key"], out))
                continue
            got = count_rows(path)
            n += 1
            if got != want:
                fails.append("%s: %s has %d rows, plan fixes %d" % (s["key"], out, got, want))
        spec = plan["experiments"].get(s["key"], {})
        if spec.get("expected_jobs") and s["rows"]:
            first = next(iter(s["rows"].values()))
            if first != spec["expected_jobs"]:
                fails.append("%s: table says %d jobs, plan says %d"
                             % (s["key"], first, spec["expected_jobs"]))
    records = os.path.join(HERE, RV, "raw", "common_snapshot_records.jsonl")
    got = count_rows(records)
    if got != COMMON_SNAPSHOT_RECORDS:
        fails.append("common snapshot: %d records, retained %d" % (got, COMMON_SNAPSHOT_RECORDS))
    return "%d raw files hold the planned row counts" % (n + 1)


def check_derived(fails, tmp):
    """Rerun each derivation stage into tmp and compare it with the retained output."""
    derived = [
        ("experiments/summarize_common_snapshot.py", "raw/common_snapshot_records.jsonl",
         "summaries/common_snapshot_capability_summary.json"),
        ("experiments/summarize_physical_sensitivity.py", "raw/physical_sensitivity.csv",
         "summaries/physical_sensitivity_summary.json"),
        ("analysis/analyze_recovery.py", "raw/main_episodes.csv", "recovery_summary.json"),
        ("analysis/analyze_attack_thresholds.py", "raw/attack_v2_attempts.csv",
         "attack_threshold_sensitivity.json"),
    ]
    kinds, notes = [], []
    for script, raw, out in derived:
        target = os.path.join(tmp, os.path.basename(out))
        r = python([script, "--raw", os.path.join(RV, raw), "--out", target])
        if r.returncode:
            fails.append("%s failed: %s" % (script, r.stdout[-400:]))
            continue
        kind = equivalent(target, os.path.join(HERE, RV, out))
        if kind is None:
            fails.append("%s does not regenerate %s" % (script, out))
            continue
        kinds.append(kind)
        if kind != "bytes":
            notes.append("    %s: equal apart from %s" % (out, kind))
    return "\n".join(["%d of %d derived summaries regenerate, %d byte for byte"
                      % (len(kinds), len(derived), kinds.count("bytes"))] + notes)


def check_analysis(fails, tmp):
    target = os.path.join(tmp, "phase10_analysis.json")
    r = python(["experiments/run_revision_analysis.py",
                "--episodes", RV + "/raw/main_episodes.csv",
                "--attack-episodes", RV + "/raw/attack_v2_episodes.csv", "--out", target])
    if r.returncode:
        fails.append("run_revision_analysis.py failed: %s" % r.stdout[-400:])
        return "analysis failed"
    # The package also ships the full table of all planned comparisons, rendered from the
    # analysis at three decimals, so it is checked from the regenerated analysis.
    table = os.path.join(tmp, "phase10_statistics_table.tex")
    r = python(["experiments/make_revision_statistics_table.py", "--analysis", target,
                "--out", table])
    recorded_table = os.path.join(HERE, RV, "summaries", "phase10_statistics_table.tex")
    if r.returncode:
        fails.append("make_revision_statistics_table.py failed: %s" % r.stdout[-400:])
    elif equivalent(table, recorded_table) is None:
        fails.append("the comparison table does not regenerate from the analysis")
    d = json_differences(target, os.path.join(HERE, RV, "summaries", "phase10_analysis.json"),
                         rel_tol=ANALYSIS_REL_TOL, drop=PROVENANCE_FIELDS)
    for path in d["structural"][:5]:
        fails.append("the statistical analysis differs in structure at %s" % path)
    for _, path in d["value"][:5]:
        fails.append("the statistical analysis differs at %s" % path)
    if d["structural"] or d["value"]:
        return "the statistical analysis differs in %d places" % (
            len(d["structural"]) + len(d["value"]))
    if d["float"]:
        return ("every planned comparison regenerates from the raw episodes, %d values "
                "within a relative %.1e, largest %.1e"
                % (len(d["float"]), ANALYSIS_REL_TOL, max(r for r, _ in d["float"])))
    return "every planned comparison regenerates from the raw episodes exactly"


def check_artifacts(fails, tmp):
    root = os.path.join(tmp, "paper")
    for sub in ("tables", "figures", "manuscript", "summaries"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    r = python(["experiments/make_revision_artifacts.py", "--paper-root", root,
                "--summaries-out", os.path.join(root, "summaries")])
    if r.returncode:
        fails.append("make_revision_artifacts.py failed: %s" % r.stdout[-400:])
        return "artifacts failed"
    summaries = os.path.join(HERE, RV, "summaries")
    want = json.load(open(os.path.join(summaries, "artifact_manifest.json"), encoding="utf-8"))
    got = json.load(open(os.path.join(root, "summaries", "artifact_manifest.json"),
                         encoding="utf-8"))
    kinds, notes = [], []
    for rel, entry in want["outputs"].items():
        if rel not in got["outputs"]:
            fails.append("artifact %s is no longer produced" % rel)
            continue
        if got["outputs"][rel]["sha256"] == entry["sha256"]:
            kinds.append("bytes")
            continue
        # The submitted file sits in reference_artifacts/ in the package and at the paper
        # root in the working tree. Its hash must still be the recorded one.
        recorded = [p for p in (os.path.join(HERE, "reference_artifacts", rel),
                                os.path.join(HERE, "..", "..", rel))
                    if os.path.isfile(p) and sha256(p) == entry["sha256"]]
        kind = equivalent(os.path.join(root, rel), recorded[0]) if recorded else None
        if kind is None:
            fails.append("artifact %s differs from the recorded SHA-256" % rel)
            continue
        kinds.append(kind)
        notes.append("    %s: equal apart from %s" % (rel, kind))
    for rel in got["outputs"]:
        if rel not in want["outputs"]:
            fails.append("artifact %s is new" % rel)
    vw = json.load(open(os.path.join(summaries, "manuscript_values.json"), encoding="utf-8"))
    vg = json.load(open(os.path.join(root, "summaries", "manuscript_values.json"),
                        encoding="utf-8"))
    tw = {k: v["text"] for k, v in vw["values"].items()}
    tg = {k: v["text"] for k, v in vg["values"].items()}
    if tw != tg:
        bad = sorted(k for k in set(tw) | set(tg) if tw.get(k) != tg.get(k))
        fails.append("%d prose values differ, first %s" % (len(bad), bad[:5]))
    same = sum(1 for k in tw if tw.get(k) == tg.get(k))
    return "\n".join(["%d of %d tables, figures and value files regenerate, %d byte for "
                      "byte, and %d of %d prose values regenerate exactly"
                      % (len(kinds), len(want["outputs"]), kinds.count("bytes"),
                         same, len(tw))] + notes)


# ------------------------------------------------------------------ package integrity
# Written by a run, never part of the package as shipped.
UNLISTED = ("__pycache__", ".pytest_cache", "regenerated", os.path.join("results", "recorded_v1"),
            os.path.join("results", "rerun_logs"))


def check_manifest():
    """Every file MANIFEST.json lists must be present with its size and SHA-256."""
    path = os.path.join(HERE, "MANIFEST.json")
    if not os.path.isfile(path):
        return ["no MANIFEST.json, this is not an unpacked package"], []
    listed = json.load(open(path, encoding="utf-8"))["files"]
    fails = []
    for rel, entry in listed.items():
        p = os.path.join(HERE, rel)
        if not os.path.isfile(p):
            fails.append("missing %s" % rel)
        elif os.path.getsize(p) != entry["bytes"] or sha256(p) != entry["sha256"]:
            fails.append("changed %s" % rel)
    extra = []
    for d, dirs, files in os.walk(HERE):
        rel_d = os.path.relpath(d, HERE)
        dirs[:] = [x for x in dirs if os.path.normpath(os.path.join(rel_d, x)) not in UNLISTED
                   and x not in UNLISTED]
        for f in files:
            rel = os.path.normpath(os.path.join(rel_d, f)).replace(os.sep, "/")
            if rel != "MANIFEST.json" and rel not in listed:
                extra.append(rel)
    notes = ["%d listed files present and unchanged" % (len(listed) - len(fails))]
    if extra:
        notes.append("%d files not in the manifest, first %s" % (len(extra), extra[:3]))
    return fails, notes


# ------------------------------------------------------------------ after a rerun
def _canonical_rows(path):
    if path.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        rows = [{k: json.dumps(v, sort_keys=True) for k, v in r.items()} for r in rows]
    else:
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    return rows


def compare_raw(recorded_dir):
    raw_new = os.path.join(HERE, RV, "raw")
    raw_old = os.path.join(recorded_dir, "raw")
    fails, notes = [], []
    names = sorted(f for f in os.listdir(raw_old) if f.endswith((".csv", ".jsonl")))
    for name in names:
        new_path = os.path.join(raw_new, name)
        if not os.path.isfile(new_path):
            notes.append("%s: not rerun" % name)
            continue
        old, new = _canonical_rows(os.path.join(raw_old, name)), _canonical_rows(new_path)
        cols_old = set(old[0]) if old else set()
        cols_new = set(new[0]) if new else set()
        if cols_old - cols_new:
            fails.append("%s: rerun lacks %s" % (name, sorted(cols_old - cols_new)))
            continue
        if cols_new - cols_old:
            notes.append("%s: rerun adds %s" % (name, sorted(cols_new - cols_old)))
        keep = sorted((cols_old & cols_new) - TIMING)
        a = sorted(tuple(r.get(c, "") for c in keep) for r in old)
        b = sorted(tuple(r.get(c, "") for c in keep) for r in new)
        if a != b:
            n = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
            fails.append("%s: %d of %d rows differ on non-timing columns" % (name, n, len(a)))
        else:
            notes.append("%s: %d rows identical on %d columns" % (name, len(a), len(keep)))
    return fails, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--compare-raw", metavar="RECORDED_DIR",
                    help="compare a rerun with the retained copy, e.g. results/recorded_v1")
    ap.add_argument("--check-manifest", action="store_true",
                    help="check every file against MANIFEST.json")
    args = ap.parse_args()
    if args.check_manifest:
        fails, notes = check_manifest()
        for n in notes:
            print("  " + n)
    elif args.compare_raw:
        fails, notes = compare_raw(os.path.join(HERE, args.compare_raw))
        for n in notes:
            print("  " + n)
    else:
        fails = []
        with tempfile.TemporaryDirectory() as tmp:
            for check in (check_configs, check_rows):
                print("  " + check(fails))
            for check in (check_derived, check_analysis, check_artifacts):
                print("  " + check(fails, tmp))
    for f in fails:
        print("FAIL: " + f)
    print("REPRODUCTION CHECK " + ("FAILED" if fails else "PASSED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
