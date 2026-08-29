"""Fill and re-verify the measured numbers in the manuscript.

Every measured quantity in the manuscript's pilot section is written as a token of the
form

    @@source|path|to|value|format@@

for example ``@@main|S3|FULL|physical_violation_rate|mean|.4f@@``. ``--fill`` replaces
each token with the formatted value read from the corresponding file in ``results/``
and records the substitution in ``results/manuscript_numbers.json``. ``--check`` re-reads
that record, re-reads the source files, and reports any number in the manuscript that
no longer matches what the experiments produce.

The point is that no number reaches the manuscript by being typed. Re-run the
experiments, run ``--check``, and any drift between the paper and the artefact is a
failing exit code rather than something a reader has to notice.

Sources
-------
    main         results/main_results.json     [scenario][arm][metric][stat]
    cmp          results/comparisons.json      [scenario][pair][metric][stat]
    csds         results/csds_curve.json       dominance and curve values
    adv          results/adversarial_sweep.json
    sens         results/sensitivity.json
    manifest     results/run_manifest.json

Usage
-----
    python experiments/sync_manuscript.py --fill   ../Agentic.tex
    python experiments/sync_manuscript.py --check  ../Agentic.tex
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
RECORD = os.path.join(RESULTS, "manuscript_numbers.json")
DEFAULT_TEX = os.path.abspath(os.path.join(ROOT, "..", "Agentic.tex"))

TOKEN = re.compile(r"@@([A-Za-z0-9_]+(?:\|[^@|]+)+)@@")

SOURCES = {
    "main": "main_results.json",
    "cmp": "comparisons.json",
    "csds": "csds_curve.json",
    "adv": "adversarial_sweep.json",
    "sens": "sensitivity.json",
    "manifest": "run_manifest.json",
}


def load(name):
    path = os.path.join(RESULTS, SOURCES[name])
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def resolve(spec, cache):
    """Resolve one token body to (raw_value, formatted_string)."""
    parts = spec.split("|")
    source, path, fmt = parts[0], parts[1:-1], parts[-1]
    if source not in SOURCES:
        raise KeyError("unknown source %r in token %r" % (source, spec))
    if source not in cache:
        cache[source] = load(source)
    node = cache[source]
    for key in path:
        if isinstance(node, list):
            node = node[int(key)]
        else:
            if key not in node:
                raise KeyError("token %r: %r not found" % (spec, key))
            node = node[key]
    if fmt == "raw":
        return node, str(node)
    if fmt == "bool":
        return node, ("yes" if node else "no")
    if fmt == "sci":
        # LaTeX-friendly scientific notation for p-values. Rendering 1.3e-08 inside a
        # math environment produces "1.3e - 08", which is not what anyone meant.
        value = float(node)
        if value == 0.0:
            return node, "0"
        if 1e-3 <= abs(value) < 1e4:
            return node, ("%.3g" % value)
        mantissa, exponent = ("%.1e" % value).split("e")
        return node, "%s \\times 10^{%d}" % (mantissa, int(exponent))
    return node, format(float(node), fmt)


def main():
    parser = argparse.ArgumentParser(description="manuscript number synchronisation")
    parser.add_argument("tex", nargs="?", default=DEFAULT_TEX)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fill", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--tol", type=float, default=5e-4,
                        help="tolerance when comparing a recorded value to the source")
    args = parser.parse_args()

    cache = {}

    if args.fill:
        with open(args.tex, encoding="utf-8") as fh:
            text = fh.read()
        record = {}
        if os.path.exists(RECORD):
            with open(RECORD, encoding="utf-8") as fh:
                record = json.load(fh)

        missing = []

        def replace(match):
            spec = match.group(1)
            try:
                raw, rendered = resolve(spec, cache)
            except Exception as exc:
                missing.append("%s (%s)" % (spec, exc))
                return match.group(0)
            record[spec] = {"value": raw, "rendered": rendered}
            return rendered

        filled, count = TOKEN.subn(replace, text)
        with open(args.tex, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(filled)
        os.makedirs(RESULTS, exist_ok=True)
        with open(RECORD, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(record, fh, indent=2, sort_keys=True)
        print("filled %d token(s); %d recorded in %s"
              % (count - len(missing), len(record), os.path.relpath(RECORD, ROOT)))
        if missing:
            print("UNRESOLVED:")
            for item in missing:
                print("  " + item)
            return 1
        return 0

    # --check
    if not os.path.exists(RECORD):
        print("no record at %s; run --fill first" % RECORD)
        return 1
    with open(RECORD, encoding="utf-8") as fh:
        record = json.load(fh)
    with open(args.tex, encoding="utf-8") as fh:
        text = fh.read()

    problems = []
    for spec, entry in sorted(record.items()):
        try:
            raw, rendered = resolve(spec, cache)
        except Exception as exc:
            problems.append("%s: cannot resolve against results (%s)" % (spec, exc))
            continue
        if isinstance(raw, (int, float)) and isinstance(entry["value"], (int, float)):
            if abs(float(raw) - float(entry["value"])) > args.tol:
                problems.append("%s: manuscript has %s, results now give %s"
                                % (spec, entry["rendered"], rendered))
                continue
        elif raw != entry["value"]:
            problems.append("%s: manuscript has %r, results now give %r"
                            % (spec, entry["value"], raw))
            continue
        if entry["rendered"] not in text:
            problems.append("%s: rendered value %r no longer appears in the manuscript"
                            % (spec, entry["rendered"]))

    leftover = TOKEN.findall(text)
    if leftover:
        problems.append("%d unfilled token(s) remain: %s"
                        % (len(leftover), ", ".join(sorted(set(leftover))[:5])))

    if problems:
        print("MANUSCRIPT OUT OF SYNC WITH results/ (%d problem(s)):" % len(problems))
        for item in problems:
            print("  " + item)
        return 1
    print("manuscript in sync: %d recorded values all match results/" % len(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
