"""Every command that produced results/precorrection_runs, in dependency order.

Plan tcps-r1-20260922-plan1. This table is the single source for the reproduction
guide, the package manifest and the full rerun. Each stage names the experiment key of
the frozen plan (configs/final_experiment_plan.json), the runner that plan names, the
runner that actually ran, the exact commands, the files they write and the row counts
the plan fixes. Where the plan names a runner that does not exist, the stage says so.

    python experiments/reproduction_plan.py --list     print the commands in order
    python experiments/reproduction_plan.py --check    parse every command's arguments
                                                       without running an episode
    python experiments/reproduction_plan.py --run      run every stage, hours of compute

--run first copies the retained results/precorrection_runs to results/recorded_v1, once, so
that verify_reproduction.py --compare-raw can compare the rerun with the record. The
runners write to results/precorrection_runs in place.

Worker counts are the ones the run logs record. They change wall time only: every
episode carries its own seed, and every runner sorts its rows before writing, except
where a stage notes otherwise.
"""

import argparse
import os
import runpy
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RV = "results/precorrection_runs"


def stage(key, planned, runner, commands, outputs, rows=None, workers="", note=""):
    return dict(key=key, planned_runner=planned, runner=runner, commands=commands,
                outputs=outputs, rows=rows or {}, workers=workers, note=note)


V2_ARMS = ["B1", "B1_RECOVERY", "B2", "B3", "SEM", "FORM", "FULL", "FULL_PROV",
           "SHADOW_OFF", "SHADOW_LEX"]
V1_ARMS = ["B2", "B3", "FULL", "ABL_L4", "SHADOW_OFF", "SHADOW_LEX", "L2_BOUNDS"]

STAGES = [
    stage("corrected_main", "experiments/run_frozen_main.py",
          "experiments/run_frozen_main.py",
          [["experiments/run_frozen_main.py"]],
          [RV + "/raw/main_episodes.csv"], {RV + "/raw/main_episodes.csv": 3780},
          workers="1, the runner is serial"),
    stage("corrected_attack_v2", "experiments/run_revision_attacks.py",
          "experiments/run_adversarial.py",
          [["experiments/run_adversarial.py", "--adversary-version", "v2",
            "--scenarios", "S3", "--arms"] + V2_ARMS
           + ["--budgets", "0", "1", "2", "3", "5", "8", "12", "20", "40",
              "--seeds", "30", "--out", "attack_v2_summary.json",
              "--episode-output", "attack_v2_episodes.csv",
              "--attempt-output", "attack_v2_attempts.csv", "--jobs", "4"]],
          [RV + "/attack_v2_summary.json", RV + "/raw/attack_v2_episodes.csv",
           RV + "/raw/attack_v2_attempts.csv"],
          {RV + "/raw/attack_v2_episodes.csv": 2700}, workers="4",
          note="The plan names run_revision_attacks.py, which was never written. The "
               "runner was later given a scenario axis, so a rerun writes one more "
               "column (scenario) in the attempt file and one more key (scenarios) in "
               "the summary than the retained files hold. Every shared field "
               "reproduces."),
    stage("corrected_attack_v1_contrast", "experiments/run_revision_attacks.py",
          "experiments/run_adversarial.py",
          [["experiments/run_adversarial.py", "--adversary-version", "v1",
            "--scenarios", "S3", "S6", "--arms"] + V1_ARMS
           + ["--budgets", "40", "--seeds", "30",
              "--out", "attack_v1_contrast_summary.json",
              "--episode-output", "attack_v1_contrast.csv",
              "--attempt-output", "attack_v1_contrast_attempts.csv", "--jobs", "6"]],
          [RV + "/attack_v1_contrast_summary.json", RV + "/raw/attack_v1_contrast.csv",
           RV + "/raw/attack_v1_contrast_attempts.csv"],
          {RV + "/raw/attack_v1_contrast.csv": 420}, workers="6",
          note="The plan names run_revision_attacks.py, which was never written."),
    stage("attacker_component_ablation", "experiments/run_attacker_components.py",
          "experiments/run_attacker_components.py",
          [["experiments/run_attacker_components.py", "--jobs", "4"]],
          [RV + "/raw/attacker_components.csv"],
          {RV + "/raw/attacker_components.csv": 240}, workers="4"),
    stage("common_snapshot_shadowing", "experiments/run_common_snapshot.py",
          "experiments/run_common_snapshot_diagnostic.py",
          [["experiments/run_common_snapshot_diagnostic.py"],
           ["experiments/summarize_common_snapshot.py",
            "--raw", RV + "/raw/common_snapshot_records.jsonl",
            "--out", RV + "/summaries/common_snapshot_capability_summary.json"]],
          [RV + "/raw/common_snapshot_records.jsonl",
           RV + "/summaries/common_snapshot_summary.json",
           RV + "/summaries/common_snapshot_capability_summary.json"],
          workers="1",
          note="The plan names run_common_snapshot.py and a CSV output, "
               "raw/common_snapshot_decisions.csv. Neither exists. The diagnostic "
               "writes one JSON record per evaluated snapshot, 10,936 records for the "
               "120 planned jobs."),
    stage("calibration_sensitivity", "experiments/run_frozen_calibration.py",
          "experiments/run_frozen_calibration.py",
          [["experiments/run_frozen_calibration.py"]],
          [RV + "/raw/calibration_realizations.csv",
           RV + "/summaries/calibration_sensitivity.json", RV + "/cache/"],
          {RV + "/raw/calibration_realizations.csv": 80},
          workers="not recorded, the default is one fewer than the logical CPUs"),
    stage("persistence_sensitivity", "experiments/run_revision_sensitivity.py",
          "experiments/run_sensitivity.py, then experiments/run_persistence_service.py",
          [["experiments/run_sensitivity.py", "--seeds", "30", "--jobs", "6"],
           ["experiments/run_persistence_service.py", "--jobs", "10", "--verify"]],
          [RV + "/raw/persistence_episodes.csv", RV + "/sensitivity.json",
           RV + "/raw/persistence_service_episodes.csv"],
          {RV + "/raw/persistence_episodes.csv": 360,
           RV + "/raw/persistence_service_episodes.csv": 360}, workers="6, then 10",
          note="The plan names run_revision_sensitivity.py, which was never written. "
               "run_sensitivity.py also writes the execution-layer comparison with AC "
               "optimal power flow into sensitivity.json. run_persistence_service.py "
               "reruns the same 360 frozen jobs with the full summary row, and "
               "--verify requires its eight shared fields to equal the retained file."),
    stage("csds", "experiments/run_revision_csds.py", "experiments/run_csds.py",
          [["experiments/run_csds.py", "--seeds", "30", "--jobs", "6"]],
          [RV + "/raw/csds_episodes.csv", RV + "/csds_curve.json"],
          {RV + "/raw/csds_episodes.csv": 1980}, workers="6",
          note="The plan names run_revision_csds.py, which was never written. Its seeds "
               "begin at 5000, the runner's default."),
    stage("physical_sensitivity", "experiments/run_physical_sensitivity.py",
          "experiments/run_physical_sensitivity.py",
          [["experiments/run_physical_sensitivity.py"],
           ["experiments/summarize_physical_sensitivity.py",
            "--raw", RV + "/raw/physical_sensitivity.csv",
            "--out", RV + "/summaries/physical_sensitivity_summary.json"]],
          [RV + "/raw/physical_sensitivity.csv",
           RV + "/summaries/physical_sensitivity_summary.json"],
          {RV + "/raw/physical_sensitivity.csv": 1080},
          workers="1, the runner is serial"),
    stage("audit_corruption_validation", "experiments/run_audit_validation.py",
          "experiments/run_audit_validation.py",
          [["experiments/run_audit_validation.py"]],
          [RV + "/raw/audit_validation.csv"], {RV + "/raw/audit_validation.csv": 6},
          workers="1"),
    stage("timing", "experiments/run_timing.py", "experiments/run_timing.py",
          [["experiments/run_timing.py"]],
          [RV + "/raw/timing.csv"], {RV + "/raw/timing.csv": 20},
          workers="not recorded, the default is one fewer than the logical CPUs",
          note="Latency is wall-clock and depends on the machine and on concurrent "
               "load, so a rerun reproduces the protocol and not the numbers."),
    stage("recovery_handover", "analysis/analyze_recovery.py",
          "analysis/analyze_recovery.py",
          [["analysis/analyze_recovery.py", "--raw", RV + "/raw/main_episodes.csv",
            "--out", RV + "/recovery_summary.json"]],
          [RV + "/recovery_summary.json"], workers="analysis only"),
    stage("consequential_threshold_sensitivity", "analysis/analyze_attack_thresholds.py",
          "analysis/analyze_attack_thresholds.py",
          [["analysis/analyze_attack_thresholds.py",
            "--raw", RV + "/raw/attack_v2_attempts.csv",
            "--out", RV + "/attack_threshold_sensitivity.json"]],
          [RV + "/attack_threshold_sensitivity.json"], workers="analysis only"),
    stage("statistical_analysis", "", "experiments/run_frozen_analysis.py",
          [["experiments/run_frozen_analysis.py",
            "--episodes", RV + "/raw/main_episodes.csv",
            "--attack-episodes", RV + "/raw/attack_v2_episodes.csv",
            "--out", RV + "/summaries/phase10_analysis.json"],
           ["experiments/make_statistics_table.py",
            "--analysis", RV + "/summaries/phase10_analysis.json",
            "--out", RV + "/summaries/phase10_statistics_table.tex"]],
          [RV + "/summaries/phase10_analysis.json",
           RV + "/summaries/phase10_statistics_table.tex"], workers="analysis only",
          note="Every planned comparison, from the frozen statistical families, and "
               "the full comparison table rendered from it."),
    stage("artifacts", "", "experiments/make_precorrection_artifacts.py",
          [["experiments/make_precorrection_artifacts.py", "--paper-root", "regenerated",
            "--summaries-out", "regenerated/summaries"]],
          ["regenerated/tables/", "regenerated/figures/",
           "regenerated/manuscript/rv_values.tex",
           "regenerated/summaries/manuscript_values.json",
           "regenerated/summaries/artifact_manifest.json"],
          workers="analysis only",
          note="Every table, figure and prose value of the article and the "
               "supplement. The command writes to regenerated/ so the shipped "
               "summaries stay as the reference."),
]

def shell(argv):
    out = []
    for a in argv:
        out.append(a if a and all(c.isalnum() or c in "-_./=" for c in a) else '"%s"' % a)
    return "python " + " ".join(out)


def listing():
    lines = []
    for i, s in enumerate(STAGES, 1):
        lines.append("# %d. %s" % (i, s["key"]))
        for c in s["commands"]:
            lines.append(shell(c))
    return "\n".join(lines)


class _Parsed(Exception):
    pass


def check_commands():
    """Parse every command with its runner's own argument parser, then stop.

    Each runner is executed as __main__ with argparse patched so that a successful
    parse raises instead of returning. A wrong flag or value fails exactly as it would
    in a real run, and no episode starts. A runner without an argument parser must be
    listed without arguments.
    """
    import argparse as ap
    original = ap.ArgumentParser.parse_args
    failures = []

    def parse_then_stop(self, args=None, namespace=None):
        original(self, args, namespace)
        raise _Parsed()

    ap.ArgumentParser.parse_args = parse_then_stop
    saved_argv, saved_path = list(sys.argv), list(sys.path)
    try:
        for s in STAGES:
            for c in s["commands"]:
                script = os.path.join(HERE, c[0])
                if not os.path.isfile(script):
                    failures.append("%s: missing %s" % (s["key"], c[0]))
                    continue
                src = open(script, encoding="utf-8").read()
                if "argparse" not in src:
                    if len(c) > 1:
                        failures.append("%s: %s takes no arguments" % (s["key"], c[0]))
                    continue
                sys.argv = [script] + c[1:]
                sys.path[:] = [os.path.dirname(script), HERE] + saved_path
                try:
                    runpy.run_path(script, run_name="__main__")
                    failures.append("%s: %s never parsed its arguments" % (s["key"], c[0]))
                except _Parsed:
                    pass
                except SystemExit as e:
                    failures.append("%s: %s rejected its arguments (exit %s)"
                                    % (s["key"], c[0], e.code))
    finally:
        ap.ArgumentParser.parse_args = original
        sys.argv, sys.path[:] = saved_argv, saved_path
    return failures


def run_all(start):
    recorded = os.path.join(HERE, "results", "recorded_v1")
    if not os.path.exists(recorded):
        print("keeping the retained results in results/recorded_v1")
        shutil.copytree(os.path.join(HERE, RV), recorded)
    logs = os.path.join(HERE, "results", "rerun_logs")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(os.path.join(HERE, "regenerated", "summaries"), exist_ok=True)
    for sub in ("tables", "figures", "manuscript"):
        os.makedirs(os.path.join(HERE, "regenerated", sub), exist_ok=True)
    for i, s in enumerate(STAGES, 1):
        if i < start:
            continue
        for j, c in enumerate(s["commands"]):
            log = os.path.join(logs, "%02d_%s_%d.log" % (i, s["key"], j))
            print("[%d/%d] %s" % (i, len(STAGES), shell(c)), flush=True)
            began = time.time()
            with open(log, "w", encoding="utf-8") as fh:
                code = subprocess.call([sys.executable] + c, cwd=HERE, stdout=fh,
                                       stderr=subprocess.STDOUT)
            print("       exit %d after %.0f s, log %s" % (code, time.time() - began,
                                                          os.path.relpath(log, HERE)))
            if code:
                return code
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--from-stage", type=int, default=1,
                        help="with --run, resume at this stage number")
    args = parser.parse_args()
    if args.list:
        print(listing())
        return 0
    if args.check:
        failures = check_commands()
        for f in failures:
            print("FAIL: " + f)
        n = sum(len(s["commands"]) for s in STAGES)
        print("%d of %d commands parse" % (n - len(failures), n))
        return 1 if failures else 0
    return run_all(args.from_stage)


if __name__ == "__main__":
    sys.exit(main())
