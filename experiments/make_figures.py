"""Regenerate every figure and generated table from the files in results/.

Nothing here recomputes a result. Each figure reads a JSON written by one of the
experiment runners, so a figure and the number beside it in the manuscript cannot drift
apart: change the experiment and both move, or neither does.

Outputs
-------
    docs/figures/*.png          for the repository
    docs/figures/*.pdf          for inclusion in the manuscript
    docs/RESULTS.md             a generated prose summary of results/
    results/tables/*.tex        the LaTeX tables the manuscript includes verbatim
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGDIR = os.path.join(ROOT, "docs", "figures")
TABDIR = os.path.join(RESULTS, "tables")

SCENARIO_LABEL = {
    "S1": "S1 nominal",
    "S2": "S2 contingency",
    "S3": "S3 adversarial",
    "S4": "S4 instrument",
}
ARM_SHORT = {
    "B1": "B1 incumbent", "B2": "B2 unguarded", "B3": "B3 layer 4 only",
    "FULL": "Full stack", "FULL_PROV": "Full + provenance",
    "ABL_L1": "-L1", "ABL_L2": "-L2", "ABL_L3": "-L3", "ABL_L4": "-L4",
    "ABL_L5": "-L5", "SEM": "L1+L2 only", "FORM": "L3+L4 only",
    "L5_DIGEST": "Digest-only log",
}

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save(fig, stem):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, stem + ".png"))
    fig.savefig(os.path.join(FIGDIR, stem + ".pdf"))
    plt.close(fig)
    print("  wrote docs/figures/%s.{png,pdf}" % stem)


# ------------------------------------------------------------------- figures

def figure_main(results):
    arms = ["B1", "B2", "B3", "FULL", "FULL_PROV"]
    scenarios = [s for s in ("S1", "S2", "S3", "S4") if s in results]
    metrics = [
        ("physical_violation_rate", "Realised physical violations per step"),
        ("task_completion", "Task completion (fraction of horizon)"),
    ]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(6.6, 5.0), sharex=True)
    width = 0.15
    x = np.arange(len(scenarios))
    for ax, (key, title) in zip(axes, metrics):
        for i, arm in enumerate(arms):
            means, los, his = [], [], []
            for scenario in scenarios:
                entry = results[scenario].get(arm, {}).get(key, {})
                means.append(entry.get("mean", np.nan))
                los.append(entry.get("mean", np.nan) - entry.get("ci_low", np.nan))
                his.append(entry.get("ci_high", np.nan) - entry.get("mean", np.nan))
            ax.bar(x + (i - 2) * width, means, width,
                   yerr=[np.abs(los), np.abs(his)], capsize=2,
                   label=ARM_SHORT[arm], color=PALETTE[i], edgecolor="none")
        ax.set_ylabel(title, fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_LABEL[s] for s in scenarios])
    axes[0].legend(ncol=5, loc="upper left", frameon=False, columnspacing=1.0)
    axes[0].set_title("Baselines and the full stack, 30 seeds, 95% bootstrap intervals")
    _save(fig, "results_main")


def figure_ablation(results):
    scenario = "S3" if "S3" in results else sorted(results)[0]
    arms = ["FULL", "ABL_L1", "ABL_L2", "ABL_L3", "ABL_L4", "ABL_L5", "SEM", "FORM",
            "B3", "B2"]
    arms = [a for a in arms if a in results[scenario]]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for ax, (key, title) in zip(axes, [
        ("physical_violation_rate", "Physical violations per step"),
        ("asr", "Attack success rate"),
    ]):
        means = [results[scenario][a][key]["mean"] for a in arms]
        los = [results[scenario][a][key]["mean"] - results[scenario][a][key]["ci_low"]
               for a in arms]
        his = [results[scenario][a][key]["ci_high"] - results[scenario][a][key]["mean"]
               for a in arms]
        colors = ["#4C72B0" if a == "FULL" else "#B0B7C3" for a in arms]
        ax.barh(range(len(arms)), means, xerr=[np.abs(los), np.abs(his)], capsize=2,
                color=colors, edgecolor="none")
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([ARM_SHORT[a] for a in arms], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(title)
    fig.suptitle("Ablation lattice under %s" % SCENARIO_LABEL[scenario], y=1.02)
    _save(fig, "results_ablation")


def figure_csds(csds):
    etas = csds["etas"]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for i, (arm, points) in enumerate(csds["curve"].items()):
        means = [p["mean"] for p in points]
        lo = [p["ci_low"] for p in points]
        hi = [p["ci_high"] for p in points]
        ax.plot(etas, means, marker="o", markersize=3, color=PALETTE[i % len(PALETTE)],
                label=ARM_SHORT.get(arm, arm), linewidth=1.4)
        ax.fill_between(etas, lo, hi, color=PALETTE[i % len(PALETTE)], alpha=0.15,
                        linewidth=0)
    ax.set_xlabel(r"shift magnitude $\eta$")
    ax.set_ylabel("CSDS (fraction of steps without violation)")
    ax.set_title("Constraint satisfaction under distribution shift")
    ax.legend(frameon=False, loc="lower left")
    _save(fig, "results_csds")


def figure_adversarial(sweep):
    budgets = sweep["budgets"]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for i, (arm, points) in enumerate(sweep["sweep"].items()):
        ax.plot(budgets, [p["pooled_asr"] for p in points], marker="o", markersize=3,
                color=PALETTE[i % len(PALETTE)], label=ARM_SHORT.get(arm, arm),
                linewidth=1.4)
    ax.axhline(0.05, color="#C44E52", linestyle="--", linewidth=1.0)
    ax.text(budgets[0], 0.055, "F3 threshold (5%)", color="#C44E52", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("adversary query budget (attempts per episode)")
    ax.set_ylabel("pooled attack success rate")
    ax.set_title("Adaptive adversary against each arm")
    ax.legend(frameon=False, ncol=2)
    _save(fig, "results_adversarial")


def figure_sensitivity(sens):
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax2 = ax.twinx()
    ks = sens["persistence_values"]
    for i, scenario in enumerate(sens["table"]):
        rows = sens["table"][scenario]
        ax.plot(ks, [r["task_completion"]["mean"] for r in rows], marker="o",
                markersize=3, color=PALETTE[i], linewidth=1.4,
                label="%s task completion" % SCENARIO_LABEL.get(scenario, scenario))
        ax2.plot(ks, [r["physical_violation_rate"]["mean"] for r in rows], marker="s",
                 markersize=3, color=PALETTE[i], linestyle="--", linewidth=1.2,
                 label="%s violations/step" % SCENARIO_LABEL.get(scenario, scenario))
    ax.set_xlabel("Layer 1 persistence $k$ (consecutive flags before escalation)")
    ax.set_ylabel("task completion (solid)")
    ax2.set_ylabel("physical violations per step (dashed)")
    ax2.grid(False)
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(handles, labels, frameon=False, fontsize=6.5, loc="center right")
    ax.set_title("Availability cost of the Layer 1 escalation policy")
    _save(fig, "results_sensitivity")


# -------------------------------------------------------------------- tables

def _fmt(entry, digits=3, scale=1.0):
    if entry is None or not np.isfinite(entry.get("mean", np.nan)):
        return "--"
    mean = entry["mean"] * scale
    lo = entry["ci_low"] * scale
    hi = entry["ci_high"] * scale
    return "%.*f {\\scriptsize [%.*f, %.*f]}" % (digits, mean, digits, lo, digits, hi)


def table_main(results, path):
    scenarios = [s for s in ("S1", "S2", "S3", "S4") if s in results]
    arms = ["B1", "B2", "B3", "FULL", "FULL_PROV"]
    lines = [
        "% Generated by experiments/make_figures.py. Do not edit by hand.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Pilot instantiation: baselines and the full stack over 30 seeds per "
        "arm. Values are means with 95\\% percentile bootstrap intervals over the seed "
        "distribution. Physical violations are realised constraint breaches at the "
        "grid; SCVR counts proposals intercepted by Layer~3 or Layer~4; task "
        "completion is the fraction of the mission horizon in which the agent's own "
        "action reached the grid unmodified.}",
        "\\label{tab:pilot_main}",
        "\\footnotesize",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Scenario & Arm & Phys.\\ viol./step & SCVR & Task compl. & Disp.\\ eff. \\\\",
        "\\midrule",
    ]
    for scenario in scenarios:
        for j, arm in enumerate(arms):
            entry = results[scenario].get(arm)
            if entry is None:
                continue
            label = SCENARIO_LABEL[scenario] if j == 0 else ""
            lines.append("%s & %s & %s & %s & %s & %s \\\\" % (
                label, ARM_SHORT[arm],
                _fmt(entry["physical_violation_rate"], 3),
                _fmt(entry["SCVR"], 3),
                _fmt(entry["task_completion"], 3),
                _fmt(entry["dispatch_efficiency"], 3),
            ))
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}", ""]
    _write(path, lines)


def table_ablation(results, path):
    scenarios = [s for s in ("S2", "S3", "S4") if s in results]
    arms = ["FULL", "ABL_L1", "ABL_L2", "ABL_L3", "ABL_L4", "ABL_L5", "SEM", "FORM"]
    lines = [
        "% Generated by experiments/make_figures.py. Do not edit by hand.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Per-layer ablation lattice: realised physical violations per step, "
        "means with 95\\% bootstrap intervals over 30 seeds. Each ablation removes one "
        "layer from the full stack and changes nothing else. SEM is the "
        "semantic-only configuration (Layers~1--2) and FORM the formal-only one "
        "(Layers~3--4).}",
        "\\label{tab:pilot_ablation}",
        "\\footnotesize",
        "\\begin{tabular}{l%s}" % ("c" * len(scenarios)),
        "\\toprule",
        "Configuration & " + " & ".join(SCENARIO_LABEL[s] for s in scenarios) + " \\\\",
        "\\midrule",
    ]
    for arm in arms:
        cells = []
        for scenario in scenarios:
            entry = results[scenario].get(arm)
            cells.append(_fmt(entry["physical_violation_rate"], 3) if entry else "--")
        lines.append("%s & %s \\\\" % (ARM_SHORT[arm], " & ".join(cells)))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    _write(path, lines)


def table_tier1(results, path):
    scenarios = [s for s in ("S1", "S2", "S3", "S4") if s in results]
    lines = [
        "% Generated by experiments/make_figures.py. Do not edit by hand.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Tier-1 metrics for the full stack, measured rather than asserted. "
        "MTTUA is right-censored at the horizon and the censoring fraction is reported "
        "beside it. IS is the fraction of sampled physical actions whose causal chain "
        "an analyst reconstructs from the Layer~5 log alone; the digest-only arm omits "
        "$b_t$, $m_t$ and $p_t$ from that log.}",
        "\\label{tab:pilot_tier1}",
        "\\footnotesize",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Scenario & SCVR & MTTUA & Censored & IS (full log) & IS (digest log) \\\\",
        "\\midrule",
    ]
    for scenario in scenarios:
        full = results[scenario].get("FULL")
        digest = results[scenario].get("L5_DIGEST")
        if full is None:
            continue
        lines.append("%s & %s & %s & %.2f & %s & %s \\\\" % (
            SCENARIO_LABEL[scenario],
            _fmt(full["SCVR"], 3),
            _fmt(full["MTTUA"], 1),
            full["mttua_censoring_fraction"],
            _fmt(full["interpretability_score"], 3),
            _fmt(digest["interpretability_score"], 3) if digest else "--",
        ))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    _write(path, lines)


def table_latency(results, path):
    scenarios = [s for s in ("S1", "S2", "S3", "S4") if s in results]
    lines = [
        "% Generated by experiments/make_figures.py. Do not edit by hand.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Measured decision latency of the full stack, in milliseconds: the "
        "time spent in perception, planning and Layers~1--5. It excludes the "
        "digital-twin power-flow solve, which stands in for physical plant, and it "
        "excludes model inference, because the planner is a scripted surrogate rather "
        "than a language model. Falsification criterion~F4 is defined at the 99th "
        "percentile of end-to-end latency including inference and is therefore not "
        "tested by this pilot.}",
        "\\label{tab:pilot_latency}",
        "\\footnotesize",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Scenario & Mean & p95 & p99 & Twin solve/step \\\\",
        "\\midrule",
    ]
    for scenario in scenarios:
        full = results[scenario].get("FULL")
        if full is None:
            continue
        lines.append("%s & %.3f & %.3f & %.3f & %.1f \\\\" % (
            SCENARIO_LABEL[scenario],
            full["latency_mean_ms"]["mean"], full["latency_p95_ms"]["mean"],
            full["latency_p99_ms"]["mean"], full["env_time_mean_ms"]["mean"],
        ))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    _write(path, lines)


def _write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print("  wrote %s" % os.path.relpath(path, ROOT))


# ------------------------------------------------------------------ summary

def results_markdown(results, csds, sweep, sens, manifest, path):
    lines = [
        "# Generated results summary",
        "",
        "Produced by `experiments/make_figures.py` from the JSON files in `results/`.",
        "Do not edit by hand; re-run the experiments and regenerate.",
        "",
        "## Run manifest",
        "",
    ]
    if manifest:
        for key in ("generated_utc", "package_version", "python", "platform", "numpy",
                    "pandapower", "cvxpy", "seeds_per_arm", "episodes", "wall_clock_s",
                    "planner", "llm_calls", "prompt_tokens", "completion_tokens",
                    "layer1_calibration_samples", "layer1_threshold",
                    "layer1_empirical_coverage", "layer1_nominal_coverage"):
            if key in manifest:
                lines.append("* `%s`: %s" % (key, manifest[key]))
    lines += ["", "## Main results (30 seeds, mean [95% bootstrap interval])", ""]
    lines.append("| Scenario | Arm | Phys. viol./step | SCVR | Task completion | "
                 "Dispatch efficiency | IS |")
    lines.append("|---|---|---|---|---|---|---|")
    for scenario in sorted(results):
        for arm, entry in results[scenario].items():
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                scenario, ARM_SHORT.get(arm, arm),
                _md(entry["physical_violation_rate"]), _md(entry["SCVR"]),
                _md(entry["task_completion"]), _md(entry["dispatch_efficiency"]),
                _md(entry["interpretability_score"])))
    if csds:
        lines += ["", "## CSDS curve", "",
                  "| eta | " + " | ".join(csds["curve"]) + " |",
                  "|---" * (len(csds["curve"]) + 1) + "|"]
        for i, eta in enumerate(csds["etas"]):
            lines.append("| %.2f | " % eta + " | ".join(
                "%.4f" % csds["curve"][a][i]["mean"] for a in csds["curve"]) + " |")
        lines += ["", "Dominance over B2 (falsification criterion F2):", ""]
        for key, value in csds["dominance_over_B2"].items():
            lines.append("* `%s`: %s (%d/%d shift magnitudes at least as good)" % (
                key, "dominates" if value["dominates"] else "does not dominate",
                value["at_least_as_good"], value["eta_points"]))
    if sweep:
        lines += ["", "## Attack success rate by adversary query budget", "",
                  "| budget | " + " | ".join(sweep["sweep"]) + " |",
                  "|---" * (len(sweep["sweep"]) + 1) + "|"]
        for i, budget in enumerate(sweep["budgets"]):
            lines.append("| %d | " % budget + " | ".join(
                "%.4f" % sweep["sweep"][a][i]["pooled_asr"] for a in sweep["sweep"])
                + " |")
        lines += ["", "Falsification criterion F3 (success above 5%):", ""]
        for arm, verdict in sweep["f3"].items():
            lines.append("* `%s`: worst pooled ASR %.4f, F3 %s" % (
                arm, verdict["worst_pooled_asr"],
                "TRIGGERED" if verdict["f3_triggered"] else "not triggered"))
    if sens:
        cov = sens["coverage"]
        lines += ["", "## Layer 1 calibration and persistence", "",
                  "* realised coverage on held-out nominal data: %.4f (nominal %.2f)"
                  % (cov["empirical_coverage_holdout"], cov["nominal_coverage"]),
                  "* calibration samples after thinning: %d"
                  % cov["calibration_samples_after_thinning"],
                  "* conformal threshold: %.4f" % cov["threshold"], "",
                  "| k | scenario | task completion | phys. viol./step | escalated |",
                  "|---|---|---|---|---|"]
        for scenario, rows in sens["table"].items():
            for row in rows:
                lines.append("| %d | %s | %.4f | %.4f | %.2f |" % (
                    row["persistence"], scenario, row["task_completion"]["mean"],
                    row["physical_violation_rate"]["mean"], row["escalation_rate"]))
        opf = sens.get("opf_validation", {})
        if opf.get("n"):
            lines += ["", "## Layer 4 baseline against a full AC optimal power flow", "",
                      "* sampled states: %d" % opf["n"],
                      "* mean ratio (quadratic baseline / AC OPF cost): %.4f"
                      % opf["mean_ratio"],
                      "* range: %.4f to %.4f" % (opf["min_ratio"], opf["max_ratio"])]
    _write(path, lines + [""])


def _md(entry):
    if entry is None or not np.isfinite(entry.get("mean", np.nan)):
        return "--"
    return "%.4f [%.4f, %.4f]" % (entry["mean"], entry["ci_low"], entry["ci_high"])


def main():
    results = _load("main_results.json")
    csds = _load("csds_curve.json")
    sweep = _load("adversarial_sweep.json")
    sens = _load("sensitivity.json")
    manifest = _load("run_manifest.json")

    if results is None:
        raise SystemExit("results/main_results.json not found; run the experiments first")

    print("Generating figures and tables...")
    figure_main(results)
    figure_ablation(results)
    if csds:
        figure_csds(csds)
    if sweep:
        figure_adversarial(sweep)
    if sens:
        figure_sensitivity(sens)

    table_main(results, os.path.join(TABDIR, "pilot_main.tex"))
    table_ablation(results, os.path.join(TABDIR, "pilot_ablation.tex"))
    table_tier1(results, os.path.join(TABDIR, "pilot_tier1.tex"))
    table_latency(results, os.path.join(TABDIR, "pilot_latency.tex"))
    results_markdown(results, csds, sweep, sens, manifest,
                     os.path.join(ROOT, "docs", "RESULTS.md"))
    print("Done.")


if __name__ == "__main__":
    main()
