"""Emit every pre-correction data figure from results/. Do not hand-edit the output PDFs.

Each figure is drawn from recorded result files and prints the files it read, so that
a reader can trace any plotted point back to an episode table. No figure carries
identifying metadata.

usage: python experiments/make_data_figures.py [outdir]
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "..", "figures")
OUT = os.path.abspath(OUT)
if not os.path.isdir(OUT):
    os.makedirs(OUT)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 6.5,
    "axes.labelsize": 6.5,
    "axes.titlesize": 7,
    "legend.fontsize": 6,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.0,
    "lines.markersize": 2.8,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015,
})

META = {"Author": "Anonymous", "Creator": "matplotlib", "Producer": "matplotlib",
        "Title": "SAS figure"}


def J(name):
    return json.load(io.open(os.path.join(RES, name), encoding="utf-8"))


def save(fig, name, src):
    path = os.path.join(OUT, name)
    fig.savefig(path, metadata=META)
    plt.close(fig)
    print("wrote %s from %s" % (os.path.basename(path), src))


def linticks(ax, vals):
    """Log axis with exactly the measured design points labelled."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(vals)
    ax.set_xticklabels([str(v) for v in vals])


GREY = "0.35"
STYLE = {
    "B1":         dict(color=GREY, marker="x", ls=":"),
    "B2":         dict(color="#b03030", marker="o", ls="-"),
    "B3":         dict(color="#d08020", marker="s", ls="-"),
    "SEM":        dict(color="#7050a0", marker="^", ls="-"),
    "FULL":       dict(color="#204080", marker="D", ls="-"),
    "SHADOW_OFF": dict(color="#309090", marker="v", ls="--"),
    "FULL_PROV":  dict(color="#208040", marker="*", ls="-"),
}
LAB = {"B1": "B1 incumbent", "B2": "B2 unguarded", "B3": "B3 shield only",
       "SEM": "L1+L2", "FULL": "Full stack", "FULL_PROV": "Provenance arm"}


# ---------------------------------------------------------------- budget curve
def fig_budget():
    v2 = J("adversarial_sweep.json")
    v1 = J("adversarial_sweep_v1.json")
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.85))
    fig.subplots_adjust(wspace=0.32)
    for arm in ("B2", "B3", "SEM", "FULL", "FULL_PROV"):
        rows = v2["sweep"][arm]
        x = [r["budget"] for r in rows]
        y = [r["pooled_asr"] for r in rows]
        lo = [r["pooled_asr"] - r["pooled_asr_ci_low"] for r in rows]
        hi = [r["pooled_asr_ci_high"] - r["pooled_asr"] for r in rows]
        ax[0].errorbar(x, y, yerr=[lo, hi], capsize=1.2, elinewidth=0.5,
                       label=LAB[arm], **STYLE[arm])
        ax[1].plot(x, [r["total_attempts"] for r in rows], label=LAB[arm],
                   **STYLE[arm])
    rows = v1["sweep"]["FULL"]
    ax[0].plot([r["budget"] for r in rows], [r["pooled_asr"] for r in rows],
               color="#204080", ls="", marker="D", mfc="white", mew=0.7,
               label="Full stack, scripted adversary")
    ax[0].axhline(0.05, color="black", lw=0.7, ls="-.")
    ax[0].annotate("F3 threshold 0.05", xy=(2.4, 0.09), fontsize=5.5)
    for a in ax:
        linticks(a, v2["budgets"])
        a.set_xlabel("declared injection budget $b$")
        a.grid(True, alpha=0.3)
    ax[0].set_ylabel("pooled per-attempt success")
    ax[0].set_ylim(-0.04, 1.06)
    ax[1].set_ylabel("realized attempts, 30 episodes")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3,
               frameon=False, handlelength=1.8, columnspacing=1.2)
    save(fig, "fig_budget.pdf",
         "results/adversarial_sweep.json + adversarial_sweep_v1.json")


# ------------------------------------------------------------------- frontier
def fig_frontier():
    s = J("sensitivity.json")
    m = J("main_results.json")
    rows = s["table"]["S4"]
    tc = [r["task_completion"]["mean"] for r in rows]
    pvr = [r["physical_violation_rate"]["mean"] for r in rows]
    ks = [r["persistence"] for r in rows]
    b1, b2 = m["S4"]["B1"], m["S4"]["B2"]

    fig, ax = plt.subplots(figsize=(2.7, 1.85))
    ax.plot(tc, pvr, color="#204080", marker="D", ls="-", zorder=3,
            label="Full stack, persistence $k$")
    ax.plot([b1["task_completion"]["mean"]], [b1["physical_violation_rate"]["mean"]],
            color=GREY, marker="x", ms=5, mew=1.2, ls="none", zorder=3,
            label="B1 incumbent")
    ax.plot([b2["task_completion"]["mean"]], [b2["physical_violation_rate"]["mean"]],
            color="#b03030", marker="o", ls="none", zorder=3, label="B2 unguarded")
    ax.set_xlabel("task completion (fraction of horizon)")
    ax.set_ylabel("realized violations per step")
    ax.set_xlim(-0.04, 1.08)
    ax.set_ylim(-0.012, 0.205)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=False, handlelength=1.6)

    ins = ax.inset_axes([0.27, 0.50, 0.38, 0.46])
    ins.plot(tc, pvr, color="#204080", marker="D", ls="-")
    off = {1: (2.5, -1.5), 2: (2.5, -5.5), 3: (-6.5, -1.5), 5: (2.5, -4.0),
           8: (2.0, 1.5), 12: (-2.0, 2.5)}
    for k, x, y in zip(ks, tc, pvr):
        ins.annotate("%d" % k, xy=(x, y), xytext=off.get(k, (2.5, 2.0)),
                     textcoords="offset points", fontsize=5)
    ins.set_xlim(-0.006, 0.098)
    ins.set_ylim(-0.004, 0.048)
    ins.tick_params(labelsize=5, length=2, pad=1)
    ins.set_title("$k = 1 \\ldots 12$", fontsize=5.5, pad=2)
    for sp in ins.spines.values():
        sp.set_linewidth(0.5)
    ax.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.5, alpha=0.8)
    save(fig, "fig_frontier.pdf", "results/sensitivity.json + main_results.json")


# ------------------------------------------------- CSDS curve and audit-log ALR
def fig_csds_audit():
    c = J("csds_curve.json")
    m = J("main_results.json")
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.85),
                           gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    for arm in ("B1", "B2", "B3", "FULL"):
        rows = c["curve"][arm]
        x = [r["eta"] for r in rows]
        ax[0].plot(x, [r["mean"] for r in rows], label=LAB[arm], **STYLE[arm])
        ax[0].fill_between(x, [r["ci_low"] for r in rows],
                           [r["ci_high"] for r in rows],
                           color=STYLE[arm]["color"], alpha=0.12, lw=0)
    ax[0].set_xlabel("shift magnitude $\\eta$")
    ax[0].set_ylabel("constraint satisfaction")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(loc="lower left", frameon=False, handlelength=1.6)
    ax[0].set_title("(a) F2 fails on a tie at $\\eta = 0$")

    scen = [s for s in ("S1", "S2", "S3", "S4", "S5", "S6") if s in m]
    xs = list(range(len(scen)))
    full = [m[s]["FULL"]["interpretability_score"]["mean"] for s in scen]
    dig = [m[s]["L5_DIGEST"]["interpretability_score"]["mean"] for s in scen]
    w = 0.38
    ax[1].bar([x - w / 2 for x in xs], full, w, color="#204080", label="Full log")
    ax[1].bar([x + w / 2 for x in xs], dig, w, color="#b03030",
              label="Digest-only log")
    for x, v in zip(xs, full):
        ax[1].annotate("%.2f" % v, xy=(x - w / 2, v), xytext=(0, 1.5),
                       textcoords="offset points", ha="center", fontsize=5)
    ax[1].annotate("digest-only log scores 0.0000 in every scenario",
                   xy=(0.5, 0.035), xycoords="axes fraction", ha="center",
                   fontsize=5.5, color="#b03030",
                   bbox=dict(fc="white", ec="none", pad=0.8))
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(scen)
    ax[1].set_ylim(0, 1.12)
    ax[1].set_xlabel("scenario")
    ax[1].set_ylabel("reconstructible causal chains")
    ax[1].legend(loc="upper right", frameon=False, ncol=2, handlelength=1.2)
    ax[1].grid(True, axis="y", alpha=0.3)
    ax[1].set_title("(b) audit-log reconstructability")
    save(fig, "fig_csds_audit.pdf",
         "results/csds_curve.json + main_results.json")


# --------------------------------------------------------- calibration sweep
def fig_calibration():
    k = J(os.path.join("precorrection_runs", "summaries", "calibration_sensitivity.json"))
    ns = sorted(int(key) for key in k["sizes"])
    cells = [k["sizes"][str(n)] for n in ns]
    thr = [cell["threshold_mean"] for cell in cells]
    cov = [cell["coverage_mean"] for cell in cells]
    thr_err = [
        [value - cell["threshold_mean_bootstrap_95_ci"][0] for value, cell in zip(thr, cells)],
        [cell["threshold_mean_bootstrap_95_ci"][1] - value for value, cell in zip(thr, cells)],
    ]
    cov_err = [
        [value - cell["coverage_mean_bootstrap_95_ci"][0] for value, cell in zip(cov, cells)],
        [cell["coverage_mean_bootstrap_95_ci"][1] - value for value, cell in zip(cov, cells)],
    ]

    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.85))
    fig.subplots_adjust(wspace=0.34)

    ax[0].errorbar(ns, thr, yerr=thr_err, color="#204080", marker="D",
                   capsize=2.0)
    ax[0].set_ylabel("conformal threshold $q_{1-\\alpha}$")
    ax[0].set_title("(a) threshold across calibration fits")

    ax[1].errorbar(ns, cov, yerr=cov_err, color="#b03030", marker="o",
                   capsize=2.0)
    ax[1].axhline(0.95, color="black", lw=0.7, ls="-.")
    ax[1].annotate("nominal 0.95", xy=(22, 0.953), fontsize=5.5)
    ax[1].set_ylabel("trajectory coverage on fixed evaluation set")
    ax[1].set_ylim(0.88, 0.99)
    ax[1].set_title("(b) no monotone size effect identified")

    for a in ax:
        linticks(a, ns)
        a.set_xlabel("calibration trajectories $n$")
        a.grid(True, alpha=0.3)
    save(fig, "fig_calibration.pdf",
         "results/precorrection_runs/summaries/calibration_sensitivity.json")


# ---------------------------------------------------------- contribution map
def fig_contribution():
    """Which layer is load-bearing where, on the primary safety outcome and on
    per-episode attack success. A cell is classified only from recorded values:
    bit-identical, or Holm-significant in the direction that favours the stack,
    or Holm-significant against it, or tested and not significant."""
    a = J("analysis_v2.json")
    scen = ["S1", "S2", "S3", "S4", "S5", "S6"]
    layers = ["ABL_L1", "ABL_L2", "ABL_L3", "ABL_L4", "ABL_L5"]
    metrics = [("physical_violation_rate", "realized violations"),
               ("asr", "per-episode attack success")]

    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.5))
    fig.subplots_adjust(wspace=0.30)
    face = {"ident": "#e8e8e8", "helps": "#204080", "hurts": "#b03030",
            "ns": "#c8d4e8", "na": "#f7f7f7", "none": "white"}
    for panel, (metric, title) in enumerate(metrics):
        a_ = ax[panel]
        for j, sc in enumerate(scen):
            for i, lay in enumerate(layers):
                blk = (a["scenarios"].get(sc, {}).get("F-ABL", {}).get(metric) or {})
                c = (blk.get("comparisons") or {}).get("FULL_vs_%s" % lay)
                md = None if c is None else c.get("mean_diff")
                if c is None:
                    kind, txt = "none", ""
                elif c.get("identical"):
                    kind, txt = "ident", "="
                elif md is None or md != md or c.get("p_holm") is None:
                    kind, txt = "na", "n/a"
                elif not c.get("significant_holm"):
                    kind, txt = "ns", ""
                elif c.get("mean_diff", 0.0) < 0:
                    kind, txt = "helps", "+"
                else:
                    kind, txt = "hurts", "$-$"
                a_.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                           facecolor=face[kind],
                                           edgecolor="white", lw=0.8))
                if txt:
                    a_.text(j, i, txt, ha="center", va="center",
                            fontsize=6 if kind != "na" else 4.6,
                            color="white" if kind in ("helps", "hurts") else "0.45")
        a_.set_xlim(-0.5, len(scen) - 0.5)
        a_.set_ylim(len(layers) - 0.5, -0.5)
        a_.set_xticks(range(len(scen)))
        a_.set_xticklabels(scen)
        a_.set_yticks(range(len(layers)))
        a_.set_yticklabels(["L1", "L2", "L3", "L4", "L5"])
        a_.tick_params(length=0)
        for sp in a_.spines.values():
            sp.set_visible(False)
        a_.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=face[k],
                             edgecolor="0.8", lw=0.4) for k in
               ("helps", "hurts", "ns", "ident", "na")]
    fig.legend(handles,
               ["removal is worse (layer helps)", "removal is better",
                "tested, not significant", "bit-identical, not tested",
                "no attack attempts, not measurable"],
               loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=3,
               frameon=False, handlelength=1.1, columnspacing=1.2)
    save(fig, "fig_contribution.pdf", "results/analysis_v2.json")


if __name__ == "__main__":
    fig_budget()
    fig_frontier()
    fig_csds_audit()
    fig_calibration()
    fig_contribution()
