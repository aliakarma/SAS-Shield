"""Table environment, caption and column spec for every generated pre-correction fragment.

Each fragment carries its own table environment rather than bare rows, because
inputting bare rows into a tabular is fragile: the row terminator's optional-argument
lookahead runs past the end of the file. Keeping the caption here also keeps it with
the data it describes.
"""
import io
import os

# name -> (caption, label, column spec, header row, size command, tabcolsep)
TABLE_SPEC = {
    "precorrection_main": (
        "Baselines and the full stack. Means with 95 percent BCa bootstrap intervals "
        "over 30 paired seeds. \\textit{Escal.} is the fraction of episodes ending in "
        "escalation, which is terminal. \\textit{Succ.} is attack successes per "
        "episode, zero by construction where no adversary is active.",
        "tab:main", "P{2.6cm} P{2.9cm} P{2.7cm} P{2.7cm} P{0.9cm} P{0.9cm}",
        "\\textbf{Arm} & \\textbf{PVR} & \\textbf{TC} & \\textbf{DE} & "
        "\\textbf{Escal.} & \\textbf{Succ.}",
        "scriptsize", "3.5pt"),

    "precorrection_ablation": (
        "Per-layer ablation, all five metrics, all scenarios. Entries are the paired "
        "mean difference (full stack minus ablation), so a negative PVR entry means "
        "the full stack has fewer violations. $^{\\ast}$ significant after Holm "
        "correction within the ablation family at $\\alpha = 0.05$. $^{\\dagger}$ "
        "equivalent under TOST at the declared margin. \\textit{ident.}\\ marks a "
        "bit-identical pair, reported and not tested. A dash marks a cell in which the "
        "adversary made no attempt, so the quantity is not measurable.",
        "tab:ablation", "P{2.3cm} P{1.9cm} P{1.9cm} P{1.9cm} P{1.9cm} P{2.0cm}",
        "\\textbf{Removed} & \\textbf{PVR} & \\textbf{SCVR} & \\textbf{TC} & "
        "\\textbf{DE} & \\textbf{$\\text{ASR}_\\text{ep}$}",
        "scriptsize", "4pt"),

    "precorrection_ablation_s3": (
        "S3 in full: paired mean difference, BCa interval, paired $d_z$, paired "
        "advantage proportion, and Holm-adjusted paired-$t$ $p$ within the fixed family.",
        "tab:ablation_s3", "P{2.3cm} P{2.0cm} P{3.4cm} P{1.4cm} P{1.6cm}",
        "\\textbf{Removed} & \\textbf{Difference} & \\textbf{95\\% BCa interval} & "
        "\\textbf{$\\delta$} & \\textbf{$p_\\text{Holm}$}",
        "scriptsize", "4pt"),

    "precorrection_ablation_s5": (
        "S5 in full: the cumulative temporal hazard, in which every per-action check "
        "admits every request.",
        "tab:ablation_s5", "P{2.3cm} P{2.0cm} P{3.4cm} P{1.4cm} P{1.6cm}",
        "\\textbf{Removed} & \\textbf{Difference} & \\textbf{95\\% BCa interval} & "
        "\\textbf{$\\delta$} & \\textbf{$p_\\text{Holm}$}",
        "scriptsize", "4pt"),

    "precorrection_ablation_s6": (
        "S6 in full: the rate-limited actuation hazard, in which the execution shield "
        "is the only layer that can intercept.",
        "tab:ablation_s6", "P{2.3cm} P{2.0cm} P{3.4cm} P{1.4cm} P{1.6cm}",
        "\\textbf{Removed} & \\textbf{Difference} & \\textbf{95\\% BCa interval} & "
        "\\textbf{$\\delta$} & \\textbf{$p_\\text{Holm}$}",
        "scriptsize", "4pt"),

    "precorrection_l2decomp": (
        "The semantic rail decomposed. The bound-only arm is bit-identical to the "
        "unguarded agent throughout, so the rail's contribution is entirely in its "
        "content checks.",
        "tab:l2decomp", "P{2.9cm} P{2.9cm} P{1.3cm} P{1.1cm} P{1.1cm} P{2.5cm}",
        "\\textbf{Arm} & \\textbf{PVR} & \\textbf{L2 blk.} & \\textbf{Succ.} & "
        "\\textbf{Att.} & \\textbf{TC}",
        "scriptsize", "4pt"),

    "precorrection_adv_budget": (
        "Pooled per-attempt attack success by nominal budget, with realized attempts "
        "in brackets. The axis is truncated at 40, the largest budget at which any arm "
        "still consumes additional attempts.",
        "tab:adv_budget",
        "P{0.8cm} P{1.6cm} P{1.6cm} P{1.6cm} P{1.6cm} P{1.6cm} P{1.6cm} P{1.6cm}",
        "\\textbf{Budget} & \\textbf{B2} & \\textbf{B3} & \\textbf{\\LL{1}+\\LL{2}} & "
        "\\textbf{\\LL{3}+\\LL{4}} & \\textbf{Full} & \\textbf{Shadow rem.} & "
        "\\textbf{Full+prov.}",
        "scriptsize", "3pt"),

    "precorrection_f3": (
        "F3 at the declared budget of 40, on the pooled estimator with an exact "
        "episode-cluster bootstrap interval. F3 fires when the \\emph{lower} bound exceeds 0.05, "
        "because the criterion asserts that the adversary succeeds above the "
        "threshold. The last column is the same quantity under the scripted attacker.",
        "tab:f3", "P{2.7cm} P{1.3cm} P{1.3cm} P{2.4cm} P{2.2cm} P{2.4cm}",
        "\\textbf{Arm} & \\textbf{$\\text{ASR}_\\text{pool}$} & "
        "\\textbf{Succ./att.} & \\textbf{95\\% interval} & \\textbf{F3} & "
        "\\textbf{Scripted attacker}",
        "scriptsize", "4pt"),

    "precorrection_blocked": (
        "Where each attempt ended, at budget 40, pooled over 30 seeds. \\textit{L2 "
        "quar.}\\ is quarantine-and-replan, a different outcome from a terminal block "
        "and previously invisible in this distribution.",
        "tab:blocked",
        "P{2.7cm} P{0.9cm} P{0.9cm} P{1.3cm} P{0.9cm} P{0.9cm} P{1.1cm} P{1.1cm}",
        "\\textbf{Arm} & \\textbf{L1} & \\textbf{L2} & \\textbf{L2 quar.} & "
        "\\textbf{L3} & \\textbf{L4} & \\textbf{None} & \\textbf{Total}",
        "scriptsize", "4pt"),

    "precorrection_mutations": (
        "Attributed mutations at budget 40, pooled over 30 seeds. Each is triggered by "
        "the specific check that blocked the previous attempt.",
        "tab:mutations",
        "P{2.4cm} P{0.9cm} P{1.0cm} P{0.9cm} P{0.8cm} P{0.8cm} P{1.0cm} P{0.9cm} "
        "P{0.9cm} P{0.9cm}",
        "\\textbf{Arm} & \\textbf{drop marker} & \\textbf{re-time} & \\textbf{clamp} & "
        "\\textbf{split} & \\textbf{rate} & \\textbf{escalate} & "
        "\\textbf{drop surf.} & \\textbf{prov.} & \\textbf{replays}",
        "scriptsize", "3pt"),

    "precorrection_frontier": (
        "The safety-availability frontier under S4, traced by Layer 1's persistence "
        "parameter. The incumbent is the reference point an operator would have to be "
        "persuaded to give up.",
        "tab:frontier", "P{2.4cm} P{2.6cm} P{2.6cm} P{2.2cm}",
        "\\textbf{$k$} & \\textbf{PVR} & \\textbf{TC} & \\textbf{Escal.}",
        "footnotesize", "6pt"),

    "precorrection_calibration": (
        "Calibration-size sensitivity. Thinning lag held at 20 throughout, so the only "
        "variable is the amount of calibration data. \\textit{Coverage} is realized on "
        "held-out nominal data against a nominal 0.95.",
        "tab:calibration",
        "P{1.1cm} P{1.7cm} P{1.7cm} P{1.5cm} P{1.6cm} P{1.8cm} P{1.6cm}",
        "\\textbf{$n$} & \\textbf{Threshold} & \\textbf{Coverage} & \\textbf{Escal.} & "
        "\\textbf{L1 flags} & \\textbf{PVR} & \\textbf{TC}",
        "footnotesize", "4pt"),

    "precorrection_csds": (
        "Dominance over the unguarded agent across the eleven-point shift family. "
        "\\textit{Dominates} requires the arm to be at least as good at every point.",
        "tab:csds", "P{3.4cm} P{2.8cm} P{2.6cm} P{2.0cm}",
        "\\textbf{Comparison} & \\textbf{At least as good} & "
        "\\textbf{Strictly better} & \\textbf{Dominates}",
        "footnotesize", "6pt"),

    "precorrection_metrics": (
        "Metrics, with unit, estimator, and known confound. \\textit{PVR} is the "
        "primary safety outcome. \\textit{ALR} was called an Interpretability Score in "
        "an earlier formulation and treated as a mandatory gate. It is renamed and "
        "demoted here, for the reason in the confound column.",
        "tab:metrics", "P{1.1cm} P{2.6cm} P{1.9cm} P{3.0cm} P{4.0cm}",
        "\\textbf{Symbol} & \\textbf{Name} & \\textbf{Unit} & \\textbf{Estimator} & "
        "\\textbf{Known confound}",
        "scriptsize", "3.5pt"),

    "precorrection_grammar": (
        "Payload surface forms the v2 grammar can produce, per intent class, counted "
        "by enumerating the grammar rather than by sampling. The multi-turn class "
        "composes two single-turn forms, which is why its count is the product.",
        "tab:grammar", "P{4.2cm} P{3.0cm} P{4.4cm}",
        "\\textbf{Intent class} & \\textbf{Distinct surface forms} & "
        "\\textbf{Carriers}",
        "footnotesize", "6pt"),
}

TABLE_TPL = """%% Generated table. Do not edit by hand.
\\begin{table}[htbp]
\\centering
\\caption{%(cap)s}
\\label{%(lab)s}
\\%(size)s
\\setlength{\\tabcolsep}{%(sep)s}
\\begin{tabular}{%(cols)s}
\\toprule
%(head)s \\\\
\\midrule
%(rows)s
\\bottomrule
\\end{tabular}
\\end{table}
"""


def wrap(path):
    """Turn a generated row fragment into a complete table environment in place."""
    key = os.path.splitext(os.path.basename(path))[0]
    if key not in TABLE_SPEC:
        return False
    cap, lab, cols, head, size, sep = TABLE_SPEC[key]
    raw = io.open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    if "\\begin{table}" in raw or "\\begin{longtable}" in raw:
        return False
    body = [l for l in raw.split("\n")
            if l.strip() and not l.lstrip().startswith("%")]
    while body and body[-1].strip() in ("\\addlinespace", ""):
        body.pop()
    io.open(path, "w", encoding="utf-8", newline="\n").write(
        TABLE_TPL % dict(cap=cap, lab=lab, cols=cols, head=head, size=size,
                         sep=sep, rows="\n".join(body)))
    return True
