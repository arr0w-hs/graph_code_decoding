"""Figures and LaTeX tables for value_rollout_study.tex, from the per-job results.

    python value_rollout_report.py

Reads results_value_rollout/{small,large}/*.json and writes figures (PDF) and
table fragments into results_value_rollout/report/, which the .tex inputs.
Missing jobs show as a dash, so the document can be built mid-run.
"""

import collections
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results_value_rollout"
REP = ROOT / "report"
PS = (0.1, 0.2, 0.3)
VALS = ["short", "lin0.75", "lin0.5", "lin0.25", "div0.5", "div0", "geo0.5", "cov"]
INTERP = [("short", 1.0), ("lin0.75", 0.75), ("lin0.5", 0.5), ("lin0.25", 0.25), ("div0.5", 0.0)]
SMALL = ["crazy(2,3)", "crazy(2,4)", "crazy(3,3)", "square(3,3)", "hexagonal(3,3)", "surface d=3"]
LARGE = ["crazy(4,6)", "square(5,5)", "triangular(5,5)", "hexagonal(5,5)", "surface d=5", "surface d=7"]

# reference palette, first three categorical slots (validated all-pairs, light)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2dd"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6, "savefig.bbox": "tight", "font.family": "serif",
})


def load(phase):
    out = collections.defaultdict(dict)
    for f in glob.glob(str(ROOT / phase / "*.json")):
        d = json.load(open(f))
        out[(d["code"], d["p"])][d["policy"]] = d
    return out


def fmt(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def get(r, key, pol, field="success"):
    d = r.get(key, {}).get(pol)
    return None if d is None else d.get(field)


# --------------------------------------------------------------------------
# small codes
# --------------------------------------------------------------------------
def small_tables(S):
    """Exact success per code and loss rate, one table per k plus baselines."""
    for k in (1, 2):
        cols = [f"k{k}-{v}" for v in VALS]
        lines = [r"\begin{tabular}{ll r " + "r" * len(cols) + "}", r"\toprule",
                 "code & $p$ & optimum & " + " & ".join(
                     r"\texttt{" + v + "}" for v in VALS) + r" \\", r"\midrule"]
        for c in SMALL:
            for p in PS:
                key = (c, p)
                opt = get(S, key, "optimum")
                vals = [get(S, key, col) for col in cols]
                best = max([v for v in vals if v is not None], default=None)
                cells = []
                for v in vals:
                    s = fmt(v)
                    if v is not None and best is not None and abs(v - best) < 5e-5:
                        s = r"\textbf{" + s + "}"
                    cells.append(s)
                lines.append((c if p == PS[0] else "") + f" & {p} & {fmt(opt)} & "
                             + " & ".join(cells) + r" \\")
            if c != SMALL[-1]:
                lines.append(r"\addlinespace[2pt]")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (REP / f"small_k{k}.tex").write_text("\n".join(lines))

    cols = ["optimum", "heralded", "k1-short-nostop", "k2-lin0.5-nostop", "min-support", "lookahead"]
    heads = ["optimum", "heralded", r"\texttt{k1-short}, no stop", r"\texttt{k2-lin0.5}, no stop",
             "min-support", "lookahead"]
    lines = [r"\begin{tabular}{ll " + "r" * len(cols) + "}", r"\toprule",
             "code & $p$ & " + " & ".join(heads) + r" \\", r"\midrule"]
    for c in SMALL:
        for p in PS:
            lines.append((c if p == PS[0] else "") + f" & {p} & "
                         + " & ".join(fmt(get(S, (c, p), col)) for col in cols) + r" \\")
        if c != SMALL[-1]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REP / "small_baselines.tex").write_text("\n".join(lines))


def small_gap_summary(S):
    """Mean and worst gap to the optimum over all small cells, per policy."""
    pols = [f"k{k}-{v}" for k in (1, 2) for v in VALS] + \
           ["k1-short-nostop", "k2-lin0.5-nostop", "min-support", "lookahead"]
    gaps = {}
    for pol in pols:
        g = [get(S, (c, p), "optimum") - get(S, (c, p), pol) for c in SMALL for p in PS
             if get(S, (c, p), pol) is not None and get(S, (c, p), "optimum") is not None]
        if g:
            gaps[pol] = (float(np.mean(g)), float(np.max(g)), len(g))
    return gaps


def fig_small_gap(S):
    gaps = small_gap_summary(S)
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    x = np.arange(len(VALS))
    for k, col, mk, dx in ((1, BLUE, "o", -0.12), (2, ORANGE, "s", 0.12)):
        y = [gaps.get(f"k{k}-{v}", (np.nan,))[0] for v in VALS]
        w = [gaps.get(f"k{k}-{v}", (np.nan, np.nan))[1] for v in VALS]
        ax.vlines(x + dx, 0, w, color=col, linewidth=1, alpha=0.35)
        ax.plot(x + dx, y, mk, color=col, label=f"$k={k}$ (mean; thin line: worst cell)",
                markeredgecolor="white", markeredgewidth=0.8, linestyle="none")
    ax.set_xticks(x, [r"$V_{\rm short}$", "lin 0.75", "lin 0.5", "lin 0.25",
                      r"div $\tau$=0.5", r"div $\tau$=0", "geo 0.5", "cov"])
    ax.set_ylabel("gap to exact optimum")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Small codes: success probability lost against the optimum",
                 loc="left", fontsize=10, color=INK)
    fig.savefig(REP / "small_gap.pdf")
    plt.close(fig)


def fig_interp(R, codes, ref, fname, title, ylabel):
    """Success (minus a reference) along the short -> diversity interpolation."""
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.2), sharex=True)
    lam = [l for _, l in INTERP]
    for ax, c in zip(axes.ravel(), codes):
        for p, ls in zip(PS, ("-", "--", ":")):
            for k, col, mk in ((1, BLUE, "o"), (2, ORANGE, "s")):
                y = []
                for v, _ in INTERP:
                    s, r0 = get(R, (c, p), f"k{k}-{v}"), get(R, (c, p), ref)
                    y.append(np.nan if s is None or r0 is None else s - r0)
                ax.plot(lam, y, linestyle=ls, marker=mk, color=col, markersize=4,
                        markeredgecolor="white", markeredgewidth=0.6, linewidth=1.3)
        ax.set_title(c, fontsize=9, color=INK)
        ax.axhline(0, color=MUTED, linewidth=0.8)
    for ax in axes[1]:
        ax.set_xlabel(r"$\lambda$  (0 = diversity, 1 = shortest)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", label="$k=1$"),
               Line2D([], [], color=ORANGE, marker="s", label="$k=2$")] + \
              [Line2D([], [], color=MUTED, linestyle=ls, label=f"$p={p}$")
               for p, ls in zip(PS, ("-", "--", ":"))]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(REP / fname)
    plt.close(fig)


# --------------------------------------------------------------------------
# large codes
# --------------------------------------------------------------------------
def large_policies(L):
    pols = set()
    for v in L.values():
        pols |= set(v)
    pols.discard("heralded")
    order = [f"k{k}-{v}" for k in (1, 2) for v in VALS] + ["min-support", "lookahead"] + \
            sorted(p for p in pols if p.startswith("gexp-"))
    return [p for p in order if p in pols]


def large_table(L):
    pols = large_policies(L)
    rows = []
    for pol in pols:
        cells = []
        for c in LARGE:
            vals = [get(L, (c, p), pol) for p in PS]
            cells.append(fmt(np.mean(vals)) if all(v is not None for v in vals) else "--")
        allv = [get(L, (c, p), pol) for c in LARGE for p in PS]
        mean = np.mean(allv) if all(v is not None for v in allv) else None
        ms = [get(L, (c, p), pol, "ms_per_decision") for c in LARGE for p in PS]
        ms = [m for m in ms if m is not None]
        rows.append((pol, cells, mean, np.mean(ms) if ms else None))
    best = [max((float(r[1][i]) for r in rows if r[1][i] != "--"), default=None)
            for i in range(len(LARGE))]
    bestm = max((r[2] for r in rows if r[2] is not None), default=None)
    lines = [r"\begin{tabular}{l " + "r" * (len(LARGE) + 2) + "}", r"\toprule",
             "policy & " + " & ".join(LARGE) + r" & mean & ms/dec \\", r"\midrule"]
    her = []
    for c in LARGE:
        v = [get(L, (c, p), "heralded") for p in PS]
        her.append(fmt(np.mean(v)) if all(x is not None for x in v) else "--")
    hv = [get(L, (c, p), "heralded") for c in LARGE for p in PS]
    lines.append(r"\emph{heralded} & " + " & ".join(her) + " & "
                 + (fmt(np.mean(hv)) if all(x is not None for x in hv) else "--") + r" & \\")
    lines.append(r"\midrule")
    for pol, cells, mean, ms in rows:
        cs = [r"\textbf{" + s + "}" if s != "--" and best[i] is not None
              and abs(float(s) - best[i]) < 5e-4 else s for i, s in enumerate(cells)]
        m = fmt(mean)
        if mean is not None and bestm is not None and abs(mean - bestm) < 5e-5:
            m = r"\textbf{" + m + "}"
        lines.append(r"\texttt{" + pol + "} & " + " & ".join(cs) + f" & {m} & "
                     + (fmt(ms, 1) if ms is not None else "--") + r" \\")
        if pol in ("k1-cov", "k2-cov", "lookahead"):
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REP / "large_summary.tex").write_text("\n".join(lines))


def paired(L, a, b):
    """Mean paired difference a - b over all large cells, with its SE."""
    d = []
    for c in LARGE:
        for p in PS:
            x, y = get(L, (c, p), a, "ok"), get(L, (c, p), b, "ok")
            if x is None or y is None:
                return None
            d.append(np.asarray(x) - np.asarray(y))
    d = np.concatenate(d)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))


def paired_table(L, ref):
    pols = [p for p in large_policies(L) if p != ref]
    lines = [r"\begin{tabular}{l r r}", r"\toprule",
             r"policy & mean difference & paired SE \\", r"\midrule"]
    for pol in pols:
        r = paired(L, pol, ref)
        if r is not None:
            lines.append(r"\texttt{" + pol + "} & " + f"{r[0]:+.4f} & {r[1]:.4f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REP / "large_paired.tex").write_text("\n".join(lines))


def fig_large(L, pols, fname, title):
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.2), sharex=True, sharey=True)
    styles = [(BLUE, "o", "-"), (ORANGE, "s", "-"), (AQUA, "^", "-"),
              (BLUE, "o", "--"), (ORANGE, "s", "--"), (AQUA, "^", "--")]
    for ax, c in zip(axes.ravel(), LARGE):
        h = [get(L, (c, p), "heralded") for p in PS]
        for (pol, lab), (col, mk, ls) in zip(pols, styles):
            y = [np.nan if get(L, (c, p), pol) is None or hh is None
                 else get(L, (c, p), pol) - hh for p, hh in zip(PS, h)]
            ax.plot(PS, y, color=col, marker=mk, linestyle=ls, linewidth=1.3,
                    markersize=4, markeredgecolor="white", markeredgewidth=0.6, label=lab)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(c, fontsize=9, color=INK)
        ax.set_xticks(PS)
    for ax in axes[1]:
        ax.set_xlabel("loss rate $p$")
    for ax in axes[:, 0]:
        ax.set_ylabel("success $-$ heralded")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(REP / fname)
    plt.close(fig)


def gexp_stats(L):
    """How often and when the expanding-g strategy raised g, per policy."""
    out = {}
    for pol in [p for p in large_policies(L) if p.startswith("gexp-")]:
        finals, first = collections.Counter(), []
        for c in LARGE:
            for p in PS:
                d = L.get((c, p), {}).get(pol)
                if d is None:
                    continue
                finals.update(d.get("final_g", []))
                for r in d.get("raises", []):
                    if r:
                        first.append(r[0][0])
        tot = sum(finals.values())
        if tot:
            out[pol] = {g: finals[g] / tot for g in (1, 2, 3)}
            out[pol]["first_raise_step"] = float(np.median(first)) if first else None
    return out


def gexp_table(L):
    st = gexp_stats(L)
    if not st:
        return
    lines = [r"\begin{tabular}{l r r r r}", r"\toprule",
             r"policy & ended at $g=1$ & $g=2$ & $g=3$ & median step of first raise \\",
             r"\midrule"]
    for pol, s in st.items():
        lines.append(r"\texttt{" + pol + "} & " + " & ".join(f"{100 * s[g]:.0f}\\%" for g in (1, 2, 3))
                     + f" & {fmt(s['first_raise_step'], 0)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REP / "gexp_stats.tex").write_text("\n".join(lines))


def main():
    REP.mkdir(parents=True, exist_ok=True)
    S, L = load("small"), load("large")
    small_tables(S)
    fig_small_gap(S)
    fig_interp(S, SMALL, "optimum", "small_interp.pdf",
               r"Small codes: from diversity ($\lambda=0$) to shortest operator ($\lambda=1$)",
               "success $-$ optimum")
    gaps = small_gap_summary(S)
    json.dump(gaps, open(REP / "small_gaps.json", "w"), indent=1)
    if L:
        large_table(L)
        paired_table(L, "k2-cov")
        fig_interp(L, LARGE, "heralded", "large_interp.pdf",
                   r"Large codes: from diversity ($\lambda=0$) to shortest operator ($\lambda=1$)",
                   "success $-$ heralded")
        fig_large(L, [("k1-short", r"$k=1$, $V_{\rm short}$"), ("k2-short", r"$k=2$, $V_{\rm short}$"),
                      ("lookahead", "lookahead (baseline)"), ("k1-cov", r"$k=1$, cov"),
                      ("k2-cov", r"$k=2$, cov"), ("min-support", "min-support (baseline)")],
                  "large_vs_heralded.pdf", "Large codes: success relative to the heralded reference")
        gexp_table(L)
        if any(p.startswith("gexp-") for p in large_policies(L)):
            fig_large(L, [("k1-cov", r"$k=1$, cov, fixed $g=3$"), ("k2-cov", r"$k=2$, cov, fixed $g=3$"),
                          ("k2-div0.5", r"$k=2$, div 0.5, fixed $g=3$"),
                          ("gexp-k1-cov", r"$k=1$, cov, expanding $g$"),
                          ("gexp-k2-cov", r"$k=2$, cov, expanding $g$"),
                          ("gexp-k2-div0.5", r"$k=2$, div 0.5, expanding $g$")],
                      "gexp.pdf", r"Expanding $g$ against a fixed $g=3$ pool")
        json.dump(gexp_stats(L), open(REP / "gexp_stats.json", "w"), indent=1)
    print("report fragments written to", REP)


if __name__ == "__main__":
    main()
