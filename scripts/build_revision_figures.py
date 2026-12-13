"""Figures built from the analysis outputs in output/revision/ and output/additional/. Figure 1 is the study
flow diagram; Figure 2 is the 24-prior fair comparison (adaptive minus fixed, nested anchor selection,
crossed intervals); Figure 4 shows the reachable symbols, the controller and flagging results and the
decoded-history replay; eFigure 5 shows the calibration of the neural posterior by entropy bin.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figure_kit import BLUE, GREY, LABEL, MUTED, display_name, faint_grid, panel, save, set_style

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "output" / "figures"
REV = ROOT / "output" / "revision"
ADDITIONAL = ROOT / "output" / "additional"
FIG_DIR.mkdir(parents=True, exist_ok=True)


PITCH = 0.040   # line pitch in axes units (figure is 4.2 in tall; 7.6 pt text)
TEXT = 7.6      # box text size in points; the figure prints at drawn size (about 5.8 in wide with its margin)


def _box(ax, cx, cy, w, lines, edge=MUTED, face="#F8F9FA", size=TEXT, lw=1.0, bold_first=True, bold_n=1):
    """Box of fixed text pitch centred on (cx, cy); returns its left, right, bottom, top edges."""
    h = PITCH * len(lines) + 0.04
    x, y = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    for i, line in enumerate(lines):
        ax.text(cx, y + h - 0.02 - (i + 0.5) * PITCH, line, ha="center", va="center", fontsize=size,
                fontweight="bold" if (bold_first and i < bold_n) else "normal", color=LABEL, zorder=3)
    return x, x + w, y, y + h


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 linewidth=1.0, color=MUTED, zorder=1, shrinkA=1, shrinkB=1))


def figure_flow(n_priors: int = 24):
    """Study design: the data, the two posterior sources, the fusion, and the two scopes of analysis (all priors, or the two
    representative priors). The analyses read the same stored posteriors independently, so the arrows end at the scope
    panels, not at individual analyses; the figure carries no figure, table or section numbers (Table 1 does that)."""
    from matplotlib.patches import FancyBboxPatch
    set_style()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))      # 0.9 of the height for 0.9 of the axes range: box sizes in inches unchanged
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)   # the diagram uses the full width
    ax.set_xlim(0, 1)
    ax.set_ylim(0.065, 0.965)
    ax.axis("off")

    a = _box(ax, 0.095, 0.50, 0.17, ["BigP3BCI archive", "4 studies", "47 people with ALS", "3,373 selections", "951 contexts"])
    n = _box(ax, 0.335, 0.745, 0.20, ["Neural posterior", "session-specific", "decoders, 36 symbols"])
    l = _box(ax, 0.335, 0.255, 0.20, [f"{n_priors} language-model", "priors", "3 character n-grams", "21 language models"])
    f = _box(ax, 0.570, 0.50, 0.15, ["Fusion", "fixed versus", "trial-adaptive", "weight"], edge=BLUE, lw=1.6)

    def panel(x0, y0, x1, y1, header, sub, items, accent_first=False, pitch=0.082):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.004,rounding_size=0.014",
                                    linewidth=1.0, edgecolor=MUTED, facecolor="#F8F9FA", zorder=2))
        ax.text((x0 + x1) / 2, y1 - 0.045, header, ha="center", va="center", fontsize=TEXT + 0.4, fontweight="bold", color=LABEL, zorder=3)
        if sub:
            ax.text((x0 + x1) / 2, y1 - 0.095, sub, ha="center", va="center", fontsize=TEXT - 0.2, color=MUTED, style="italic", zorder=3)
        top = y1 - (0.165 if sub else 0.125)
        for i, item in enumerate(items):
            ax.text(x0 + 0.03, top - i * pitch, item, ha="left", va="center", fontsize=TEXT, zorder=3,
                    color=BLUE if (accent_first and i == 0) else LABEL, fontweight="bold" if (accent_first and i == 0) else "normal")
        return x0, (y0 + y1) / 2

    ax_left = panel(0.700, 0.605, 0.995, 0.945, f"All {n_priors} priors", None,
                    ["Fair comparison", "Naive sweep (beta = 1)", "Reachable symbols"], accent_first=True)
    bx_left = panel(0.700, 0.095, 0.995, 0.555, "Two representative priors", "GPT-2 and a 5-gram",
                    ["Naive comparison (beta = 1)", "Three further controllers", "Error flagging", "Decoded-history replay"],
                    pitch=0.070)

    ax.text(0.730, 0.125, "Replay also with Qwen2.5-1.5B", ha="left", va="center", fontsize=TEXT - 1.0, color=MUTED,
            style="italic", zorder=3)

    _arrow(ax, a[1], 0.56, n[0], 0.70)
    _arrow(ax, a[1], 0.44, l[0], 0.30)
    _arrow(ax, n[1], 0.72, f[0], 0.58)
    _arrow(ax, l[1], 0.28, f[0], 0.42)
    _arrow(ax, f[1], 0.56, ax_left[0], ax_left[1])
    _arrow(ax, f[1], 0.44, bx_left[0], bx_left[1])
    save(fig, str(FIG_DIR / "Figure1"))


def figure_ladder(path: Path | None = None):
    """Adaptive minus fixed net correct gain for every prior (nested anchor selection), in percentage points, with
    crossed participant-by-context 95% intervals and the wider simultaneous band. Priors carry the names used in
    the text; the counts of intervals are in the caption, and the plot states the simultaneous result."""
    from matplotlib.lines import Line2D
    set_style()
    data = json.loads((path or REV / "fair_ladder.json").read_text())
    nested = data["summary"]["nested"]
    items = []
    for name, e in data["priors"].items():
        n = e["nested"]
        band = nested["simultaneous_band"][name]
        items.append((display_name(name), e["parameters"], 100 * n["diff"], [100 * v for v in n["ci_crossed"]],
                      [100 * v for v in band], n["identical_on_every_selection"]))
    items.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(5.5, 7.3))
    ys = np.arange(len(items))[::-1]
    for y, (name, params, diff, ci, band, tie) in zip(ys, items):
        ax.plot(band, [y, y], color=GREY, lw=3.0, solid_capstyle="butt", zorder=2)
        ax.errorbar(diff, y, xerr=[[diff - ci[0]], [ci[1] - diff]], fmt="o", color=MUTED, ecolor=MUTED,
                    elinewidth=1.2, capsize=2.5, markersize=5, markeredgecolor="white",
                    markeredgewidth=0.7, zorder=3)
    ax.axvline(0, color="#9CA3AF", lw=0.7, linestyle="--", zorder=1)
    faint_grid(ax, axis="x")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in items], fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xticks(np.arange(-1.5, 2.01, 0.5))
    ax.set_xlim(-1.6, 2.15)
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.legend(handles=[Line2D([], [], color=GREY, lw=3.0, solid_capstyle="butt"),
                       Line2D([], [], color=MUTED, lw=1.2, marker="|", markersize=7)],
              labels=["Simultaneous 95% band,\nall 24 priors", "95% interval, participants\nand contexts resampled"],
              loc="lower right", fontsize=7.6, frameon=False, handlelength=2.2, labelspacing=0.7)
    ax.set_xlabel("Tuned-adaptive minus best-fixed net correct gain\n(percentage points; positive favours adaptive)\n"
                  "No interval excludes zero under the simultaneous band", fontsize=8, labelpad=7, linespacing=1.4)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, str(FIG_DIR / "Figure2"))


def _parse_arbitration(path: Path) -> dict:
    out, current = {}, None
    for line in path.read_text().splitlines():
        t = line.strip()
        if t.startswith("=== "):
            current = t.strip("= ").split()[0]
            out[current] = {}
        elif current and t.split(":")[0] in ("n_helped", "n_hurt", "n_no_effect"):
            out[current][t.split(":")[0]] = float(t.split(":")[1])
    return out


def figure4():
    """Mechanism and deployment, drawn at its printed width (5.6 in) so that every label prints at 7.5 pt or more:
    (a) reachable symbols by weight range, (b) what the arbitration controller's overrides did, (c) risk-coverage
    curves for error flagging, (d) replay with decoded history."""
    from hochberg_kit import apply_style, _txt_on_viridis, panel as hpanel, save as hsave, KEY, ACCENT2, ACCENT3, INK, CONTEXT, ERROR, MUTED as HMUTED
    plt.rcdefaults()
    apply_style()
    env = json.loads((REV / "envelope.json").read_text())["priors"]
    sel = json.loads((REV / "selective.json").read_text())["priors"]
    arb = _parse_arbitration(REV / "rerun_candidate_arbitration_clean.txt")
    priors = ("gpt2", "ngram5_kn")
    label = {"gpt2": "GPT-2", "ngram5_kn": "5-gram"}
    color = {"gpt2": KEY, "ngram5_kn": ACCENT3}      # the two priors keep one colour in panels b and d
    fig = plt.figure(figsize=(5.65, 6.0))
    gs = fig.add_gridspec(2, 2, left=0.215, right=0.985, top=0.975, bottom=0.14, wspace=0.95, hspace=0.78)

    # ---- (a) reachable symbols
    ax = fig.add_subplot(gs[0, 0])
    ranges = [("grid5", "5 grid weights"), ("default_adaptive", "0.25 to 4"), ("widest_anchor", "0.1 to 20"), ("full", "full range")]
    rows = []
    for pr in priors:
        for key, _ in ranges:
            v = env[pr][key]
            rows.append([100 * v["share_1_reachable"], 100 * v["share_2_reachable"], 100 * v["share_3plus_reachable"]])
    M = np.array(rows)
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=80, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color=_txt_on_viridis(M[i, j] / 80))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1", "2", "3+"], fontsize=7.5)
    ax.set_yticks(range(8))
    ax.set_yticklabels([n for _ in priors for _, n in ranges], fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_xlabel("Reachable symbols", fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    ax.axhline(3.5, color="white", lw=2.2)
    for k, pr in enumerate(priors):
        ax.text(-2.15, 1.5 + 4 * k, label[pr], rotation=90, ha="center", va="center", fontsize=8, fontweight="bold",
                color=INK, transform=ax.transData, clip_on=False)
    cax = ax.inset_axes([0.0, -0.27, 1.0, 0.04])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 20, 40, 60, 80])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7.5, length=2)
    cb.set_label("% of selections", fontsize=8)
    hpanel(ax, "a", dx=-0.80, dy=1.12)

    # ---- (b) outcome of the arbitration controller's overrides
    ax = fig.add_subplot(gs[0, 1])
    keys, names = ["n_helped", "n_hurt", "n_no_effect"], ["Helped", "Hurt", "No effect"]
    width, x = 0.36, np.arange(3)
    for off, pr in zip((-width / 2, width / 2), priors):
        n = sum(arb[pr][k] for k in keys)
        heights = [100 * arb[pr][k] / n for k in keys]
        bars = ax.bar(x + off, heights, width, color=color[pr], edgecolor="white", linewidth=1.0,
                      hatch="////" if pr == "ngram5_kn" else None,   # a second cue that survives greyscale
                      label=f"{label[pr]} (n = {int(n)})", zorder=3)
        for rect, h in zip(bars, heights):
            ax.annotate(f"{h:.0f}", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("% of the prior's\noverridden selections", fontsize=8)
    ax.set_ylim(0, 75)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    faint_grid(ax)
    hpanel(ax, "b", dx=-0.62, dy=1.12)

    # ---- (c) risk-coverage curves
    ax = fig.add_subplot(gs[1, 0])
    show = [("fixed_fused_top1_prob", "Fused top-1 probability", INK, "o"), ("candidate_ranker_p_hat", "Candidate ranker", ERROR, "s"),
            ("reliability_g_hat", "Reliability estimate", CONTEXT, "^")]
    for pr, ls in (("gpt2", "-"), ("ngram5_kn", "--")):
        for sig, name, c, mk in show:
            rc = sel[pr]["signals"][sig]["risk_coverage"]
            keep = [i for i, cv in enumerate(rc["coverage"]) if cv >= 0.1]
            risk = rc.get("risk", rc.get("selective_risk"))
            ax.plot([rc["coverage"][i] for i in keep], [risk[i] for i in keep], color=c, lw=1.5, linestyle=ls,
                    marker=mk, markevery=9, markersize=3.4, markeredgewidth=0, label=name if pr == "gpt2" else None)
        ax.axhline(sel[pr]["error_rate"], color=HMUTED, lw=0.8, linestyle=":")
        ax.text(0.105, sel[pr]["error_rate"] + 0.006, f"{label[pr]}: {100 * sel[pr]['error_rate']:.1f}%",
                fontsize=7.5, color=HMUTED, ha="left", va="bottom")
    ax.set_xlabel("Coverage (share of selections kept)", fontsize=8)
    ax.set_ylabel("Error rate among\nkept selections", fontsize=8)
    ax.set_ylim(0, 0.31)
    ax.set_xlim(0.08, 1.02)
    handles, labels_ = ax.get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=INK, lw=1.5, linestyle="-"), plt.Line2D([], [], color=INK, lw=1.5, linestyle="--")]
    labels_ += ["GPT-2", "5-gram"]
    ax.legend(handles, labels_, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
              handlelength=2.0, columnspacing=1.0)
    faint_grid(ax)
    hpanel(ax, "c", dx=-0.62, dy=1.12)

    # ---- (d) replay with decoded history
    ax = fig.add_subplot(gs[1, 1])
    comparisons = [("Fixed policy:\ndecoded minus\ntrue prefix", "fixed"), ("Adaptive minus\nfixed, decoded\nhistory", "adaptive")]
    qwen = "Qwen/Qwen2.5-1.5B"
    priors_d = (*priors, qwen)
    label_d = {**label, qwen: "Qwen2.5-1.5B"}
    color_d = {**color, qwen: ACCENT2}
    marker = {"gpt2": "o", "ngram5_kn": "s", qwen: "^"}
    for pr, off in zip(priors_d, (0.24, 0.0, -0.24)):
        f = (ADDITIONAL if pr == qwen else REV) / f"decoded_fair_{pr.replace('/', '_')}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        fp = d["fixed_policy_replay"]["decoded_minus_ground_truth"]
        vals = {"fixed": (fp["point"], fp["lower"], fp["upper"]),
                "adaptive": (d["diff_adaptive_minus_fixed"], d["ci_crossed"][0], d["ci_crossed"][1])}
        for k, (_, key) in enumerate(comparisons):
            pt, lo, hi = vals[key]
            y = 1 - k + off
            ax.errorbar(pt, y, xerr=[[pt - lo], [hi - pt]], fmt=marker[pr], color=color_d[pr], ecolor=color_d[pr], elinewidth=1.8,
                        capsize=3.5, markersize=6, markeredgecolor="white", zorder=3, label=label_d[pr] if k == 0 else None)
    ax.axvline(0, color=HMUTED, lw=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([c[0] for c in comparisons], fontsize=7.5)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-0.115, 0.02)
    ax.set_xticks([-0.10, -0.05, 0.0])
    ax.set_xticklabels(["-0.10", "-0.05", "0.00"], fontsize=7.5)
    ax.set_xlabel("Difference in\nnet correct gain", fontsize=8)
    ax.legend(handles=[plt.Line2D([], [], marker=marker[pr], linestyle="", color=color_d[pr], markersize=6) for pr in priors_d],
              labels=[label_d[pr] for pr in priors_d], fontsize=7.5, frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.1)
    faint_grid(ax, axis="x")
    hpanel(ax, "d", dx=-0.62, dy=1.12)

    hsave(fig, str(FIG_DIR / "Figure4"))


def efigure5(path: Path | None = None):
    """Reliability of the neural posterior's top-1 probability across five equal-count bins of its entropy, before and
    after one global temperature (fitted out of fold). (a) Observed accuracy against mean confidence per bin;
    (b) the gap (mean confidence minus accuracy) per bin with 95% intervals from resampling participants."""
    set_style()
    data = json.loads((path or ROOT / "output" / "additional" / "calibration_bins.json").read_text())
    bins = data["bins"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(wspace=0.38)

    ax.plot([0, 1], [0, 1], color="#9CA3AF", lw=0.8, linestyle="--", zorder=1)
    for i, b in enumerate(bins):
        ax.plot([b["mean_confidence_raw"], b["mean_confidence_scaled"]], [b["accuracy"]] * 2, color=GREY, lw=0.9, zorder=2)
    ax.errorbar([b["mean_confidence_raw"] for b in bins], [b["accuracy"] for b in bins],
                yerr=[[b["accuracy"] - b["accuracy_ci"][0] for b in bins], [b["accuracy_ci"][1] - b["accuracy"] for b in bins]],
                fmt="o", mfc="white", color=MUTED, ecolor=MUTED, elinewidth=1.0, capsize=2, markersize=5.5, zorder=3,
                label="Neural posterior")
    ax.errorbar([b["mean_confidence_scaled"] for b in bins], [b["accuracy"] for b in bins],
                yerr=[[b["accuracy"] - b["accuracy_ci"][0] for b in bins], [b["accuracy_ci"][1] - b["accuracy"] for b in bins]],
                fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.0, capsize=2, markersize=5.5, zorder=4,
                label="After one global temperature")
    for i, b in enumerate(bins):
        ax.annotate(str(b["bin"]), (b["mean_confidence_scaled"], b["accuracy"]), textcoords="offset points", xytext=(-9, 3),
                    fontsize=7, color=BLUE)
    ax.set_xlim(0.1, 1.04)
    ax.set_ylim(0.1, 1.04)
    ax.set_xlabel("Mean top-1 probability in the bin", fontsize=8)
    ax.set_ylabel("Observed accuracy of the neural argmax", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper left", fontsize=7.2, frameon=False, handletextpad=0.3)
    faint_grid(ax, axis="both")
    panel(ax, "a")

    xs = np.arange(len(bins))
    off = 0.14
    bx.axhline(0, color="#9CA3AF", lw=0.8, linestyle="--", zorder=1)
    bx.errorbar(xs - off, [100 * b["gap_raw"] for b in bins],
                yerr=[[100 * (b["gap_raw"] - b["gap_raw_ci"][0]) for b in bins], [100 * (b["gap_raw_ci"][1] - b["gap_raw"]) for b in bins]],
                fmt="o", mfc="white", color=MUTED, ecolor=MUTED, elinewidth=1.0, capsize=2, markersize=5.5, zorder=3)
    bx.errorbar(xs + off, [100 * b["gap_scaled"] for b in bins],
                yerr=[[100 * (b["gap_scaled"] - b["gap_scaled_ci"][0]) for b in bins], [100 * (b["gap_scaled_ci"][1] - b["gap_scaled"]) for b in bins]],
                fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.0, capsize=2, markersize=5.5, zorder=4)
    bx.set_xticks(xs)
    bx.set_xticklabels([str(b["bin"]) for b in bins], fontsize=8)
    bx.set_xlabel("Entropy bin of the neural posterior (1, lowest; 5, highest)", fontsize=8)
    bx.set_ylabel("Mean top-1 probability minus accuracy\n(percentage points)", fontsize=8)
    bx.tick_params(axis="y", labelsize=8)
    faint_grid(bx, axis="y")
    panel(bx, "b")
    save(fig, str(FIG_DIR / "eFigure5"))


if __name__ == "__main__":
    which = sys.argv[1:] or ["flow", "ladder", "mechanism"]
    if "calibration" in which:
        efigure5()
    if "mechanism" in which:
        figure4()
    if "flow" in which:
        figure_flow()
    if "ladder" in which:
        figure_ladder()
