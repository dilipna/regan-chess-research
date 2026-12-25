"""Figure for the loglog-linear vs softmax test, from data/artifacts/loglog_vs_softmax.json only (no fitting here).

Panel A  Held-out fit relative to the two-parameter softmax: paired difference in mean NLL of the played move
         (negative = better than softmax), with 95% source-game cluster bootstrap intervals.
Panel B  Where each link errs: observed / predicted number of human choices in each value-loss bin (1 = perfectly
         calibrated), for the two-parameter softmax and loglog-linear fits.

Output: docs/figures/loglog_vs_softmax.{svg,png}
Run:    .venv/Scripts/python experiments/31_figures_loglog.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f26b2a", "#9c9c9c", "#191919", "#666666"


def main():
    r = json.loads((config.ARTIFACTS / "loglog_vs_softmax.json").read_text())
    T, lab = r["test"], r["labels"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), dpi=150, gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.15]})

    # ---- A: paired difference vs SM2 (scaled deltas)
    base = "SM2_scaled"
    rows = [("LL2_scaled", lab["LL2"], BLUE), ("LL1_scaled", lab["LL1"], BLUE), ("SM1_scaled", lab["SM1"], ORANGE)]
    diffs = {(d["from"], d["to"]): d for d in r["paired_differences"]}
    ys = list(range(len(rows)))[::-1]
    for y, (key, name, col) in zip(ys, rows):
        if (base, key) in diffs:
            d = diffs[(base, key)]
            v, ci = d["delta_mean_nll"], d["ci95"]
        else:                                                   # unpaired fallback from the per-model intervals
            v = T[key]["mean_nll"] - T[base]["mean_nll"]
            ci = None
        a.plot([v], [y], "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        if ci:
            a.plot(ci, [y, y], color=col, linewidth=2.2, zorder=2, solid_capstyle="butt")
            for e in ci:
                a.plot([e, e], [y - 0.12, y + 0.12], color=col, linewidth=2.2, zorder=2)
        a.text((ci[1] if ci else v) + 0.008, y + 0.22, f"{v:+.3f}", va="center", fontsize=9, color=INK)
    a.axvline(0, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_yticks(ys)
    a.set_yticklabels([n for _, n, _ in rows], color=INK)
    a.tick_params(axis="y", length=0)
    a.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.set_xlabel("Δ mean NLL vs softmax (s, c), nats per move\n(left of 0 = fits held-out human moves better)", color=INK)
    a.set_title("A  Held-out fit, relative to softmax", loc="left", color=INK, fontsize=11)

    # ---- B: observed / predicted by value-loss bin
    sh = r["choice_share_by_value_loss"]
    bins = sh["SM2_scaled"]["bins_pawns"]
    x = np.arange(len(bins))
    w = 0.38
    for off, key, col, name in ((-w / 2, "SM2_scaled", ORANGE, lab["SM2"]), (w / 2, "LL2_scaled", BLUE, lab["LL2"])):
        ratio = np.array([v if v is not None else np.nan for v in sh[key]["observed_over_predicted"]])
        b.bar(x + off, ratio - 1, bottom=1, width=w - 0.04, color=col, label=name, edgecolor="white", linewidth=1)
    b.axhline(1, color=INK2, linewidth=1)
    b.set_yscale("log")
    lo = min(min(v for v in sh[k]["observed_over_predicted"] if v) for k in ("SM2_scaled", "LL2_scaled"))
    hi = max(max(v for v in sh[k]["observed_over_predicted"] if v) for k in ("SM2_scaled", "LL2_scaled"))
    span = max(1 / lo, hi) * 1.25
    b.set_ylim(1 / span, span)
    ticks = [t for t in (0.25, 0.5, 0.67, 1, 1.5, 2, 4) if 1 / span <= t <= span]
    b.set_yticks(ticks)
    b.set_yticklabels([f"{t:g}×" for t in ticks])
    b.minorticks_off()
    b.set_xticks(x)
    b.set_xticklabels(bins, color=INK, rotation=30, ha="right")
    b.set_xlabel("Value lost by the move, in pawns (Stockfish, depth 12)", color=INK)
    b.set_ylabel("Observed ÷ predicted choices", color=INK)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=8.5, loc="upper left")
    b.set_title("B  Where each link mis-predicts human choices", loc="left", color=INK, fontsize=11)

    cov = r["coverage"]
    status = "Fitted" if r["status"] == "complete" else "Interim: fitted"
    fig.text(0.01, -0.16, f"{status} per Elo band on {cov['train_positions']:,} positions from "
             f"{cov['train_games']} training games; evaluated on {cov['test_positions']:,} positions from "
             f"{cov['test_games']} of {cov['test_games_total']} held-out test games. Scaled value differences.\n"
             f"Intervals: 95% paired source-game cluster bootstrap. Reference: Maia-3 79M, which sees the board, scores "
             f"{r['test']['MAIA']['mean_nll'] - r['test']['SM2_scaled']['mean_nll']:+.2f} nats vs softmax (s, c).",
             fontsize=7.5, color=INK2)
    out = ROOT / "docs" / "figures" / "loglog_vs_softmax"
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    print(f"-> {out}.{{svg,png}}")


if __name__ == "__main__":
    main()
