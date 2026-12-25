"""Figure for the frequentist AI-text detector, from data/artifacts/textdet_<tag>.json only (no fitting here).

Panel A  Does a 1% threshold mean 1%? False-positive rate on held-out HUMAN texts at each detector's 1% threshold:
         in-domain, with each domain left out of calibration, and on texts cut to their first 64/128/256 tokens.
         z-tests use the nominal threshold z > 2.326; the other detectors use the 99th percentile of their scores on
         human calibration texts. Diverging colour around the 1% target (blue: fewer false positives than promised;
         red: more), on a log scale; the number in each cell is the rate in %.
Panel B  Detection power: share of machine texts flagged at a 1% false-positive rate (calibration-set thresholds),
         with 95% source-cluster bootstrap intervals.

Output: docs/figures/textdet_<tag>.{svg,png}
Run:    .venv/Scripts/python experiments/35_figures_textdet.py --tag q06
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
DIVERGE = LinearSegmentedColormap.from_list("fpr", ["#6aabf1", "#efefef", "#f07b7c"])  # blue <- 1% -> red
ROWS_A = [  # (key in detectors / lodo / by_length, label)
    ("regan_primary_nominal", "Regan z (pre-specified)"),
    ("regan_asd_nominal", "Regan ASD z (post hoc)"),
    ("fdg_nominal", "Fast-DetectGPT z"),
    ("fdg_cal_nominal", "Fast-DetectGPT z, standardised"),
    ("fdg_conformal", "Fast-DetectGPT, 99th pct."),
    ("fdg_x_nominal", "Fast-DetectGPT z, two models"),
    ("binoculars_conformal", "Binoculars"),
    ("lrr_conformal", "LRR"),
    ("logrank_conformal", "Log-rank"),
    ("loglik_conformal", "Log-likelihood"),
]
NAMES_B = {"regan_primary_conformal": "Regan z (pre-specified)", "regan_asd_conformal": "Regan ASD z (post hoc)",
           "fdg_conformal": "Fast-DetectGPT", "fdg_x_conformal": "Fast-DetectGPT, two models",
           "binoculars_conformal": "Binoculars", "loglik_conformal": "Log-likelihood",
           "logrank_conformal": "Log-rank", "lrr_conformal": "LRR", "entropy_conformal": "Entropy",
           "gltr_top1_conformal": "GLTR top-1 share"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q06")
    tag = ap.parse_args().tag
    r = json.loads((config.ARTIFACTS / f"textdet_{tag}.json").read_text())
    det, lodo, bl = r["detectors"], r["leave_one_domain_out"], r["by_length"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150, gridspec_kw={"wspace": 0.42, "width_ratios": [1.55, 1]})

    # ---- A: FPR heat table
    cols = [("In-\ndomain", lambda k: det.get(k, {}).get("fpr"))]
    cols += [(d, lambda k, d=d: lodo[d].get(k, {}).get("fpr")) for d in lodo]
    cols += [(f"{L}\ntokens", lambda k, L=L: bl[L].get(k, {}).get("fpr")) for L in bl]
    rows = [(k, lab) for k, lab in ROWS_A if det.get(k) is not None]
    M = np.array([[np.nan if f(k) is None else f(k) for _, f in cols] for k, _ in rows], dtype=float)
    ratio = np.log10(np.clip(M / r["alpha"], 0.1, 10))  # -1 (0.1%) .. +1 (10%)
    a.imshow(np.ma.masked_invalid(ratio), cmap=DIVERGE, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                v = 100 * M[i, j]
                a.text(j, i, f"{v:.1f}" if v < 9.95 else f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                       color=INK, fontweight="bold" if M[i, j] > 2 * r["alpha"] else "normal")
    for x in (0.5, 0.5 + len(lodo)):  # group separators
        a.axvline(x, color="white", linewidth=3)
    a.set_xticks(range(len(cols)))
    a.set_xticklabels([c for c, _ in cols], color=INK, rotation=0)
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([lab for _, lab in rows], color=INK)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    yb = len(rows) + 0.55  # below the column labels (image rows run downward)
    a.annotate("", xy=(0.6, yb), xytext=(0.4 + len(lodo), yb), annotation_clip=False,
               arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8})
    a.text(0.5 + len(lodo) / 2, yb + 0.12, "domain left out of calibration", ha="center", va="top", fontsize=8,
           color=INK2, clip_on=False)
    a.annotate("", xy=(0.6 + len(lodo), yb), xytext=(0.4 + len(lodo) + len(bl), yb), annotation_clip=False,
               arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8})
    a.text(0.5 + len(lodo) + len(bl) / 2, yb + 0.12, "texts cut to their first N tokens", ha="center", va="top",
           fontsize=8, color=INK2, clip_on=False)
    a.set_title("A  Human texts flagged at a 1% threshold (%)", loc="left", color=INK, fontsize=11)

    # ---- B: TPR at 1% FPR, every detector
    keys = [k for k in NAMES_B if k in det]
    keys.sort(key=lambda k: det[k]["tpr"])
    for y, k in enumerate(keys):
        col = BLUE if k.startswith("regan") else INK2
        v, ci = 100 * det[k]["tpr"], [100 * x for x in det[k]["tpr_ci95"]]
        b.plot(ci, [y, y], color=col, linewidth=2.2, solid_capstyle="butt", zorder=2)
        b.plot([v], [y], "o", color=col, markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        b.text(ci[1] + 1.2, y, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
    b.set_yticks(range(len(keys)))
    b.set_yticklabels([NAMES_B[k] for k in keys], color=INK)
    b.set_xlim(0, 100)
    b.set_xlabel("Machine texts flagged at a 1% false-positive rate (%)", color=INK)
    b.set_title("B  Detection power (in-domain)", loc="left", color=INK, fontsize=11)
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.tick_params(axis="y", length=0)
    b.grid(axis="x", color=GRID, linewidth=0.8)
    b.set_axisbelow(True)

    d, s = r["data"], r["scoring"]
    hm = r["human_model"]["params"][r["human_model"]["primary_link"]]
    fig.text(0.01, -0.17, f"RAID, attack-free, 4 domains: {d['calib_human']:,} human calibration texts; test "
             f"{d['test_human']:,} human and {d['test_machine']:,} paired machine texts from 11 generators. Scoring model "
             f"{s['scorer']}" + (f"; second model {s['performer']}" if s.get("performer") else "") + ". "
             f"Fitted human model: {r['human_model']['primary_link']}, s = {hm['s']:.2f}, c = {hm['c']:.2f}.\n"
             "z-tests use z > 2.326; the other detectors the 99th percentile of human calibration scores (in Panel A, "
             "from the other three domains, or from full-length texts). Bold: more than twice the 1% target.",
             fontsize=7.5, color=INK2)
    out = ROOT / "docs" / "figures" / f"textdet_{tag}"
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    print(f"-> {out}.{{svg,png}}")


if __name__ == "__main__":
    main()
