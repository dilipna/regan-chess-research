"""Headline figure for the chess study, from stored result files only (no model is run).

Panel A  Predicting the human's move (held-out top-1 accuracy, same positions): Maia-3 79M, the trivial "human plays
         the engine's first line" rule, Qwen3-8B-Base (data/artifacts/qwen_heldout_results.json).
Panel B  Detecting decision-level engine substitutions (held-out ROC-AUC): the hybrid detector D (stats + Stockfish
         + Maia + sequence, all 321 test games, metrics.json), and on the Qwen-scored games the Regan-inspired z(top-1),
         Maia-3 79M surprisal and Qwen3-8B surprisal.

Output: docs/figures/heldout_headline.{svg,png}
Run:    .venv/Scripts/python experiments/28_figures_heldout.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

BLUE, GRAY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"


def bars(ax, rows, xmax, fmt, ref_line=None, ref_label=None):
    ys = list(range(len(rows)))[::-1]
    for y, (label, v, ci, ref) in zip(ys, rows):
        ax.barh(y, v, height=0.56, color=GRAY if ref else BLUE, edgecolor="white", linewidth=2)
        if ci:
            ax.plot(ci, [y, y], color=INK, linewidth=1.2)
            ax.plot([ci[0]] * 2, [y - 0.1, y + 0.1], color=INK, linewidth=1.2)
            ax.plot([ci[1]] * 2, [y - 0.1, y + 0.1], color=INK, linewidth=1.2)
        ax.text((ci[1] if ci else v) + xmax * 0.03, y, fmt(v), va="center", color=INK, fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=INK, fontsize=9)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if ref_line is not None:
        ax.axvline(ref_line, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(ref_line + 0.01, -0.62, ref_label, color=INK2, fontsize=8, ha="left")


def main():
    q = json.loads((config.ARTIFACTS / "qwen_heldout_results.json").read_text())
    met = json.loads((config.ARTIFACTS / "metrics.json").read_text())
    T1, diag, T2 = q["task1"]["models"], q["task1_exploratory_engine_diagnostics"], q["task2"]["models"]
    cov = q["coverage"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "xtick.color": INK2, "axes.edgecolor": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150, gridspec_kw={"wspace": 0.62})

    eng = diag["engine_first_line_as_move_predictor"]
    rows_a = [("Maia-3 79M (chess-specific)", T1["M"]["metrics"]["top1_accuracy"] * 100,
               [x * 100 for x in T1["M"]["ci95"]["top1_accuracy"]], False),
              ("Rule: \"plays Stockfish's #1\"", eng["top1_accuracy"] * 100, [x * 100 for x in eng["ci95"]], True),
              ("Qwen3-8B-Base (general LLM)", T1["Q"]["metrics"]["top1_accuracy"] * 100,
               [x * 100 for x in T1["Q"]["ci95"]["top1_accuracy"]], False)]
    bars(a, rows_a, 75, lambda v: f"{v:.1f}%")
    a.set_xlabel("Top-1 accuracy on the human's actual move (%)", color=INK)
    a.set_title("A  Who predicts what a human will play?", loc="left", color=INK, fontsize=10.5)

    D = met["experiments"]["D_sf_maia_seq"]["classifier"]
    rows_b = [("Hybrid detector (all signals)", D["roc_auc"], D.get("roc_auc_ci95"), False),
              ("Regan-style z(top-1)", T2["R"]["roc_auc"], T2["R"]["roc_auc_ci95"], False),
              ("Maia-3 79M surprisal", T2["M"]["roc_auc"], T2["M"]["roc_auc_ci95"], False),
              ("Qwen3-8B surprisal", T2["Q"]["roc_auc"], T2["Q"]["roc_auc_ci95"], False)]
    bars(b, rows_b, 1.0, lambda v: f"{v:.3f}", ref_line=0.5, ref_label="chance")
    b.set_ylim(-0.75, len(rows_b) - 0.5)
    b.set_xlabel("ROC-AUC, original vs engine-substituted games", color=INK)
    b.set_title("B  Who detects engine substitutions?", loc="left", color=INK, fontsize=10.5)

    scope = ("all 321 held-out test games" if q["status"] == "complete" else
             f"interim: {cov['source_games']} of {cov['source_games_total']} held-out test games (random by Lichess id)")
    fig.text(0.01, 0.01, f"Held-out test split, {scope}; hybrid detector on all 321. Whiskers: 95% paired source-game "
             "cluster bootstrap.", fontsize=7.5, color=INK2)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.88, bottom=0.21)
    out = ROOT / "docs" / "figures"
    for ext in ("svg", "png"):
        fig.savefig(out / f"heldout_headline.{ext}")
    print("->", out / "heldout_headline.{svg,png}")


if __name__ == "__main__":
    main()
