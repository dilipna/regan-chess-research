"""Figure for the thinking-time study, from data/artifacts/thinking_time.json only (no fitting here).

Panel A  Best-move (EV-match) rate minus the rate projected by the fitted human model, by time spent on the move,
         with 95% game-cluster bootstrap intervals (loglog-linear model; softmax as a robustness check).
Panel B  The same residual within tertiles of position entropy H_U (low, middle, high): does difficulty explain it?
Panel C  The same residual by time left on the clock before the move.

Output: docs/figures/thinking_time.{svg,png}
Run:    .venv/Scripts/python experiments/37_figures_thinking_time.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "artifacts"
FIG = ROOT / "docs" / "figures"
BLUE, GRAY, INK, INK2, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
TERTILE = ["#a9cdf6", "#5a9ee9", "#1b4f91"]                     # one hue, light -> dark = low -> high entropy


def style(ax, title, xlabel):
    ax.axhline(0, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK)


def errbar(ax, x, v, lo, hi, col, filled=True, ms=7):
    for xi, vi, l, h in zip(x, v, lo, hi):
        ax.plot([xi, xi], [l, h], color=col, linewidth=2, solid_capstyle="butt", zorder=2)
    ax.plot(x, v, "o", color=col if filled else "white", markeredgecolor=col if not filled else "white",
            markeredgewidth=1.5, markersize=ms, zorder=3)


def main():
    r = json.loads((ART / "thinking_time.json").read_text(encoding="utf-8"))
    P, S = r["models"]["LL2_raw"]["estimates"], r["models"]["SM2_raw"]["estimates"]
    spent, left = r["bins"]["spent"], r["bins"]["left"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": INK2})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 3.9), dpi=150, gridspec_kw={"wspace": 0.32, "width_ratios": [1.35, 1, 1]})

    def pts(E, key, n):
        v = np.array([E[key.format(k)]["value"] for k in range(n)]) * 100
        lo = np.array([E[key.format(k)]["ci95"][0] for k in range(n)]) * 100
        hi = np.array([E[key.format(k)]["ci95"][1] for k in range(n)]) * 100
        return v, lo, hi

    # A: by time spent
    x = np.arange(len(spent))
    v, lo, hi = pts(P, "spent{}_ev", len(spent))
    errbar(a, x - 0.1, v, lo, hi, BLUE)
    vs, los, his = pts(S, "spent{}_ev", len(spent))
    errbar(a, x + 0.1, vs, los, his, GRAY, filled=False, ms=6)
    for xi, vi, h in zip(x, v, hi):
        a.text(xi - 0.1, h + 1.0, f"{vi:+.0f}", ha="center", fontsize=8, color=INK)
    n = [r["models"]["LL2_raw"]["tables"]["by_spent"][k]["n"] for k in spent]
    a.set_xticks(x)
    a.set_xticklabels([f"{s}\nn={int(k):,}" for s, k in zip(spent, n)], color=INK)
    a.plot([], [], "o", color=BLUE, label="Loglog-linear model (primary)")
    a.plot([], [], "o", color="white", markeredgecolor=GRAY, markeredgewidth=1.5, label="Softmax model (robustness)")
    a.legend(frameon=False, fontsize=8, loc="lower left")
    a.set_ylabel("Best-move rate minus model projection\n(percentage points)", color=INK)
    style(a, "A  Time spent on the move", "time spent")

    # B: within H_U tertiles
    x3 = np.arange(3)
    for h, (col, name) in enumerate(zip(TERTILE, ("low entropy", "middle", "high entropy"))):
        v = np.array([P[f"hu{h}_sp{k}_ev"]["value"] for k in range(3)]) * 100
        lo = np.array([P[f"hu{h}_sp{k}_ev"]["ci95"][0] for k in range(3)]) * 100
        hi = np.array([P[f"hu{h}_sp{k}_ev"]["ci95"][1] for k in range(3)]) * 100
        off = (h - 1) * 0.12
        b.plot(x3 + off, v, color=col, linewidth=2, zorder=2)
        errbar(b, x3 + off, v, lo, hi, col, ms=6)
        b.plot([], [], "o-", color=col, linewidth=2, label=f"{name} H_U")
    b.set_xticks(x3)
    b.set_xticklabels(["< 5 s", "5–30 s", "≥ 30 s"], color=INK)
    b.set_xlim(-0.4, 2.4)
    b.legend(frameon=False, fontsize=8, loc="upper right", title="position entropy", title_fontsize=8)
    style(b, "B  Within each difficulty tertile", "time spent")

    # C: by time left
    xl = np.arange(len(left))
    v, lo, hi = pts(P, "left{}_ev", len(left))
    errbar(c, xl, v, lo, hi, BLUE)
    nl = [r["models"]["LL2_raw"]["tables"]["by_left"][k]["n"] for k in left]
    c.set_xticks(xl)
    c.set_xticklabels([f"{s}\nn={int(k):,}" for s, k in zip(left, nl)], color=INK)
    style(c, "C  Time left on the clock", "time left before the move")

    ylo = min(ax.get_ylim()[0] for ax in (a, b, c))
    yhi = max(ax.get_ylim()[1] for ax in (a, b, c))
    for ax in (a, b, c):
        ax.set_ylim(ylo, yhi)
    fig.text(0.01, -0.13, f"{r['data']['positions']:,} held-out positions from {r['data']['games']} Lichess games "
             "(mostly 10-minute rapid); human models fitted per Elo band on separate training games; 95% intervals "
             "from a game-cluster bootstrap.", fontsize=8, color=INK2)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(FIG / f"thinking_time.{ext}", bbox_inches="tight")
    print("wrote docs/figures/thinking_time.{svg,png}")


if __name__ == "__main__":
    main()
