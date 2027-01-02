"""Draw the main result from results.json: python figure.py OUT.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, BLUE, INK, SOFT, LINE = "#e8251a", "#2370cd", "#14181c", "#4b545c", "#dfe4e8"
DETECTORS = {"fast_detectgpt": "Fast-DetectGPT", "binoculars": "Binoculars", "desklib": "Desklib", "radar": "RADAR"}
SOURCES = {"abstracts": "Paper abstracts", "answers": "Online answers", "blogs": "Blog posts"}


def main():
    cells = {(c["source"], c["detector"]): c["rates"]["10"]["0.01"]
             for c in json.loads((Path(__file__).parent / "results" / "results.json").read_text())["cells"]}
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK})
    fig, ax = plt.subplots(figsize=(9, 6.6), dpi=170)
    y, ticks, names = 0.0, [], []
    for s, title in SOURCES.items():
        ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold")
        y += 1
        for d, name in DETECTORS.items():
            for rule, colour, label in (("combined", RED, "Scores simply added up"),
                                        ("corrected by writers", BLUE, "Bar set on other honest people")):
                v = cells[s, d][rule]
                ax.plot([100 * q for q in v["ci"]], [y, y], color=colour, lw=2, solid_capstyle="round", alpha=.45)
                ax.plot(100 * v["value"], y, "o", color=colour, ms=9, mec="white", mew=1.5,
                        label=label if y == 1 else None)
            ax.text(100 * cells[s, d]["combined"]["ci"][1] + .25, y, f"{100 * cells[s, d]['combined']['value']:.1f}%",
                    va="center", color=INK)
            ticks.append(y); names.append(name); y += 1
        y += .6
    ax.axvline(1, color=SOFT, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(1.12, -1.0, "intended: 1%", color=SOFT, va="center")
    ax.set_yticks(ticks, names); ax.set_ylim(y - .7, -1.6); ax.set_xlim(0, 12.5)
    ax.set_xticks(range(0, 13, 2), [f"{v}%" for v in range(0, 13, 2)])
    ax.set_xlabel("Honest writers wrongly flagged after 10 texts each (lines: 95% intervals)", color=SOFT)
    ax.tick_params(length=0, colors=SOFT); ax.grid(axis="x", color=LINE, lw=.8); ax.set_axisbelow(True)
    for e in ax.spines.values():
        e.set_visible(False)
    fig.suptitle("Set to flag 1% of honest texts, they flag 5% to 9% of honest writers", x=.03, ha="left", size=15,
                 weight="bold", y=.975)
    ax.legend(loc="upper left", bbox_to_anchor=(-.26, 1.07), ncol=2, frameon=False, handletextpad=.3)
    fig.subplots_adjust(left=.2, right=.97, top=.87, bottom=.09)
    fig.savefig(sys.argv[1], facecolor="white")


if __name__ == "__main__":
    main()
