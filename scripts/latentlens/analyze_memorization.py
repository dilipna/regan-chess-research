"""Analyse the memorization-scaling runs (no model is run here).

Inputs : results/latentlens/memorization/qwen3-*.json  (scripts/latentlens/run_memorization_scaling.py)
Outputs: results/latentlens/memorization/summary.json
         docs/figures/memorization_scaling.{svg,png}   top-1 recall vs model size, one line per tier
         docs/figures/memorization_depth.{svg,png}     top-1 rate of the diagnostic projection vs relative depth (8B)

Statistics. The unit of replication is the SOURCE (8 sources, each contributing one passage per tier), so intervals
are percentile bootstraps over sources (10,000 resamples, seed 0) and tier contrasts are paired within source; with
8 sources a sign test is also reported (two-sided exact binomial). Token-level counts are descriptive only, because
tokens of one passage are not independent.

Run: .venv/Scripts/python scripts/latentlens/analyze_memorization.py   (numpy + matplotlib only)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "latentlens" / "memorization"
FIG = ROOT / "docs" / "figures"
TIERS = ("famous", "deep", "original")
TIER_LABEL = {"famous": "Famous opening", "deep": "Mid-book passage", "original": "New text (never published)"}
COLORS = {"famous": "#257de0", "deep": "#f47230", "original": "#00b894"}       # categorical slots 1-3
SIZE_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]                         # ordinal blue 250/400/550/700
N_BOOT, SEED = 10_000, 0


def boot_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    m = values[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sign_test(diffs: np.ndarray) -> float:
    pos, neg = int((diffs > 0).sum()), int((diffs < 0).sum())
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def load() -> list[dict]:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RES.glob("qwen3-*.json"))]
    return sorted(runs, key=lambda r: r["n_parameters"] or 0)


def analyse(runs: list[dict]) -> dict:
    rng = np.random.default_rng(SEED)
    out = {"generator": "scripts/latentlens/analyze_memorization.py", "unit_of_replication": "source (8)",
           "bootstrap": {"n": N_BOOT, "seed": SEED, "kind": "percentile, resampling sources"}, "models": []}
    for r in runs:
        L = r["n_layers"]
        P = {(p["source"], p["tier"]): p for p in r["passages"]}
        sources = sorted({s for s, _ in P})
        m = {"model_id": r["model_id"], "revision": r["revision"], "n_parameters": r["n_parameters"], "n_layers": L,
             "tiers": {}, "contrasts": {}}
        rec = {t: np.array([P[(s, t)]["top1_recall"] for s in sources]) for t in TIERS}
        nll = {t: np.array([-P[(s, t)]["mean_logp_true"] for s in sources]) for t in TIERS}
        for t in TIERS:
            em = [e / L for s in sources for e in P[(s, t)]["emergence_depth"] if e is not None]
            curve = np.mean([P[(s, t)]["top1_rate_by_depth"] for s in sources], axis=0)
            m["tiers"][t] = {"top1_recall_mean": float(rec[t].mean()), "top1_recall_ci95": boot_ci(rec[t], rng),
                             "top1_recall_by_source": dict(zip(sources, rec[t].round(4).tolist())),
                             "nll_nats_per_token_mean": float(nll[t].mean()), "nll_ci95": boot_ci(nll[t], rng),
                             "median_relative_emergence_depth": float(np.median(em)) if em else None,
                             "n_correct_tokens": len(em),
                             "top1_rate_by_relative_depth": [[k / L, float(v)] for k, v in enumerate(curve)]}
        for a, b in (("famous", "original"), ("famous", "deep"), ("deep", "original")):
            d = rec[a] - rec[b]
            m["contrasts"][f"{a}_minus_{b}"] = {"mean": float(d.mean()), "ci95": boot_ci(d, rng),
                                                "sources_positive": int((d > 0).sum()), "n_sources": len(d),
                                                "sign_test_p_two_sided": sign_test(d)}
        # paired emergence-depth contrast on tokens the model gets right, famous vs original (per-source medians)
        med = {t: np.array([np.median([e / L for e in P[(s, t)]["emergence_depth"] if e is not None] or [np.nan])
                            for s in sources]) for t in ("famous", "original")}
        d = med["famous"] - med["original"]
        d = d[~np.isnan(d)]
        m["contrasts"]["emergence_depth_famous_minus_original"] = {
            "mean": float(d.mean()), "ci95": boot_ci(d, rng), "sources_earlier": int((d < 0).sum()), "n_sources": len(d),
            "sign_test_p_two_sided": sign_test(d),
            "note": "per-source median relative depth at which a correctly predicted token becomes and stays top-1 "
                    "under the diagnostic projection; negative = famous text resolves earlier"}
        out["models"].append(m)
    # scale trend: OLS slope of source-level recall on log10(parameters), per tier
    if len(runs) >= 3:
        out["scale_trend"] = {}
        for t in TIERS:
            xs, ys = [], []
            for m in out["models"]:
                for v in m["tiers"][t]["top1_recall_by_source"].values():
                    xs.append(math.log10(m["n_parameters"]))
                    ys.append(v)
            x, y = np.array(xs), np.array(ys)
            slope = float(np.polyfit(x, y, 1)[0])
            out["scale_trend"][t] = {"slope_recall_per_decade_of_parameters": slope}
    return out


def figures(summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.spines.top": False, "axes.spines.right": False})
    FIG.mkdir(parents=True, exist_ok=True)
    models = summary["models"]
    x = [m["n_parameters"] / 1e9 for m in models]

    # ---- 1. recall vs size
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for t in TIERS:
        y = [m["tiers"][t]["top1_recall_mean"] * 100 for m in models]
        lo = [m["tiers"][t]["top1_recall_ci95"][0] * 100 for m in models]
        hi = [m["tiers"][t]["top1_recall_ci95"][1] * 100 for m in models]
        ax.fill_between(x, lo, hi, color=COLORS[t], alpha=0.12, linewidth=0)
        ax.plot(x, y, color=COLORS[t], linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                markeredgewidth=1.5)
        ax.annotate(TIER_LABEL[t], (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    color="#191919", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.1f}B" if v < 1 else f"{v:.1f}B".replace(".0B", "B") for v in x])
    ax.minorticks_off()
    ax.set_xlim(x[0] * 0.8, x[-1] * 4.2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Qwen3 base model size (parameters, log scale)")
    ax.set_ylabel("Next-token top-1 recall (%)")
    ax.set_title("Verbatim recall is not monotonic in model size", loc="left", fontsize=11,
                 color="#191919")
    fig.text(0.01, 0.005, "Mean over 8 public-domain sources (first 160 tokens each); band = 95% bootstrap CI over sources.",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("svg", "png"):
        fig.savefig(FIG / f"memorization_scaling.{ext}")
    plt.close(fig)

    # ---- 2. depth curves for the largest model
    big = models[-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for t in TIERS:
        c = np.array(big["tiers"][t]["top1_rate_by_relative_depth"])
        ax.plot(c[:, 0], c[:, 1] * 100, color=COLORS[t], linewidth=2)
        ax.annotate(TIER_LABEL[t], (c[-1, 0], c[-1, 1] * 100), xytext=(6, 0), textcoords="offset points",
                    va="center", color="#191919", fontsize=9)
    ax.set_xlim(0, 1.42)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["embed", "25%", "50%", "75%", "output"])
    ax.set_ylim(0, 100)
    ax.set_xlabel(f"Relative depth in {big['model_id'].split('/')[-1]} ({big['n_layers']} blocks)")
    ax.set_ylabel("True next token ranked first (%)")
    ax.set_title("Where recall appears: the logit lens at every block", loc="left", fontsize=11, color="#191919")
    fig.text(0.01, 0.005, "Diagnostic projection (final norm + LM head on the residual stream); only the last point is "
             "the model's actual output.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("svg", "png"):
        fig.savefig(FIG / f"memorization_depth.{ext}")
    plt.close(fig)


def main():
    runs = load()
    if not runs:
        raise SystemExit("no memorization runs found; run run_memorization_scaling.py first")
    summary = analyse(runs)
    (RES / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for m in summary["models"]:
        t = m["tiers"]
        print(f"{m['model_id']:24s} " + "  ".join(
            f"{k} {t[k]['top1_recall_mean']:.3f} [{t[k]['top1_recall_ci95'][0]:.3f},{t[k]['top1_recall_ci95'][1]:.3f}]"
            for k in TIERS) + f"  | famous-original {m['contrasts']['famous_minus_original']['mean']:+.3f}"
            f" ({m['contrasts']['famous_minus_original']['sources_positive']}/8)")
    figures(summary)
    print("->", RES / "summary.json", "and docs/figures/memorization_*.{svg,png}")


if __name__ == "__main__":
    main()
