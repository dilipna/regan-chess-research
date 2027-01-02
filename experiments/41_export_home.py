"""Collect the few numbers the website's home page shows, from the result files (additive; computes nothing new).

Outputs: apps/web/public/data/home.json and memory_sizes.json (the four-size comparison on the Recall page).
tests/test_home_export.py checks every value against its source file.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "artifacts"
MEM = ROOT / "results" / "latentlens" / "memorization" / "summary.json"
PEOPLE = ROOT / "false_accusations" / "studies" / "writers" / "results" / "results.json"
OUT = ROOT / "apps" / "web" / "public" / "data" / "home.json"
SIZES = OUT.with_name("memory_sizes.json")
DEPTH_STEPS = 20  # the depth curves are read every 5% of a model's blocks


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def people() -> dict:
    """Honest writers flagged once ten of their texts are checked (ranges over four detectors, bar at 1% of single texts)."""
    res = load(PEOPLE)
    assert res["made up"] is False and res["decisions"]["1"] == "general"

    def span(cells: list, rule: str, k: str = "10") -> list[float]:
        v = [c["rates"][k]["0.01"][rule]["value"] for c in cells if k in c["rates"]]
        return [min(v), max(v)]

    cells, caught = res["cells"], res["other"]["desklib"]["power"]["hat gpt-5.4, 100% AI"]
    shares = [c["writer share"]["value"] for c in cells]
    return {
        "writers": 3000, "detectors": len(res["other"]), "cells": len(cells),       # writers: the plan's three main sources
        "cells_above": res["decisions"]["cells that reject"], "cells_predicted": res["decisions"]["2"]["inside"],
        "sources": [{"label": label, "single": span(rows, "single text"), "ten": span(rows, "combined"),
                     "corrected": span(rows, "corrected by writers")}
                    for key, label in (("abstracts", "Paper abstracts"), ("answers", "Online answers"), ("blogs", "Blog posts"))
                    for rows in [[c for c in cells if c["source"] == key]]],
        "ten": span(cells, "combined"), "twenty": span(cells, "combined", "20"), "share": [min(shares), max(shares)],
        "caught_before": caught["combined, own bar"]["value"], "caught_after": caught["corrected by writers, own bar"]["value"],
    }


def build() -> dict:
    metrics, spot = load(ART / "metrics.json"), load(ART / "spot_the_human.json")
    paired, qwen = load(ART / "paired_bootstrap.json"), load(ART / "qwen_heldout_results.json")
    tt, td, mem = load(ART / "thinking_time.json"), load(ART / "textdet_q06i.json"), load(MEM)
    depth, control = load(ART / "thinking_depth.json"), load(ART / "position_only_control.json")
    assert qwen["status"] == "complete"

    exp = metrics["experiments"]
    step = next(c for c in paired["comparisons"] if c["from"] == "B_sf" and c["to"] == "C_sf_maia")
    t1 = qwen["task1"]["models"]
    est = tt["models"]["LL2_raw"]["estimates"]
    spent = tt["models"]["LL2_raw"]["tables"]["by_spent"]
    lodo, by_len = td["leave_one_domain_out"], td["by_length"]

    def worst(det: str) -> dict:
        cells = [(f"held-out {d}", v[det]["fpr"]) for d, v in lodo.items()] + [(f"{n} tokens", v[det]["fpr"]) for n, v in by_len.items()]
        where, fpr = max(cells, key=lambda c: c[1])
        return {"where": where, "fpr": fpr, "tpr": td["detectors"][det]["tpr"], "fpr_same_domain": td["detectors"][det]["fpr"]}

    return {
        "generator": "experiments/41_export_home.py",
        "detection": {
            "games": qwen["coverage"]["source_games"],
            "bars": [{"key": k, "label": lab, "auc": exp[k]["classifier"]["roc_auc"], "ci95": exp[k]["classifier"]["roc_auc_ci95"]}
                     for k, lab in (("B_sf", "Engine statistics"), ("C_sf_maia", "+ model of human play"), ("D_sf_maia_seq", "+ order of moves"))],
            "gain": {"delta": step["delta"], "ci95": step["ci95"]},
        },
        "prediction": {
            "positions": qwen["coverage"]["positions"],
            "maia": t1["M"]["metrics"]["top1_accuracy"], "qwen": t1["Q"]["metrics"]["top1_accuracy"],
            "engine_rule": qwen["task1_exploratory_engine_diagnostics"]["engine_first_line_as_move_predictor"]["top1_accuracy"],
        },
        "spot": {"positions": spot["pool"]["positions"], "maia": spot["models"]["M"]["accuracy"], "qwen": spot["models"]["Q"]["accuracy"]},
        "control": {
            "games": control["sample"]["games"], "human_without": control["top_move_is_human"]["position_only"]["value"],
            "human_with": control["top_move_is_human"]["with_lines"]["value"], "random": control["reference_random_top"],
        },
        "thinking": {
            "positions": tt["data"]["positions"], "share_explained": depth["share_of_h1_slope_explained"],
            "bins": [{"label": lab, "n": int(spent[lab]["n"]), "diff": est[f"spent{i}_ev"]["value"], "ci95": est[f"spent{i}_ev"]["ci95"]}
                     for i, lab in enumerate(tt["bins"]["spent"])],
        },
        "text": {
            "scorer": td["scoring"]["scorer"], "human_docs": td["data"]["test_human"], "machine_docs": td["data"]["test_machine"],
            "nominal": td["alpha"], "ours": worst("regan_primary_nominal"), "fast_detectgpt": worst("fdg_conformal"),
        },
        "memory": [{"model": m["model_id"].split("/")[-1].replace("-Base", ""), "famous": m["tiers"]["famous"]["top1_recall_mean"],
                    "new": m["tiers"]["original"]["top1_recall_mean"]} for m in mem["models"]],
        "people": people(),
    }


def build_sizes() -> dict:
    mem = load(MEM)

    def at_depth(curve: list, share: float) -> float:
        """The reading after the last block at or below this share of the model's depth (no interpolation)."""
        return [rate for depth, rate in curve if depth <= share + 1e-9][-1]

    def tier(t: dict) -> dict:
        return {"recall": t["top1_recall_mean"], "ci95": t["top1_recall_ci95"]}

    return {
        "generator": "experiments/41_export_home.py",
        "sources": len(mem["models"][0]["tiers"]["famous"]["top1_recall_by_source"]),
        "models": [{
            "model": m["model_id"].split("/")[-1].replace("-Base", ""), "blocks": m["n_layers"],
            "famous": tier(m["tiers"]["famous"]), "deep": tier(m["tiers"]["deep"]), "original": tier(m["tiers"]["original"]),
            "famous_by_depth": [at_depth(m["tiers"]["famous"]["top1_rate_by_relative_depth"], k / DEPTH_STEPS)
                                for k in range(DEPTH_STEPS + 1)],
        } for m in mem["models"]],
    }


if __name__ == "__main__":
    for path, data in ((OUT, build()), (SIZES, build_sizes())):
        path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print("wrote", path.relative_to(ROOT))
