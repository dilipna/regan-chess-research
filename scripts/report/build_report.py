"""Build docs/TECHNICAL_REPORT.md (and optionally a PDF) from the template and the result artifacts.

Every number in the report is a placeholder filled from a JSON / CSV artifact here; nothing numeric is typed into the
template. Unresolved placeholders are an error. Re-run after any experiment that changes an artifact.

    python scripts/report/build_report.py            # Markdown only (standard library)
    python scripts/report/build_report.py --pdf      # also PDF: needs markdown-it-py and a Chrome / Edge binary
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "data" / "artifacts"
MEM = ROOT / "results" / "latentlens" / "memorization"
TEMPLATE = ROOT / "docs" / "report" / "TECHNICAL_REPORT.template.md"
OUT_MD = ROOT / "docs" / "TECHNICAL_REPORT.md"
OUT_PDF = ROOT / "docs" / "TECHNICAL_REPORT.pdf"
README_BLOCKS = {name: ROOT / "docs" / "report" / f"README_{name}.template.md" for name in ("summary", "findings")}
README = ROOT / "README.md"
REPO_URL = "https://github.com/dilipna/regan-chess-research/blob/HEAD"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def f3(x):
    return f"{x:.3f}"


def ci3(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def half_up(x: float, d: int) -> str:
    """Round exact halves up (5 of 400 = 1.25% prints as 1.3%); float formatting would print 1.2%."""
    return str(Decimal(str(round(x, 9))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def pct(x, d=1):
    return f"{half_up(100 * x, d)}%"


def cip(c, d=1):
    return f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]"


def _nz(x, d):
    """Drop the sign of values that round to zero, so the text never shows -0.000."""
    return 0.0 if abs(x) < 0.5 * 10 ** -d else x


def signed(x, d=3):
    x = _nz(x, d)
    return f"{x:+.{d}f}" if x else f"{0:.{d}f}"


def cis(c, d=3):
    return f"[{signed(c[0], d)}, {signed(c[1], d)}]"


def values() -> dict[str, str]:
    V: dict[str, str] = {}
    prov = load(ART / "provenance.json")
    m = load(ART / "metrics.json")
    ds = m["dataset"]
    V["n_games_selected"] = f"{prov['dataset_selection']['n_games_selected']:,}"
    for s in ("train", "val", "test"):
        V[f"src_{s}"] = f"{ds['n_source_games'][s]:,}"
        V[f"pg_{s}"] = f"{ds['n_player_games'][s]:,}"
        V[f"rows_{s}"] = f"{ds['n_variants'][s]:,}"
    V["mean_decisions"] = f"{ds['mean_decisions_per_player_game']:.1f}"

    # ---- Part 1: detectors
    names = {"A0_zt1": "A0", "A_stat": "A", "B_sf": "B", "C_sf_maia": "C", "D_sf_maia_seq": "D"}
    for key, s in names.items():
        e = m["experiments"][key]
        c = e["classifier"]
        V[f"auc_{s}"] = f3(c["roc_auc"])
        V[f"auc_{s}_ci"] = ci3(c["roc_auc_ci95"]) if c.get("roc_auc_ci95") else "n/a"
        V[f"pr_{s}"] = f3(c["pr_auc"])
        V[f"nfeat_{s}"] = str(e["n_features"])
        for t in c["tpr_at_fpr"]:
            tag = "1" if abs(t["target_fpr"] - 0.01) < 1e-9 else "5"
            V[f"tpr{tag}_{s}"] = f3(t["tpr"])
            V[f"fpr{tag}_{s}"] = pct(t["test_fpr"])
        if "regressor" in e:
            V[f"alpha_mae_{s}"] = f"{100 * e['regressor']['mae']:.1f}"
    D = m["experiments"]["D_sf_maia_seq"]["classifier"]
    cells = {(c["strategy"], c["level"]): c["roc_auc"] for c in D["by_cell"]}
    for strat in ("random", "selective", "subtle"):
        for lvl, tag in ((0.05, "05"), (0.2, "20"), (0.7, "70")):
            V[f"D_{strat}_{tag}"] = f3(cells[(strat, lvl)])
    shap = m["shap_global"]["classifier"]
    for i in range(3):
        V[f"shap{i + 1}"] = shap[i]["feature"]

    # ---- README summary: the same numbers the home page shows (experiments/41 collects them from the artifacts)
    home = load(ROOT / "apps" / "web" / "public" / "data" / "home.json")
    V["spot_n"] = f"{home['spot']['positions']:,}"
    V["spot_M"], V["spot_Q"] = pct(home["spot"]["maia"]), pct(home["spot"]["qwen"])
    text = home["text"]
    V["home_text_human"], V["home_text_machine"] = f"{text['human_docs']:,}", f"{text['machine_docs']:,}"
    V["home_text_fpr"], V["home_fdg_fpr"] = pct(text["ours"]["fpr"]), pct(text["fast_detectgpt"]["fpr"])
    V["home_text_tpr"], V["home_fdg_tpr"] = pct(text["ours"]["tpr"]), pct(text["fast_detectgpt"]["tpr"])
    bins = {b["label"]: b["diff"] for b in home["thinking"]["bins"]}
    V["home_fast"], V["home_slow"] = half_up(100 * bins["< 2 s"], 1), half_up(-100 * bins["30–60 s"], 1)
    V["home_share"] = pct(home["thinking"]["share_explained"], 0)
    V["home_think_n"] = f"{home['thinking']['positions']:,}"

    pe = home["people"]
    for key in ("ten", "twenty", "share"):
        V[f"pe_{key}"] = "–".join(pct(x, 0 if key == "share" else 1) for x in pe[key])
    V["pe_before"], V["pe_after"] = pct(pe["caught_before"], 0), pct(pe["caught_after"], 0)
    V["pe_writers"] = f"{pe['writers']:,}"
    V["pe_cells"], V["pe_above"], V["pe_predicted"] = str(pe["cells"]), str(pe["cells_above"]), str(pe["cells_predicted"])

    # ---- position-only control: the same positions with the engine lines removed from Qwen's prompt (experiments/42)
    po = load(ART / "position_only_control.json")
    V["po_games"], V["po_n"] = str(po["sample"]["games"]), f"{po['sample']['positions']:,}"
    V["po_random"] = pct(po["reference_random_top"])
    for tag, key in (("eng", "top_move_is_engine_first"), ("hum", "top_move_is_human"), ("two", "two_choice_picks_human")):
        for side, c in (("with", "with_lines"), ("without", "position_only")):
            V[f"po_{tag}_{side}"], V[f"po_{tag}_{side}_ci"] = pct(po[key][c]["value"]), cip(po[key][c]["ci95"])
        d = po[key]["with_minus_without"]
        V[f"po_{tag}_d"] = signed(100 * d["value"], 1)
        V[f"po_{tag}_d_ci"] = cis([100 * x for x in d["ci95"]], 1)
    V["po_two_n"] = f"{po['two_choice_picks_human']['n']:,}"
    lo, hi = po["two_choice_picks_human"]["position_only"]["ci95"]
    if not (po["top_move_is_engine_first"]["with_minus_without"]["ci95"][0] > 0 and lo < 0.5 < hi):
        raise SystemExit("the position-only control no longer supports the text in the report; rewrite it")

    pb = load(ART / "paired_bootstrap.json")
    V["pb_n_boot"] = f"{pb['n_boot']:,}"
    V["pb_clusters"] = str(pb["n_clusters"])
    for c in pb["comparisons"]:
        k = f"{names[c['from']]}{names[c['to']]}"
        V[f"d_{k}"] = signed(c["delta"], 4)
        V[f"d_{k}_ci"] = cis(c["ci95"], 4)

    # ---- three-model results on the full test split (frozen plan)
    rows = list(csv.DictReader(open(ART / "three_model_results_summary.csv", encoding="utf-8")))

    def get(table, model, metric):
        for r in rows:
            if r["table"] == table and r["model_or_comparison"] == model and r["metric"].startswith(metric) and r["status"] == "ok":
                return float(r["estimate"]), ([float(r["ci95_low"]), float(r["ci95_high"])] if r["ci95_low"] else None)
        raise KeyError((table, model, metric))

    est, c = get("task1_move_prediction", "Maia-3 79M", "top1_accuracy")
    V["full_M_top1"], V["full_M_top1_ci"] = pct(est), cip(c)
    est, c = get("task1_move_prediction", "Maia-3 79M", "top3_accuracy")
    V["full_M_top3"] = pct(est)
    est, c = get("task1_move_prediction", "Maia-3 79M", "mean_nll")
    V["full_M_nll"] = f3(est)
    for model, s in (("Regan-inspired reconstruction", "R"), ("Maia-3 79M", "M"), ("Maia-3 5M", "M5")):
        est, c = get("task2_substitutions", model, "roc_auc")
        V[f"full_t2_{s}"], V[f"full_t2_{s}_ci"] = f3(est), ci3(c)

    # ---- Qwen3-8B held-out evaluation
    q = load(ART / "qwen_heldout_results.json")
    cov = q["coverage"]
    complete = q["status"] == "complete"
    V["q_status"] = q["status"]
    V["q_games"] = str(cov["source_games"])
    V["q_games_total"] = str(cov["source_games_total"])
    V["q_pos"] = f"{cov['positions']:,}"
    V["q_pos_total"] = f"{cov['positions_total']:,}"
    V["q_t2_rows"] = f"{cov['task2_rows']:,}"
    V["q_readme_tag"] = "" if complete else " *(interim)*"
    V["q_readme_note"] = ("" if complete else
        f"> Rows marked *interim* use the {cov['source_games']} of {cov['source_games_total']} held-out test games "
        f"({cov['positions']:,} of {cov['positions_total']:,} positions) scored so far by the laptop-GPU run, a random subset of "
        "whole games since Lichess ids are random. Maia and the engine rule are evaluated on the same positions. "
        "`experiments/27` and `scripts/report/build_report.py` regenerate these rows when the run completes.")
    V["q_scope"] = (f"all {cov['source_games_total']} test source games ({cov['positions']:,} positions)" if complete else
                    f"the first {cov['source_games']} of {cov['source_games_total']} test source games in Lichess-id order "
                    f"({cov['positions']:,} of {cov['positions_total']:,} positions; ids are random, so this is a random "
                    f"subset of whole games)")
    V["q_status_note"] = ("" if complete else
                          "> **Interim.** The Qwen3-8B rows below use the test games scored so far; the run is resumable and "
                          "this report is regenerated from the same scripts when it completes. Maia and the engine rule are "
                          "evaluated on exactly the same positions, so every comparison in the table is paired.\n")
    T1 = q["task1"]["models"]
    for s in ("Q", "M", "M5"):
        mm, cc = T1[s]["metrics"], T1[s].get("ci95", {})
        V[f"q_{s}_top1"] = pct(mm["top1_accuracy"])
        V[f"q_{s}_top1_ci"] = cip(cc["top1_accuracy"]) if "top1_accuracy" in cc else ""
        V[f"q_{s}_top3"] = pct(mm["top3_accuracy"])
        V[f"q_{s}_nll"] = f3(mm["mean_nll"])
        V[f"q_{s}_rank"] = f"{mm['mean_rank']:.1f}"
        V[f"q_{s}_t1ll"] = f3(mm["t1_event_logloss"])
    V["q_R_t1ll"] = f3(T1["R"]["metrics"]["t1_event_logloss"])
    dg = q["task1_exploratory_engine_diagnostics"]
    V["q_engine_top1"] = pct(dg["engine_first_line_as_move_predictor"]["top1_accuracy"])
    V["q_engine_top1_ci"] = cip(dg["engine_first_line_as_move_predictor"]["ci95"])
    V["q_minus_engine"] = f"{100 * dg['qwen_minus_engine_reference_top1']['delta']:+.1f} pp"
    V["q_minus_engine_ci"] = "[" + ", ".join(f"{100 * x:+.1f}" for x in dg["qwen_minus_engine_reference_top1"]["ci95"]) + "]"
    neg = dg["qwen_minus_engine_reference_top1"]
    V["q_below_engine"] = f"{-100 * neg['delta']:.1f}"
    V["q_below_engine_ci"] = f"[{-100 * neg['ci95'][1]:.1f}, {-100 * neg['ci95'][0]:.1f}]"
    V["q_echo_ratio"] = f"{dg['top1_when_human_played_engine_move']['Q'] / dg['top1_when_human_did_not']['Q']:.1f}×"
    V["m_echo_ratio"] = f"{dg['top1_when_human_played_engine_move']['M'] / dg['top1_when_human_did_not']['M']:.1f}×"
    V["q_echo"] = pct(dg["qwen_top_move_equals_engine_first_line"]["rate"])
    V["m_echo"] = pct(dg["maia_top_move_equals_engine_first_line"])
    V["q_top1_when_engine"] = pct(dg["top1_when_human_played_engine_move"]["Q"])
    V["m_top1_when_engine"] = pct(dg["top1_when_human_played_engine_move"]["M"])
    V["q_top1_when_not"] = pct(dg["top1_when_human_did_not"]["Q"])
    V["m_top1_when_not"] = pct(dg["top1_when_human_did_not"]["M"])
    lp = dg.get("qwen_list_position")
    V["q_first_listed"] = pct(lp["top_move_is_first_listed"]) if lp else "n/a"
    V["q_first_uniform"] = pct(lp["uniform_expectation"]) if lp else "n/a"
    V["q_entropy"] = f"{lp['mean_normalized_entropy']:.2f}" if lp else "n/a"
    T2 = q["task2"]["models"]
    for s in ("R", "Q", "M", "M5"):
        V[f"q_t2_{s}"] = f3(T2[s]["roc_auc"])
        V[f"q_t2_{s}_ci"] = ci3(T2[s]["roc_auc_ci95"])
    for d in q["task2"]["paired_differences"]:
        V[f"q_t2_d_{d['from']}{d['to']}"] = signed(d["delta"])
        V[f"q_t2_d_{d['from']}{d['to']}_ci"] = cis(d["ci95"])
    rt = q["qwen_runtime"]
    pos = sum(s["positions"] for s in rt["sessions"])
    wall = sum(s["wall_seconds"] for s in rt["sessions"])
    V["q_throughput"] = f"{round(pos / wall * 36) * 100:,}"

    # ---- scorer verification
    v = load(ART / "qwen_packed_verification.json")["checks"]
    keymap = {"A": "A_fp32_packed_vs_full_sequence_0.6B", "B": "B_bf16_gpu_packed_vs_bf16_cpu_offload_8B",
              "C1": "C1_bf16_gpu_packed_vs_fp32_8B", "C2": "C2_bf16_cpu_offload_vs_fp32_8B",
              "C3": "C3_mixed_precision_gpu_packed_vs_fp32_8B"}
    for s, k in keymap.items():
        sm = v[k]["summary"]
        V[f"v_{s}_mean"] = f"{sm['mean_abs_logprob_diff']:.2e}" if s == "A" else f3(sm["mean_abs_logprob_diff"])
        V[f"v_{s}_max"] = f"{sm['max_abs_logprob_diff']:.2e}" if s == "A" else f3(sm["max_abs_logprob_diff"])
        V[f"v_{s}_pw"] = f"{sm['mean_prob_weighted_abs_logprob_diff']:.2e}" if s == "A" else f3(sm["mean_prob_weighted_abs_logprob_diff"])
        V[f"v_{s}_tv"] = f"{sm['max_total_variation']:.2e}" if s == "A" else f3(sm["max_total_variation"])
        V[f"v_{s}_top1"] = f"{round(sm['top1_agreement'] * sm['positions'])}/{sm['positions']}"
        V[f"v_{s}_rho"] = f"{sm['min_spearman']:.3f}"
    mx = v[keymap["A"]]["summary"]["max_abs_logprob_diff"]
    e = int(f"{mx:e}".split("e")[1])
    V["v_A_max_pretty"] = f"{mx / 10 ** e:.1f} × 10" + str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    V["v_n"] = str(v[keymap["A"]]["summary"]["positions"])

    # ---- Part 2: memorization
    S = load(MEM / "summary.json")
    V["mem_boot"] = f"{S['bootstrap']['n']:,}"
    tags = {"Qwen/Qwen3-0.6B-Base": "06", "Qwen/Qwen3-1.7B-Base": "17", "Qwen/Qwen3-4B-Base": "4", "Qwen/Qwen3-8B-Base": "8"}
    by_src = {}
    for mod in S["models"]:
        t = tags[mod["model_id"]]
        V[f"mem_layers_{t}"] = str(mod["n_layers"])
        V[f"mem_params_{t}"] = f"{mod['n_parameters'] / 1e9:.2f}B"
        for tier, tv in mod["tiers"].items():
            V[f"mem_{t}_{tier}"] = pct(tv["top1_recall_mean"])
            V[f"mem_{t}_{tier}_ci"] = cip(tv["top1_recall_ci95"])
            V[f"mem_{t}_{tier}_nll"] = f"{tv['nll_nats_per_token_mean']:.2f}"
            V[f"mem_{t}_{tier}_emerge"] = f"{tv['median_relative_emergence_depth']:.2f}"
            curve = tv["top1_rate_by_relative_depth"]
            final = curve[-1][1]
            half = next(dep for dep, r in curve if r >= 0.5 * final)
            V[f"mem_{t}_{tier}_half"] = f"{half:.2f}"
        by_src[t] = mod["tiers"]["famous"]["top1_recall_by_source"]
        fo = mod["contrasts"]["famous_minus_original"]
        V[f"mem_{t}_gap"] = signed(fo["mean"], 2)
        V[f"mem_{t}_gap_ci"] = cis(fo["ci95"], 2)
        V[f"mem_{t}_gap_pos"] = f"{fo['sources_positive']}/{fo['n_sources']}"
        V[f"mem_{t}_gap_p"] = f"{fo['sign_test_p_two_sided']:.3f}"
        dor = mod["contrasts"]["deep_minus_original"]
        V[f"mem_{t}_dgap"] = signed(dor["mean"], 2)
        V[f"mem_{t}_dgap_ci"] = cis(dor["ci95"], 2)
    V["mem_max_first_half"] = pct(max(r for mod in S["models"] for dep, r in
                                      mod["tiers"]["famous"]["top1_rate_by_relative_depth"] if dep <= 0.5))
    origs = [mod["tiers"]["original"]["top1_recall_mean"] for mod in S["models"]]
    V["mem_orig_min"], V["mem_orig_max"] = pct(min(origs)), pct(max(origs))
    V["mem_8_below_4"] = f"{sum(by_src['8'][s] < by_src['4'][s] for s in by_src['4'])}/{len(by_src['4'])}"
    xc = load(MEM / "crosscheck_qwen3-8b.json")
    diffs = [p["mean_abs_diff"] for p in xc["passages"]]
    V["xc_min"], V["xc_max"] = f"{min(diffs):.3f}", f"{max(diffs):.3f}"
    sha = load(MEM / "checkpoint_sha_qwen3-8b-base.json")
    V["sha_ok"] = "all match" if sha["all_match"] else "MISMATCH"
    V["sha_n"] = str(len(sha["shards"]))
    man = load(ROOT / "scripts/latentlens/passages/memorization/manifest.json")
    V["mem_n_sources"] = str(len(man["sources"]))
    V["mem_tokens"] = str(man["score_tokens"])
    V["mem_min_chars"] = str(man["min_chars"])


    # ---- loglog-linear vs softmax (experiments/30)
    L = load(ART / "loglog_vs_softmax.json")
    lc = L["coverage"]
    ll_complete = L["status"] == "complete"
    V["ll_train_pos"], V["ll_train_games"] = f"{lc['train_positions']:,}", str(lc["train_games"])
    V["ll_test_pos"], V["ll_test_games"] = f"{lc['test_positions']:,}", str(lc["test_games"])
    V["ll_test_games_total"] = str(lc["test_games_total"])
    V["ll_tag"] = "" if ll_complete else " *(interim)*"
    V["ll_status_note"] = ("" if ll_complete else
        f"> **Interim.** Evaluated on the {lc['test_games']} of {lc['test_games_total']} test games valued so far (whole "
        "games, random by Lichess id); the valuation run is resumable and this section is regenerated when it completes.\n")
    dd = {(d["from"], d["to"]): d for d in L["paired_differences"]}
    for key, (a, b2) in {"LL2": ("SM2_scaled", "LL2_scaled"), "SM1": ("SM2_scaled", "SM1_scaled"),
                         "LL1": ("SM2_scaled", "LL1_scaled"), "scale": ("SM2_scaled", "SM2_raw"),
                         "mom": ("LL2_scaled", "LL2_scaled_moments")}.items():
        V[f"ll_d_{key}"] = signed(dd[(a, b2)]["delta_mean_nll"])
        V[f"ll_d_{key}_ci"] = cis(dd[(a, b2)]["ci95"])
    V["ll_d_maia"] = signed(L["test"]["MAIA"]["mean_nll"] - L["test"]["SM2_scaled"]["mean_nll"], 2)
    V["ll_nll_sm2"] = f3(L["test"]["SM2_scaled"]["mean_nll"])
    V["ll_nll_unif"] = f3(L["test"]["UNIF"]["mean_nll"])
    sh = L["choice_share_by_value_loss"]
    for k in ("SM2", "LL2"):
        r = sh[f"{k}_scaled"]["observed_over_predicted"]
        V[f"ll_best_{k}"], V[f"ll_blunder_{k}"] = f"{r[0]:.2f}", f"{r[-1]:.2f}"
        fits = L["fits"][f"{k}_scaled"].values()
        V[f"ll_ev_mae_{k}"] = f"{sum(abs(f['test_projected_ev_rate'] - f['test_actual_ev_rate']) for f in fits) / len(fits):.3f}"
        V[f"ll_asd_mae_{k}"] = f"{sum(abs(f['test_projected_asd'] - f['test_actual_asd']) for f in fits) / len(fits):.3f}"
        b = sh[f"{k}_scaled"]
        V[f"ll_x2_{k}"] = f"{sum((o - q) ** 2 / q for o, q in zip(b['observed_choices'], b['predicted_choices'])):.1f}"
    V["ll_d_mom_sm"] = signed(dd[("SM2_scaled", "SM2_scaled_moments")]["delta_mean_nll"])
    V["ll_d_mom_sm_ci"] = cis(dd[("SM2_scaled", "SM2_scaled_moments")]["ci95"])
    V["ll_d_ll_scale"] = signed(dd[("LL2_scaled", "LL2_raw")]["delta_mean_nll"])
    V["ll_d_ll_scale_ci"] = cis(dd[("LL2_scaled", "LL2_raw")]["ci95"])
    V["ll_d_LL2_raw"] = signed(dd[("SM2_raw", "LL2_raw")]["delta_mean_nll"])
    V["ll_d_LL2_raw_ci"] = cis(dd[("SM2_raw", "LL2_raw")]["ci95"])
    V["ll_nll_ll2"] = f3(L["test"]["LL2_scaled"]["mean_nll"])
    V["ll_nll_maia"] = f3(L["test"]["MAIA"]["mean_nll"])
    V["ll_n_boot"] = f"{L['bootstrap']['n']:,}"
    # per-band table: fitted parameters, held-out paired difference, projected vs actual aggregate statistics
    rows = ["| Elo band | Positions (games) | Softmax *s*, *c* | Loglog *s*, *c* | ΔNLL loglog − softmax [95% CI] "
            "| Best-move rate: actual / softmax / loglog | ASD: actual / softmax / loglog |", "|---|---|---|---|---|---|---|"]
    for band in L["bands"]:
        bb, fs, fl = L["by_band"][band], L["fits"]["SM2_scaled"][band], L["fits"]["LL2_scaled"][band]
        rows.append(f"| {band.replace('-', '–')} | {bb['positions']:,} ({bb['games']}) | {fs['s']:.3f}, {fs['c']:.2f} | "
                    f"{fl['s']:.3f}, {fl['c']:.2f} | {signed(bb['delta_LL2_minus_SM2'])} {cis(bb['ci95'])} | "
                    f"{fs['test_actual_ev_rate']:.3f} / {fs['test_projected_ev_rate']:.3f} / {fl['test_projected_ev_rate']:.3f} | "
                    f"{fs['test_actual_asd']:.3f} / {fs['test_projected_asd']:.3f} / {fl['test_projected_asd']:.3f} |")
    V["ll_band_table"] = "\n".join(rows)
    V["ll_bands_ci_all_include_0"] = "all" if all(v["ci95"][0] <= 0 <= v["ci95"][1] for v in L["by_band"].values()) else "not all"
    bs, bl = sh["SM2_scaled"], sh["LL2_scaled"]
    rows = ["| Value lost (pawns) | Observed | Softmax predicted | Loglog predicted | Obs ÷ pred, softmax | Obs ÷ pred, loglog |",
            "|---|---|---|---|---|---|"]
    for i, lab in enumerate(bs["bins_pawns"]):
        rows.append(f"| {lab} | {bs['observed_choices'][i]:,.0f} | {bs['predicted_choices'][i]:,.1f} | "
                    f"{bl['predicted_choices'][i]:,.1f} | {bs['observed_over_predicted'][i]:.2f} | {bl['observed_over_predicted'][i]:.2f} |")
    V["ll_bins_table"] = "\n".join(rows)

    # the report's prose makes directional claims about this result; refuse to render if the data stop supporting them
    ll2, sm1, ll1 = dd[("SM2_scaled", "LL2_scaled")], dd[("SM2_scaled", "SM1_scaled")], dd[("SM2_scaled", "LL1_scaled")]
    b_ll, b_sm = sh["LL2_scaled"]["observed_over_predicted"], sh["SM2_scaled"]["observed_over_predicted"]
    claims = {
        "two-parameter links fit equally (CI includes 0)": ll2["ci95"][0] <= 0 <= ll2["ci95"][1],
        "one-parameter softmax beats one-parameter loglog": ll1["ci95"][0] > sm1["ci95"][1] or
                                                           dd[("SM1_scaled", "LL1_scaled")]["ci95"][0] > 0,
        "exponent c helps softmax": sm1["ci95"][0] > 0,
        "loglog closer to calibrated on best-move share": abs(b_ll[0] - 1) < abs(b_sm[0] - 1),
        "loglog lower best-move-rate error": float(V["ll_ev_mae_LL2"]) < float(V["ll_ev_mae_SM2"]),
        "loglog over-predicts large blunders more": b_ll[-1] < b_sm[-1] and b_ll[-1] < 1,
        "softmax lower ASD error": float(V["ll_asd_mae_SM2"]) < float(V["ll_asd_mae_LL2"]),
        "softmax closer over all bins (Pearson X2)": float(V["ll_x2_SM2"]) < float(V["ll_x2_LL2"]),
        "scaling makes no difference to softmax": dd[("SM2_scaled", "SM2_raw")]["ci95"][0] <= 0 <= dd[("SM2_scaled", "SM2_raw")]["ci95"][1],
        "loglog fits better on raw values": dd[("LL2_scaled", "LL2_raw")]["ci95"][1] < 0,
        "moment fit costs loglog more than softmax": dd[("LL2_scaled", "LL2_scaled_moments")]["delta_mean_nll"] >
                                                     dd[("SM2_scaled", "SM2_scaled_moments")]["delta_mean_nll"],
    }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"report prose on the loglog test is no longer supported by the data: {broken}")

    # frequentist AI-text detector: same values (and claim checks) as the paper draft
    sp = importlib.util.spec_from_file_location("build_paper_textdet", Path(__file__).with_name("build_paper_textdet.py"))
    bpt = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(bpt)
    V.update(bpt.values())

    # thinking time vs decision quality: same values (and claim checks) as its paper draft
    sp = importlib.util.spec_from_file_location("build_paper_thinking", Path(__file__).with_name("build_paper_thinking.py"))
    bpth = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(bpth)
    V.update(bpth.values())

    V["date"] = time.strftime("%Y-%m-%d")
    return V


def fill(text: str, V: dict[str, str]) -> str:
    missing = sorted({k for k in re.findall(r"\{\{(\w+)\}\}", text) if k not in V})
    if missing:
        raise SystemExit(f"unresolved placeholders: {missing}")
    return re.sub(r"\{\{(\w+)\}\}", lambda mo: V[mo.group(1)], text)


CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: "Charter", "Georgia", "Cambria", serif; font-variant-numeric: lining-nums; font-size: 10.3pt; line-height: 1.42; color: #111; }
h1 { font-size: 17pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 12.5pt; margin: 16pt 0 4pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt; }
h3 { font-size: 10.8pt; margin: 10pt 0 3pt; }
p, li { text-align: justify; hyphens: auto; }
table { border-collapse: collapse; margin: 6pt auto 8pt; font-size: 8.9pt; font-variant-numeric: lining-nums tabular-nums; page-break-inside: avoid; }
th, td { border-top: 0.5pt solid #bbb; border-bottom: 0.5pt solid #bbb; padding: 2.5pt 6pt; vertical-align: top; }
th { background: #f2f2f2; }
img { display: block; max-width: 92%; margin: 6pt auto 2pt; page-break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 8pt; border-left: 2.5pt solid #888; background: #f6f6f6; }
blockquote p { margin: 0; }
code { font-family: "Consolas", monospace; font-size: 8.8pt; }
pre { font-size: 8.4pt; background: #f6f6f6; padding: 6pt; white-space: pre-wrap; }
a { color: #0b4f9c; text-decoration: none; }
em.cap, p.cap { font-size: 8.9pt; }
"""


def build_pdf(md_text: str, out_pdf: Path | None = None, base: Path | None = None, title: str = "Technical report") -> None:
    from markdown_it import MarkdownIt

    out_pdf = out_pdf or OUT_PDF
    html = MarkdownIt("commonmark", {"html": True}).enable("table").render(md_text)
    figs = base or ROOT / "docs"
    html = re.sub(r'src="([^"]+)"', lambda mo: f'src="{(figs / mo.group(1)).resolve().as_uri()}"', html)
    # relative links would resolve to the temporary build folder, so send them to the repository instead
    html = re.sub(r'href="(?![a-z]+:|#)([^"]+)"',
                  lambda mo: f'href="{REPO_URL}/{(figs / mo.group(1)).resolve().relative_to(ROOT).as_posix()}"', html)
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head><body>{html}</body></html>"
    browsers = [Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
                Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
                Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")]
    exe = next((str(b) for b in browsers if b.exists()), None) or shutil.which("chrome") or shutil.which("chromium")
    if not exe:
        raise SystemExit("no Chrome / Edge / Chromium found for PDF output")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(doc, encoding="utf-8")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}/profile",
                        f"--print-to-pdf={out_pdf}", page.as_uri()], check=True, capture_output=True, timeout=180)
    print("wrote", out_pdf.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    md = fill(TEMPLATE.read_text(encoding="utf-8"), values())
    header = ("<!-- Generated by scripts/report/build_report.py from docs/report/TECHNICAL_REPORT.template.md and the "
              "result artifacts. Edit the template, not this file. -->\n\n")
    OUT_MD.write_text(header + md, encoding="utf-8")
    print("wrote", OUT_MD.relative_to(ROOT))
    readme = README.read_text(encoding="utf-8")
    for name, template in README_BLOCKS.items():
        block = fill(template.read_text(encoding="utf-8"), values()).strip()
        readme, n = re.subn(rf"(<!-- {name}:begin[^>]*-->\n).*?(<!-- {name}:end -->)",
                            lambda mo: mo.group(1) + block + "\n" + mo.group(2), readme, flags=re.S)
        if n != 1:
            raise SystemExit(f"README {name} markers not found")
    README.write_text(readme, encoding="utf-8")
    print("updated", README.relative_to(ROOT), "summary and findings")
    if args.pdf:
        build_pdf(md)


if __name__ == "__main__":
    main()
