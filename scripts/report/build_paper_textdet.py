"""Generate the text-detector paper draft (docs/paper/textdet.md, optional PDF) from the result artifacts.

Every number comes from data/artifacts/textdet_q06.json (and textdet_q06i.json / textdet_q17.json when present).
The build stops if a directional claim in the template is no longer supported by the data.

    .venv-latent/Scripts/python scripts/report/build_paper_textdet.py [--pdf]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs" / "paper"
ART = ROOT / "data" / "artifacts"
TEMPLATE = PAPER / "textdet.template.md"
OUT_MD, OUT_PDF = PAPER / "textdet.md", PAPER / "textdet.pdf"

_spec = importlib.util.spec_from_file_location("build_report", Path(__file__).with_name("build_report.py"))
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)

RAW = {"binoculars_conformal": "Binoculars", "lrr_conformal": "LRR", "logrank_conformal": "log-rank",
       "loglik_conformal": "log-likelihood", "entropy_conformal": "entropy", "gltr_top1_conformal": "GLTR"}
ZROWS = [("fdg", "Fast-DetectGPT z (one model)"), ("fdg_x", "Fast-DetectGPT z (two models)"),
         ("SM2_mm", "Regan MM z, raw"), ("SM2_asd", "Regan ASD z, raw"), ("SM2_comb_cal", "Regan z, standardised")]
POWER = [("regan_primary_conformal", "Regan z (pre-specified)"), ("regan_asd_conformal", "Regan ASD z (post hoc)"),
         ("fdg_conformal", "Fast-DetectGPT"), ("fdg_x_conformal", "Fast-DetectGPT, two models"),
         ("binoculars_conformal", "Binoculars"), ("lrr_conformal", "LRR"), ("logrank_conformal", "Log-rank"),
         ("loglik_conformal", "Log-likelihood"), ("entropy_conformal", "Entropy"), ("gltr_top1_conformal", "GLTR top-1")]


def pc(x, d=1):
    return f"{br.half_up(100 * x, d)}%"


def load(tag):
    f = ART / f"textdet_{tag}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def values() -> dict[str, str]:
    R = load("q06")
    if R is None:
        raise SystemExit("run experiments/34_textdet_eval.py --tag q06 first")
    Ri, Rq = load("q06i"), load("q17")
    D, det, hm = R["data"], R["detectors"], R["human_model"]
    lodo, bl, zd = R["leave_one_domain_out"], R["by_length"], R["z_distribution"]
    sm2, lc = hm["params"]["SM2"], hm["link_comparison"]
    V = {"td_status": "" if R["status"] == "complete" else " (interim)",
         "td_n_calib_human": f"{D['calib_human']:,}", "td_n_test_human": f"{D['test_human']:,}",
         "td_n_test_machine": f"{D['test_machine']:,}", "td_n_poetry_machine": f"{D['by_domain']['poetry']['test_machine']:,}",
         "td_tok_med_h": f"{D['tokens_median']['human']:.0f}", "td_tok_med_m": f"{D['tokens_median']['machine']:.0f}",
         "td_n_boot": f"{R['n_boot']:,}", "td_fit_tokens": f"{D['fit_tokens']:,}",
         "td_s": f"{sm2['s']:.2f}", "td_c": f"{sm2['c']:.2f}"}
    d = lc["SM2_minus_UNT"]
    V["td_sm2_unt"], V["td_sm2_unt_ci"] = f"{-d['nll']:.5f}", f"95% CI {-d['ci95'][1]:.5f} to {-d['ci95'][0]:.5f}"
    d = lc["LL2_minus_SM2"]
    V["td_ll2_sm2"], V["td_ll2_sm2_ci"] = f"{d['nll']:.3f}", f"95% CI {d['ci95'][0]:.3f} to {d['ci95'][1]:.3f}"

    # z table on held-out human texts
    rows = []
    for k, lab in ZROWS:
        if k in zd:
            z = zd[k]
            mean = z["test_mean"] if abs(z["test_mean"]) >= 0.005 else 0.0
            rows.append(f"| {lab} | {mean:+.2f}".replace("+0.00", "0.00") + f" | {z['test_sd']:.2f} | {pc(z['test_fpr_nominal']['0.05'])} | "
                        f"{pc(z['test_fpr_nominal']['0.01'])} |")
    V["td_ztable"] = "\n".join(rows)
    V["td_fdgx_sd"], V["td_fdgx_fpr1"] = f"{zd['fdg_x']['test_sd']:.2f}", pc(zd["fdg_x"]["test_fpr_nominal"]["0.01"])

    # domain shift and length
    zkeys = ("regan_primary_nominal", "fdg_nominal")
    zmax = max(lodo[dm][k]["fpr"] for dm in lodo for k in zkeys)
    V["td_lodo_z_max"] = pc(zmax)
    abs_ = sorted(((lodo["abstracts"][k]["fpr"], n) for k, n in RAW.items() if k in lodo["abstracts"]))
    V["td_lodo_abs"] = f"{pc(abs_[0][0])} ({abs_[0][1]}) to {pc(abs_[-1][0])} ({abs_[-1][1]})"
    V["td_lodo_abs_max"] = pc(abs_[-1][0])
    bn = max(lodo[dm][k]["fpr"] for dm in ("books", "news") for k in RAW if k in lodo[dm])
    V["td_lodo_bn_max"] = pc(bn)
    V["td_len64_bino"], V["td_len128_bino"] = pc(bl["64"]["binoculars_conformal"]["fpr"]), pc(bl["128"]["binoculars_conformal"]["fpr"])
    lz = [bl[L][k]["fpr"] for L in bl for k in zkeys]
    V["td_len_z_min"], V["td_len_z_max"] = pc(min(lz)), pc(max(lz))

    # power
    rows = []
    for k, lab in POWER:
        if k in det:
            x = det[k]
            rows.append(f"| {lab} | {pc(x['tpr'])} | {pc(x['tpr_ci95'][0])} to {pc(x['tpr_ci95'][1])} | {x['auroc']:.3f} |")
    V["td_power_table"] = "\n".join(rows)
    V["td_tpr_primary"], V["td_tpr_fdg"] = pc(det["regan_primary_conformal"]["tpr"]), pc(det["fdg_conformal"]["tpr"])
    V["td_tpr_bino"], V["td_tpr_asd"] = pc(det["binoculars_conformal"]["tpr"]), pc(det["regan_asd_conformal"]["tpr"])
    V["td_tpr_mm"] = pc(det["regan_mm_nominal"]["tpr"])
    c = R["comparisons"]["fdg_conformal"]
    V["td_tpr_diff_fdg"] = f"{100 * c['tpr_diff']:+.1f}"
    V["td_tpr_diff_fdg_ci"] = f"95% CI {100 * c['tpr_diff_ci95'][0]:+.1f} to {100 * c['tpr_diff_ci95'][1]:+.1f}"
    V["td_auroc_lrr"] = f"{det['lrr_conformal']['auroc']:.3f}"

    V["td_instruct_section"] = instruct_section(Ri) if Ri else ""
    V["td_instruct_report"] = instruct_report(Ri) if Ri else ""
    if Ri:
        iv = ivals(Ri)
        V["td_i_s"], V["td_i_worst"], V["td_i_regan_max"] = iv["s"], iv["worst"], iv["regan_max"]
    V["td_q17_note"] = q17_note(Rq) if Rq else "A check with Qwen3-1.7B-Base is pending."
    V["td_abstract_findings"] = (
        f"the fitted human model is almost exactly the base scoring model (s = {V['td_s']}, c = {V['td_c']}), which "
        f"is why Fast-DetectGPT's nominal thresholds hold. The z-tests kept false positives at or below "
        f"{V['td_lodo_z_max']} in domains left out of calibration and at or below {V['td_len_z_max']} on texts as "
        f"short as 64 tokens. Under the same shifts, thresholds for Binoculars, LRR and log-rank flagged up to "
        f"{pc(max(abs_[-1][0], bl['64']['binoculars_conformal']['fpr']))} of human texts, and the two-model "
        f"Fast-DetectGPT's nominal 1% threshold flagged {V['td_fdgx_fpr1']}. Two parts of Regan's chess model do "
        f"not carry over. The pre-specified combined test, which adds his engine-match statistic, detects fewer "
        f"machine texts than Fast-DetectGPT ({V['td_tpr_primary']} vs {V['td_tpr_fdg']} at 1% false positives), "
        f"and his loglog-linear link fits human word choice {V['td_ll2_sm2']} nats per token worse than the softmax."
        + (f" {Ri_abstract(Ri)}" if Ri else ""))
    checks(R, Ri, abs_, bn, zmax, lz)
    return V


IROWS = [("fdg_nominal", "Fast-DetectGPT z, raw"), ("fdg_cal_nominal", "Fast-DetectGPT z, standardised"),
         ("fdg_conformal", "Fast-DetectGPT, 99th-percentile threshold"),
         ("regan_primary_nominal", "Regan z (fitted human model, standardised)"),
         ("regan_asd_nominal", "Regan ASD z (post hoc)")]


def _imax(Ri, k):
    """Largest false-positive rate of detector k over held-out domains and over cut lengths."""
    lo = max(Ri["leave_one_domain_out"][d][k]["fpr"] for d in Ri["leave_one_domain_out"])
    ln = max(Ri["by_length"][L][k]["fpr"] for L in Ri["by_length"])
    return lo, ln


def ivals(Ri) -> dict:
    hm, zd, det = Ri["human_model"], Ri["z_distribution"], Ri["detectors"]
    lodo, bl = Ri["leave_one_domain_out"], Ri["by_length"]
    sm2 = hm["params"]["SM2"]
    rows = []
    for k, lab in IROWS:
        lo, ln = _imax(Ri, k)
        rows.append(f"| {lab} | {pc(det[k]['fpr'])} | {pc(lo)} | {pc(ln)} | {pc(det[k]['tpr'])} |")
    rp = max(_imax(Ri, "regan_primary_nominal"))
    worst = max(max(_imax(Ri, "fdg_cal_nominal")), max(_imax(Ri, "fdg_conformal")))
    return {"s": f"{sm2['s']:.2f}", "c": f"{sm2['c']:.2f}", "gain": f"{-hm['link_comparison']['SM2_minus_UNT']['nll']:.3f}",
            "fdg_mean": f"{zd['fdg']['test_mean']:.1f}", "fdg_sd": f"{zd['fdg']['test_sd']:.1f}",
            "fdg_nom_tpr": pc(det["fdg_nominal"]["tpr"]), "raw_sd": f"{zd['SM2_comb']['test_sd']:.2f}",
            "raw_fpr": pc(zd["SM2_comb"]["test_fpr_nominal"]["0.01"]),
            "cal_abs": pc(lodo["abstracts"]["fdg_cal_nominal"]["fpr"]), "conf_abs": pc(lodo["abstracts"]["fdg_conformal"]["fpr"]),
            "cal_64": pc(bl["64"]["fdg_cal_nominal"]["fpr"]), "regan_max": pc(rp), "worst": pc(worst),
            "tpr_regan": pc(det["regan_primary_nominal"]["tpr"]), "tpr_fdgconf": pc(det["fdg_conformal"]["tpr"]),
            "table": "\n".join(rows)}


def instruct_section(Ri) -> str:
    v = ivals(Ri)
    return f"""### 6.5 When the scoring model is not a model of people (post hoc)

Instruction tuning makes a model more confident than human writing justifies, and instruction-tuned models are the
ones whose log-probabilities are most often available. Scoring every text with the instruction-tuned Qwen3-0.6B
alone, Regan's fit gives s = {v['s']} and c = {v['c']}: human text is flatter than the model's distribution, and the
fitted human model improves held-out human token likelihood by {v['gain']} nats per token over s = c = 1 (against
less than a thousandth of a nat for the base model). Fast-DetectGPT's raw z-scores on human text now have mean
{v['fdg_mean']} and standard deviation {v['fdg_sd']}: its nominal threshold flags no human text, and only
{v['fdg_nom_tpr']} of machine texts.

| Instruction-tuned scorer, 1% target | in-domain FPR | worst held-out domain | worst length (64-256 tokens) | machine texts flagged (in-domain) |
|---|---|---|---|---|
{v['table']}

Re-standardising Fast-DetectGPT's z on human calibration texts, or thresholding it at their 99th percentile, repairs
it in-domain but not elsewhere: with abstracts left out of calibration the standardised threshold flags
{v['cal_abs']} of human abstracts and the percentile threshold {v['conf_abs']}, and on 64-token texts the standardised
threshold flags {v['cal_64']}. Regan's z, with the human model fitted per token before standardising, stayed at or
below {v['regan_max']} in every held-out domain and at every length. (Fitting alone centres it; its raw standard
deviation of {v['raw_sd']} is the dependence between tokens, which the standardisation absorbs.) The reason is in the
formula: if the null model is wrong by a fixed amount per token, the z-score's mean drifts with the square root of
the length and with each domain's predictability, so no single correction fixed at one length and one population
holds at others. Regan's fit removes the error per token, before the tokens are summed. In-domain, with a threshold
set on matching human texts, Fast-DetectGPT still detects more ({v['tpr_fdgconf']} against {v['tpr_regan']}); the
fitted model buys a false-positive rate that survives a change of population.

![Figure 2](../figures/textdet_q06i.png)

*Figure 2. As Figure 1, with the instruction-tuned Qwen3-0.6B as the only scoring model.*
"""


def instruct_report(Ri) -> str:
    v = ivals(Ri)
    return (f"- **When the scorer is not a model of people** (post hoc): with the instruction-tuned Qwen3-0.6B as the only "
            f"scorer, Regan's fit gives s = {v['s']}, and Fast-DetectGPT's raw z on human text is centred at "
            f"{v['fdg_mean']}. Recalibrated on human texts it holds 1% in-domain but flags up to {v['worst']} of human "
            f"texts in a held-out domain or at 64 tokens; Regan's fitted, standardised z stays at or below "
            f"{v['regan_max']} everywhere.")


def q17_note(Rq) -> str:
    """The scale check (Qwen3-1.7B-Base), stated as numbers; the build stops if a phrase below is not supported."""
    from scipy.stats import binom
    sm2, det, comp = Rq["human_model"]["params"]["SM2"], Rq["detectors"], Rq["comparisons"]["fdg_conformal"]
    lodo, bl = Rq["leave_one_domain_out"], Rq["by_length"]
    zkeys = ("regan_primary_nominal", "fdg_nominal")
    worst = max(lodo[dm][k]["fpr"] for dm in lodo for k in zkeys)
    at = sorted({(dm, k) for dm in lodo for k in zkeys if lodo[dm][k]["fpr"] == worst})
    dm = at[0][0]
    n_h = Rq["data"]["by_domain"][dm]["test_human"]
    k_h = round(worst * n_h)
    p_exceed = float(binom.sf(k_h - 1, n_h, 0.01))
    lmax = max(bl[L][k]["fpr"] for L in bl for k in zkeys)
    tp, tf = det["regan_primary_conformal"]["tpr"], det["fdg_conformal"]["tpr"]
    who = "both z-tests" if len({k for _, k in at if _ == dm}) == 2 else ("Regan's z" if at[0][1].startswith("regan") else "Fast-DetectGPT")
    claims = {"q17: fitted human model ~ scoring model": abs(sm2["s"] - 1) < 0.05 and abs(sm2["c"] - 1) < 0.05,
              "q17: primary loses to FDG (CI < 0)": comp["tpr_diff_ci95"][1] < 0,
              "q17: z-tests <= 1.5% at every length": lmax <= 0.015,
              "q17: worst held-out rate within sampling error of 1% (p > 0.05)": p_exceed > 0.05,
              "q17: loglog still worse": Rq["human_model"]["link_comparison"]["LL2_minus_SM2"]["ci95"][0] > 0}
    broken = [c for c, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"q17 note is no longer supported by the data: {broken}")
    return (f"A check with Qwen3-1.7B-Base gives the same fitted human model (s = {sm2['s']:.2f}, c = {sm2['c']:.2f}) "
            f"and the same ordering of power: at 1% false positives the pre-specified Regan z detects {pc(tp)} of "
            f"machine texts and Fast-DetectGPT {pc(tf)}. The z-tests flagged at most {pc(lmax)} of 64–256-token texts; "
            f"in held-out domains the highest rate was {pc(worst, 2)} ({k_h} of {n_h} {dm} texts, for {who}), which a "
            f"test with a true 1% rate reaches with probability {p_exceed:.2f}.")


def Ri_abstract(Ri) -> str:
    v = ivals(Ri)
    return (f"With an instruction-tuned scorer, which is not calibrated to human writing (fitted s = {v['s']}), "
            f"Fast-DetectGPT recalibrated on human texts held 1% in-domain but flagged up to {v['worst']} of human texts "
            f"in a held-out domain or at 64 tokens. Regan's per-token human model kept every rate at or below "
            f"{v['regan_max']}, which we attribute to fitting the human model token by token, as he does move by move, "
            f"before the evidence is summed.")


def checks(R, Ri, abs_, bn, zmax, lz) -> None:
    det, hm, zd, bl = R["detectors"], R["human_model"], R["z_distribution"], R["by_length"]
    sm2, lc = hm["params"]["SM2"], hm["link_comparison"]
    claims = {
        "human model ~ scoring model (s, c within 0.05 of 1)": abs(sm2["s"] - 1) < 0.05 and abs(sm2["c"] - 1) < 0.05,
        "fitted vs untempered: |delta NLL| < 0.001": abs(lc["SM2_minus_UNT"]["nll"]) < 1e-3,
        "loglog worse than softmax (CI > 0)": lc["LL2_minus_SM2"]["ci95"][0] > 0,
        "primary link is softmax": hm["primary_link"] == "SM2",
        "FDG one-model z ~ N(0,1) on human text": abs(zd["fdg"]["test_mean"]) < 0.1 and 0.9 < zd["fdg"]["test_sd"] < 1.15,
        "FDG one-model nominal 1% holds": zd["fdg"]["test_fpr_nominal"]["0.01"] <= 0.015,
        "Regan standardised z nominal 1% holds": zd["SM2_comb_cal"]["test_fpr_nominal"]["0.01"] <= 0.015,
        "MM z near standard normal": abs(zd["SM2_mm"]["test_mean"]) < 0.15 and 0.85 < zd["SM2_mm"]["test_sd"] < 1.15,
        "FDG two-model overdispersed and >5% at nominal 1%": zd["fdg_x"]["test_sd"] > 1.5
        and zd["fdg_x"]["test_fpr_nominal"]["0.01"] > 0.05,
        "z-tests <= 1.5% in every held-out domain": zmax <= 0.015,
        "raw detectors > 3% in held-out abstracts (at least 3)": sum(f > 0.03 for f, _ in abs_) >= 3,
        "raw detectors conservative on books/news (<= 1%)": bn <= 0.01,
        "Binoculars > 5% at 64 tokens": bl["64"]["binoculars_conformal"]["fpr"] > 0.05,
        "z-tests <= 1.5% at every length": max(lz) <= 0.015,
        "primary loses to FDG (CI < 0)": R["comparisons"]["fdg_conformal"]["tpr_diff_ci95"][1] < 0,
        "ASD alone beats MM alone": det["regan_asd_conformal"]["tpr"] > det["regan_mm_nominal"]["tpr"],
        "ASD alone within 5 points of FDG": abs(det["regan_asd_conformal"]["tpr"] - det["fdg_conformal"]["tpr"]) < 0.05,
        "LRR has the highest AUROC": max(det, key=lambda k: det[k]["auroc"]) == "lrr_conformal",
        "Binoculars detects more than primary": det["binoculars_conformal"]["tpr"] > det["regan_primary_conformal"]["tpr"],
    }
    if Ri:
        zi, di, hi = Ri["z_distribution"], Ri["detectors"], Ri["human_model"]
        claims |= {
            "instruct: s > 1.1": hi["params"]["SM2"]["s"] > 1.1,
            "instruct: fit gain > 0.03 nats": -hi["link_comparison"]["SM2_minus_UNT"]["nll"] > 0.03,
            "instruct: FDG raw mean < -3, no human flagged, TPR < 20%": zi["fdg"]["test_mean"] < -3
            and zi["fdg"]["test_fpr_nominal"]["0.01"] < 0.005 and di["fdg_nominal"]["tpr"] < 0.2,
            "instruct: FDG standardised fails somewhere (> 3%)": max(_imax(Ri, "fdg_cal_nominal")) > 0.03,
            "instruct: FDG percentile fails in held-out domain (> 5%)": _imax(Ri, "fdg_conformal")[0] > 0.05,
            "instruct: FDG standardised > 5% at 64 tokens": Ri["by_length"]["64"]["fdg_cal_nominal"]["fpr"] > 0.05,
            "instruct: Regan z <= 1.5% everywhere": max(_imax(Ri, "regan_primary_nominal")) <= 0.015,
            "instruct: Regan raw z overdispersed (SD > 1.2)": zi["SM2_comb"]["test_sd"] > 1.2,
            "instruct: FDG percentile beats Regan in-domain": di["fdg_conformal"]["tpr"] > di["regan_primary_nominal"]["tpr"],
            "instruct: loglog still worse": hi["link_comparison"]["LL2_minus_SM2"]["ci95"][0] > 0,
        }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"paper prose is no longer supported by the data: {broken}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    md = br.fill(TEMPLATE.read_text(encoding="utf-8"), values())
    header = ("<!-- Generated by scripts/report/build_paper_textdet.py from docs/paper/textdet.template.md and the "
              "result artifacts. Edit the template, not this file. -->\n\n")
    OUT_MD.write_text(header + md, encoding="utf-8")
    print("wrote", OUT_MD.relative_to(ROOT))
    if args.pdf:
        br.build_pdf(md, out_pdf=OUT_PDF, base=PAPER, title="Best next word, best next move")


if __name__ == "__main__":
    main()
