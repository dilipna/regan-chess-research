"""Generate the loglog-link paper draft (docs/paper/loglog_link.md, optional PDF) from the result artifacts.

Reuses the report builder's values, so the paper and the technical report always quote the same numbers, and adds
paper-only values and checks. The build stops if a directional claim in the text is no longer supported.

    .venv-latent/Scripts/python scripts/report/build_paper.py [--pdf]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs" / "paper"
TEMPLATE = PAPER / "loglog_link.template.md"
OUT_MD, OUT_PDF = PAPER / "loglog_link.md", PAPER / "loglog_link.pdf"

_spec = importlib.util.spec_from_file_location("build_report", Path(__file__).with_name("build_report.py"))
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)


def paper_values() -> dict[str, str]:
    V = br.values()
    L = json.loads((ROOT / "data" / "artifacts" / "loglog_vs_softmax.json").read_text(encoding="utf-8"))
    lc = L["coverage"]
    complete = L["status"] == "complete"
    V["paper_status"] = ("" if complete else
        f"> **Interim results.** {lc['test_games']} of {lc['test_games_total']} test games have been valued so far; "
        "every number below is regenerated when the valuation run completes.")
    V["paper_coverage"] = ("" if complete else
        f"Interim: {lc['test_games']} of {lc['test_games_total']} test games valued so far. ")
    dd = {(d["from"], d["to"]): d for d in L["paired_differences"]}
    sm2 = L["test"]["SM2_scaled"]["mean_nll"]
    V["ll_d_mom_vs_sm2"] = br.signed(dd[("SM2_scaled", "LL2_scaled_moments")]["delta_mean_nll"])
    V["ll_d_mom_vs_sm2_ci"] = br.cis(dd[("SM2_scaled", "LL2_scaled_moments")]["ci95"])

    # illustrative z-score shift from a biased best-move projection (200 moves, independence approximation)
    fits_sm, fits_ll = L["fits"]["SM2_scaled"].values(), L["fits"]["LL2_scaled"].values()
    p = sum(f["test_actual_ev_rate"] for f in fits_sm) / len(fits_sm)
    se = math.sqrt(p * (1 - p) / 200)
    V["z_p"], V["z_se"] = f"{p:.2f}", f"{se:.3f}"
    V["z_shift_sm"] = f"{float(V['ll_ev_mae_SM2']) / se:.1f}"
    V["z_shift_ll"] = f"{float(V['ll_ev_mae_LL2']) / se:.1f}"

    bands = L["by_band"].values()
    fs = list(L["fits"]["SM2_scaled"].values())
    # per-band summary sentence, chosen by the data
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "all four"}
    inside = [b for b, v in L["by_band"].items() if v["ci95"][0] <= 0 <= v["ci95"][1]]
    if len(inside) == len(L["by_band"]):
        V["ll_band_summary"] = "the interval includes zero in each of the four bands"
    else:
        parts = [f"in the {b.replace('-', '–')} band {'softmax' if v['delta_LL2_minus_SM2'] > 0 else 'the loglog link'} "
                 f"fits better ({br.signed(v['delta_LL2_minus_SM2'])} {br.cis(v['ci95'])})"
                 for b, v in L["by_band"].items() if b not in inside]
        V["ll_band_summary"] = f"the interval includes zero in {words[len(inside)]} of the four bands; " + "; ".join(parts)
    V["ll_band_max_abs"] = f"{max(abs(v['delta_LL2_minus_SM2']) for v in bands):.3f}"
    ev_actual = [f["test_actual_ev_rate"] for f in fs]
    fl = list(L["fits"]["LL2_scaled"].values())
    err = lambda f, k: abs(f[f"test_projected_{k}"] - f[f"test_actual_{k}"])
    in_bands = lambda k: "in all four bands" if k == 4 else f"in {words[k]} of the four bands"
    V["ll_n_ev_ll"] = in_bands(sum(err(b, "ev_rate") < err(a, "ev_rate") for a, b in zip(fs, fl)))
    V["ll_n_asd_sm"] = in_bands(sum(err(a, "asd") < err(b, "asd") for a, b in zip(fs, fl)))
    V["ll_ev_lo"], V["ll_ev_hi"] = f"{ev_actual[0]:.3f}", f"{ev_actual[-1]:.3f}"
    claims = {
        "every band's difference is small (< 0.03 nats)": all(abs(b["delta_LL2_minus_SM2"]) < 0.03 for b in bands),
        "raw-value two-parameter links also fit equally": dd[("SM2_raw", "LL2_raw")]["ci95"][0] <= 0 <= dd[("SM2_raw", "LL2_raw")]["ci95"][1],
        "scaling makes no difference to softmax": dd[("SM2_scaled", "SM2_raw")]["ci95"][0] <= 0 <= dd[("SM2_scaled", "SM2_raw")]["ci95"][1],
        "loglog fits better on raw values": dd[("LL2_scaled", "LL2_raw")]["ci95"][1] < 0,
        "c helps the loglog link": L["test"]["LL1_scaled"]["mean_nll"] > L["test"]["LL2_scaled"]["mean_nll"],
        "softmax over-projects best-move rate in every band": all(f["test_projected_ev_rate"] > f["test_actual_ev_rate"] for f in fs),
        "actual best-move rate rises with rating": all(a < b for a, b in zip(ev_actual, ev_actual[1:])),
        "Maia far better than value-only links": L["test"]["MAIA"]["mean_nll"] < sm2 - 0.5,
    }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"paper prose is no longer supported by the data: {broken}")
    return V


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    md = br.fill(TEMPLATE.read_text(encoding="utf-8"), paper_values())
    header = ("<!-- Generated by scripts/report/build_paper.py from docs/paper/loglog_link.template.md and the result "
              "artifacts. Edit the template, not this file. -->\n\n")
    OUT_MD.write_text(header + md, encoding="utf-8")
    print("wrote", OUT_MD.relative_to(ROOT))
    if args.pdf:
        br.build_pdf(md, out_pdf=OUT_PDF, base=PAPER, title="Loglog-linear vs softmax")


if __name__ == "__main__":
    main()
