"""Generate the thinking-time paper draft (docs/paper/thinking_time.md, optional PDF) from the result artifact.

Every number comes from data/artifacts/thinking_time.json (experiments/36). The build stops if a directional claim in
the template is no longer supported by the data.

    .venv-latent/Scripts/python scripts/report/build_paper_thinking.py [--pdf]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs" / "paper"
ART = ROOT / "data" / "artifacts"
TEMPLATE = PAPER / "thinking_time.template.md"
OUT_MD, OUT_PDF = PAPER / "thinking_time.md", PAPER / "thinking_time.pdf"

_spec = importlib.util.spec_from_file_location("build_report", Path(__file__).with_name("build_report.py"))
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)


def pp(x, d=1, sign=True):
    """A rate difference in percentage points."""
    return f"{100 * x:+.{d}f}" if sign else f"{100 * x:.{d}f}"


def ci_pp(e, d=1):
    return f"95% CI {100 * e['ci95'][0]:+.{d}f} to {100 * e['ci95'][1]:+.{d}f}"


def load():
    f = ART / "thinking_time.json"
    if not f.exists():
        raise SystemExit("run experiments/36_thinking_time.py first")
    return json.loads(f.read_text(encoding="utf-8"))


def values() -> dict[str, str]:
    R = load()
    M, S = R["models"]["LL2_raw"], R["models"]["SM2_raw"]
    E, ES = M["estimates"], S["estimates"]
    bs, bl = M["tables"]["by_spent"], M["tables"]["by_left"]
    sp, lf = R["bins"]["spent"], R["bins"]["left"]
    fast, slow = bs[sp[0]], bs[sp[4]]
    LL = json.loads((ART / "loglog_vs_softmax.json").read_text(encoding="utf-8"))["coverage"]
    n_bench = sum(1 for _ in (ROOT / "data" / "interim" / "games.jsonl").open(encoding="utf-8"))
    V = {"tt_n_pos": f"{R['data']['positions']:,}", "tt_n_bench": f"{n_bench:,}",
         "tt_train_pos": f"{LL['train_positions']:,}", "tt_train_games": f"{LL['train_games']}",
         "tt_tau": f"{R['bins']['H_U_tau_pawns']:g}", "tt_ev_proj_sm": pp(S["overall"]["projected_ev"], sign=False), "tt_n_games": f"{R['data']['games']}",
         "tt_n_boot": f"{R['bootstrap']['n']:,}",
         "tt_med_spent": f"{R['data']['spent_quantiles_s']['50']:.0f}",
         "tt_p95_spent": f"{R['data']['spent_quantiles_s']['95']:.0f}",
         "tt_share_600": f"{100 * R['data']['time_controls'].get('600+0', 0) / R['data']['games']:.0f}%",
         "tt_n_fast": f"{fast['n']:,.0f}", "tt_n_slow": f"{slow['n']:,.0f}", "tt_n_long": f"{bs[sp[5]]['n']:,.0f}",
         "tt_fast_act": pp(fast["actual_ev"], sign=False), "tt_fast_proj": pp(fast["projected_ev"], sign=False),
         "tt_slow_act": pp(slow["actual_ev"], sign=False), "tt_slow_proj": pp(slow["projected_ev"], sign=False),
         "tt_fast_res": pp(E["spent0_ev"]["value"]), "tt_fast_res_ci": ci_pp(E["spent0_ev"]),
         "tt_slow_res": pp(E["spent4_ev"]["value"]), "tt_slow_res_ci": ci_pp(E["spent4_ev"]),
         "tt_long_res": pp(E["spent5_ev"]["value"]), "tt_long_res_ci": ci_pp(E["spent5_ev"]),
         "tt_slope_raw": pp(E["slope_raw_ev"]["value"], 2), "tt_slope_raw_ci": ci_pp(E["slope_raw_ev"], 2),
         "tt_slope": pp(E["slope_controlled_ev"]["value"], 2), "tt_slope_ci": ci_pp(E["slope_controlled_ev"], 2),
         "tt_slope_within": pp(E["posthoc_slope_within_ev"]["value"], 2),
         "tt_slope_within_ci": ci_pp(E["posthoc_slope_within_ev"], 2),
         "tt_slope_sm": pp(ES["slope_controlled_ev"]["value"], 2), "tt_slope_sm_ci": ci_pp(ES["slope_controlled_ev"], 2),
         "tt_slope_asd": f"{E['slope_controlled_asd']['value']:+.3f}",
         "tt_slope_asd_ci": f"95% CI {E['slope_controlled_asd']['ci95'][0]:+.3f} to {E['slope_controlled_asd']['ci95'][1]:+.3f}",
         "tt_explained": f"{100 * (1 - E['slope_controlled_ev']['value'] / E['slope_raw_ev']['value']):.0f}%",
         "tt_hu_fast": f"{fast['H_U']:.2f}", "tt_hu_slow": f"{slow['H_U']:.2f}",
         "tt_hz_fast": f"{fast['hazard']:.3f}", "tt_hz_slow": f"{slow['hazard']:.3f}",
         "tt_r_hu": f"{M['corr_log_spent']['H_U']:+.2f}", "tt_r_hz": f"{M['corr_log_spent']['hazard']:+.2f}",
         "tt_h2": pp(E["h2_ev"]["value"]), "tt_h2_ci": ci_pp(E["h2_ev"]),
         "tt_h2_asd": f"{E['h2_asd']['value']:+.3f}",
         "tt_h2_asd_ci": f"95% CI {E['h2_asd']['ci95'][0]:+.3f} to {E['h2_asd']['ci95'][1]:+.3f}",
         "tt_n_press": f"{bl[lf[0]]['n']:,.0f}",
         "tt_asd_offset": f"{M['overall']['projected_asd'] - M['overall']['actual_asd']:.3f}",
         "tt_ev_act": pp(M["overall"]["actual_ev"], sign=False), "tt_ev_proj": pp(M["overall"]["projected_ev"], sign=False)}
    for h in range(3):
        for k in range(3):
            V[f"tt_hu{h}_{k}"] = pp(E[f"hu{h}_sp{k}_ev"]["value"])
    V["tt_hu_slow_max"] = pp(max(E[f"hu{h}_sp2_ev"]["value"] for h in range(3)))
    V["tt_hu_slow_min"] = pp(min(E[f"hu{h}_sp2_ev"]["value"] for h in range(3)))
    rows = ["| Time spent | positions | best move found | model projects | difference (points) | 95% CI | mean H_U | mean hazard |",
            "|---|---|---|---|---|---|---|---|"]
    for k, lab in enumerate(sp):
        t, e = bs[lab], E[f"spent{k}_ev"]
        rows.append(f"| {lab} | {t['n']:,.0f} | {pp(t['actual_ev'], sign=False)}% | {pp(t['projected_ev'], sign=False)}% | "
                    f"{pp(e['value'])} | {100 * e['ci95'][0]:+.1f} to {100 * e['ci95'][1]:+.1f} | {t['H_U']:.2f} | {t['hazard']:.3f} |")
    V["tt_table_spent"] = "\n".join(rows)
    rows = ["| Time left | positions | best move found | model projects | difference (points) | 95% CI |", "|---|---|---|---|---|---|"]
    for k, lab in enumerate(lf):
        t, e = bl[lab], E[f"left{k}_ev"]
        rows.append(f"| {lab} | {t['n']:,.0f} | {pp(t['actual_ev'], sign=False)}% | {pp(t['projected_ev'], sign=False)}% | "
                    f"{pp(e['value'])} | {100 * e['ci95'][0]:+.1f} to {100 * e['ci95'][1]:+.1f} |")
    V["tt_table_left"] = "\n".join(rows)
    checks(R)
    V.update(depth_values())
    return V


def depth_values() -> dict[str, str]:
    """Values for the depth follow-up (experiments/38-39), with its own claim checks."""
    f = ART / "thinking_depth.json"
    if not f.exists():
        raise SystemExit("run experiments/39_thinking_depth.py first")
    D = json.loads(f.read_text(encoding="utf-8"))
    E, d, mb = D["estimates"], D["data"], D["mean_by_spent3"]
    ci = lambda e, k=100, n=1: f"95% CI {k * e['ci95'][0]:+.{n}f} to {k * e['ci95'][1]:+.{n}f}"  # noqa: E731
    V = {"dp_n": f"{d['positions']:,}", "dp_share_hidden": f"{100 * d['share_hidden_gt0']:.0f}%",
         "dp_share_trap": f"{100 * d['share_trap']:.0f}%", "dp_n0": f"{d['n_hidden']['0']:,}",
         "dp_n1": f"{d['n_hidden']['gt0']:,}",
         "dp_hid_fast": f"{mb['0']['HIDDEN']:.3f}", "dp_hid_slow": f"{mb['2']['HIDDEN']:.3f}",
         "dp_trap_fast": f"{100 * mb['0']['TRAP']:.0f}%", "dp_trap_slow": f"{100 * mb['2']['TRAP']:.0f}%",
         "dp_r_hid": f"{D['corr_log_spent']['HIDDEN']:+.2f}", "dp_r_trap": f"{D['corr_log_spent']['TRAP']:+.2f}",
         "dp_slope": pp(E["slope_h3"]["value"], 2), "dp_slope_ci": ci_pp(E["slope_h3"], 2),
         "dp_delta": pp(E["delta"]["value"], 2), "dp_delta_ci": ci_pp(E["delta"], 2),
         "dp_share": f"{100 * D['share_of_h1_slope_explained']:.0f}%",
         "dp_fell_all": f"{100 * d['share_fell_among_misses']:.0f}%",
         "dp_fell_fast": f"{100 * E['fell_sp0']['value']:.0f}%", "dp_fell_slow": f"{100 * E['fell_sp2']['value']:.0f}%"}
    for h in range(2):
        for k in range(3):
            V[f"dp_h{h}_{k}"] = pp(E[f"hidden{h}_sp{k}_ev"]["value"])
            V[f"dp_h{h}_{k}_ci"] = ci_pp(E[f"hidden{h}_sp{k}_ev"])
    labels = ["< 5 s", "5–30 s", "≥ 30 s"]
    rows = ["| | " + " | ".join(labels) + " |", "|---|---|---|---|",
            f"| Best move also best at every shallow depth (HIDDEN = 0; {d['n_hidden']['0']:,} positions), points | "
            + " | ".join(pp(E[f"hidden0_sp{k}_ev"]["value"]) for k in range(3)) + " |",
            f"| Best move misjudged at some shallow depth (HIDDEN > 0; {d['n_hidden']['gt0']:,}), points | "
            + " | ".join(pp(E[f"hidden1_sp{k}_ev"]["value"]) for k in range(3)) + " |",
            "| Misses where the player chose a shallow-depth favourite | "
            + " | ".join(f"{100 * E[f'fell_sp{k}']['value']:.0f}%" for k in range(3)) + " |",
            "| Positions | " + " | ".join(f"{d['n_by_spent3'][str(k)]:,}" for k in range(3)) + " |"]
    V["dp_table"] = "\n".join(rows)
    up, lo = (lambda e: e["ci95"][1]), (lambda e: e["ci95"][0])  # noqa: E731
    drop0 = E["hidden0_sp0_ev"]["value"] - E["hidden0_sp2_ev"]["value"]
    drop1 = E["hidden1_sp0_ev"]["value"] - E["hidden1_sp2_ev"]["value"]
    claims = {
        "depth: every profile reproduces depth 12 (no exclusions)": d["excluded_profiles"] == 0,
        "depth: controls move the slope toward 0 (CI > 0)": lo(E["delta"]) > 0,
        "depth: slope with depth controls still < 0 (CI)": up(E["slope_h3"]) < 0,
        "depth: explains less than half ('most remains')": D["share_of_h1_slope_explained"] < 0.5,
        "depth: HIDDEN and TRAP rise with time": mb["2"]["HIDDEN"] > mb["0"]["HIDDEN"] and mb["2"]["TRAP"] > mb["0"]["TRAP"],
        "depth: HIDDEN=0 long thinks not detectably below projection": lo(E["hidden0_sp2_ev"]) < 0 < up(E["hidden0_sp2_ev"]),
        "depth: HIDDEN>0 long thinks below projection (CI)": up(E["hidden1_sp2_ev"]) < 0,
        "depth: HIDDEN=0 fast moves beat projection (CI)": lo(E["hidden0_sp0_ev"]) > 0,
        "depth: fast-to-slow drop larger where nothing is hidden": drop0 > drop1,
        "depth: shallow-favourite share of misses falls with time (CIs apart)": up(E["fell_sp2"]) < lo(E["fell_sp0"]),
    }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"thinking-time depth prose is no longer supported by the data: {broken}")
    V["dp_drop0"], V["dp_drop1"] = f"{100 * drop0:.1f}", f"{100 * drop1:.1f}"
    return V


def checks(R) -> None:
    M, S = R["models"]["LL2_raw"], R["models"]["SM2_raw"]
    E, ES = M["estimates"], S["estimates"]
    bs = M["tables"]["by_spent"]
    sp = R["bins"]["spent"]
    up = lambda e: e["ci95"][1]  # noqa: E731
    claims = {
        "H1: controlled slope < 0 (CI)": up(E["slope_controlled_ev"]) < 0,
        "controls explain < 10% of the slope ('almost all' remains)":
            abs(1 - E["slope_controlled_ev"]["value"] / E["slope_raw_ev"]["value"]) < 0.10,
        "loglog projects the best-move rate closer than softmax":
            abs(M["overall"]["projected_ev"] - M["overall"]["actual_ev"]) < abs(S["overall"]["projected_ev"] - S["overall"]["actual_ev"]),
        "within-player slope < 0 (CI)": up(E["posthoc_slope_within_ev"]) < 0,
        "softmax slope < 0 (CI)": up(ES["slope_controlled_ev"]) < 0,
        "ASD slope < 0 (CI)": up(E["slope_controlled_asd"]) < 0,
        "fast moves beat projection (CI > 0)": E["spent0_ev"]["ci95"][0] > 0,
        "30-60 s moves below projection (CI < 0)": up(E["spent4_ev"]) < 0,
        ">= 60 s moves below projection (CI < 0)": up(E["spent5_ev"]) < 0,
        "every H_U tertile: >= 30 s below < 5 s and below 0": all(
            E[f"hu{h}_sp2_ev"]["value"] < E[f"hu{h}_sp0_ev"]["value"] and up(E[f"hu{h}_sp2_ev"]) < 0 for h in range(3)),
        "low-entropy fast moves beat projection by > 10 points": E["hu0_sp0_ev"]["value"] > 0.10,
        "mid/high-entropy fast moves within 5 points of projection": all(abs(E[f"hu{h}_sp0_ev"]["value"]) < 0.05 for h in (1, 2)),
        "H_U rises with time spent": bs[sp[4]]["H_U"] > bs[sp[0]]["H_U"],
        "hazard does not rise with time spent": bs[sp[4]]["hazard"] <= bs[sp[0]]["hazard"],
        "H2 (EV) not detected: CI includes 0": E["h2_ev"]["ci95"][0] < 0 < E["h2_ev"]["ci95"][1],
        "secondary: ASD worse under time pressure (CI < 0)": up(E["h2_asd"]) < 0,
        "model over-projects ASD overall": M["overall"]["projected_asd"] > M["overall"]["actual_asd"],
        "under 1 min left: more loss than projected": M["tables"]["by_left"][R["bins"]["left"][0]]["actual_asd"]
            > M["tables"]["by_left"][R["bins"]["left"][0]]["projected_asd"],
        "tertile shortfalls after >= 30 s within 3 points of each other": max(E[f"hu{h}_sp2_ev"]["value"] for h in range(3))
            - min(E[f"hu{h}_sp2_ev"]["value"] for h in range(3)) < 0.03,
    }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"thinking-time prose is no longer supported by the data: {broken}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    md = br.fill(TEMPLATE.read_text(encoding="utf-8"), values())
    header = ("<!-- Generated by scripts/report/build_paper_thinking.py from docs/paper/thinking_time.template.md and the "
              "result artifact. Edit the template, not this file. -->\n\n")
    OUT_MD.write_text(header + md, encoding="utf-8")
    print("wrote", OUT_MD.relative_to(ROOT))
    if args.pdf:
        br.build_pdf(md, out_pdf=OUT_PDF, base=PAPER, title="Is thinking bad for you?")


if __name__ == "__main__":
    main()
