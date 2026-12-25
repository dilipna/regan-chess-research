"""A frequentist AI-text detector from Regan's chess model, evaluated against zero-shot baselines on RAID.

Regan (CSE 702, open question 5) asks whether his model of human decisions can give "a simple frequentist alternative
to neural methods of ChatGPT (etc.) cheat detection", since "best next word" mirrors "best next move".
services/analyzer/textdet.py maps the model onto tokens; this script fits it on human text and tests it.

Pre-specified analysis (fixed before any detector score on test texts was computed):
  * Human model: softmax and loglog links, 1 and 2 parameters, fitted by maximum likelihood on CALIBRATION human
    tokens only (a random sample of FIT_TOKENS). Machine text is never used for fitting or thresholds.
  * Primary detector: Regan's combined z (MM and ASD z-scores, combined with their calibration-set correlation) under
    the 2-parameter link with the lower calibration NLL, standardised on calibration human documents (mean, SD; the
    analogue of Regan's adjustment for dependent moves) and thresholded at the nominal z = 2.326 (1% false positives).
  * Baselines, all with the same scoring model: log-likelihood, log-rank, entropy, LRR, GLTR top-1 share,
    Fast-DetectGPT analytic (one model, and with the instruction-tuned sibling as sampling model), Binoculars.
    Their thresholds are the calibration-set (1 - alpha) quantile; Fast-DetectGPT is also tested at its nominal z.
  * Evaluation on TEST texts: false-positive rate (FPR) on human texts, true-positive rate (TPR) on machine texts,
    AUROC; leave-one-domain-out (calibrate on three domains, test on the fourth); texts cut to 64/128/256 tokens
    (thresholds from full-length calibration); TPR by generator and decoding. Paired source-cluster bootstrap
    (each human test text with its machine texts), N_BOOT resamples.

Output: data/artifacts/textdet_<tag>.json, data/interim/textdet/doc_scores_<tag>.parquet
Run:    .venv/Scripts/python experiments/34_textdet_eval.py --tag q06
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402
from analyzer import textdet as td  # noqa: E402

SCRIPT = "experiments/34_textdet_eval.py"
TD = config.INTERIM / "textdet"
ART = config.ARTIFACTS if hasattr(config, "ARTIFACTS") else ROOT / "data" / "artifacts"
ALPHA, Z_NOM = 0.01, norm.isf(0.01)
NOMINAL = {"0.05": norm.isf(0.05), "0.01": norm.isf(0.01), "0.001": norm.isf(0.001)}
FIT_TOKENS, N_BOOT, SEED = 150_000, 2000, 20261225
LENGTHS = [64, 128, 256]
FITS = {"SM1": ("softmax", False), "SM2": ("softmax", True), "LL1": ("loglog", False), "LL2": ("loglog", True)}


def load(tag: str):
    docs = pd.DataFrame([json.loads(x) for x in open(TD / "docs.jsonl", encoding="utf-8")])
    parts = sorted((TD / "scores" / tag).glob("part_*.npz"))
    if not parts:
        raise SystemExit(f"no scores for {tag}: run experiments/33_textdet_score.py --tag {tag}")
    zs = [dict(np.load(p)) for p in parts]
    ids = np.concatenate([z["doc_id"] for z in zs])
    if len(ids) != len(docs) or not np.array_equal(ids, docs["doc_id"].to_numpy()):
        raise SystemExit(f"scores cover {len(ids)} of {len(docs)} texts or are out of order; finish experiments/33")
    tok = {k: np.concatenate([z[k] for z in zs]) for k in zs[0] if k not in ("doc_id", "n_tok")}
    docs["n_tok"] = np.concatenate([z["n_tok"] for z in zs])
    meta = json.loads((TD / "scores" / tag / "meta.json").read_text(encoding="utf-8"))
    return docs, tok, meta


CHUNK = 100_000  # tokens per block: the K options in float64 never exist for all tokens at once (RAM)


def tok_opts(t: dict, idx: np.ndarray):
    G, m = td.options(t["gaps"][idx], t["logtail"][idx], t["l1"][idx])
    return G, m, td.observed_option(t["rank"][idx], G.shape[1])


def baselines(t: dict, n: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """Per-document scores; higher = more machine-like (orientation fixed a priori). idx: kept tokens."""
    if idx is not None:
        t = {k: v[idx] for k, v in t.items() if v.ndim == 1}
    mean = lambda x: td.doc_sums(x.astype(np.float64), n) / n  # noqa: E731
    lr = mean(np.log1p(t["rank"]))
    out = {"loglik": mean(t["lp"]), "logrank": -lr, "entropy": -mean(t["H"]),
           "lrr": -mean(t["lp"]) / np.maximum(lr, 1e-6), "gltr_top1": mean((t["rank"] == 0).astype(float)),
           "fdg": td.fdg_score(t["lp"].astype(np.float64), t["H"].astype(np.float64), t["E2"].astype(np.float64), n)}
    if "xent" in t:
        out["fdg_x"] = td.fdg_cross(t["lp"].astype(np.float64), t["mux"].astype(np.float64),
                                    t["E2x"].astype(np.float64), n)
        out["binoculars"] = -mean(-t["lp_perf"]) / mean(t["xent"])  # reference-implementation form
        out["binoculars_obs_ppl"] = -mean(-t["lp"]) / mean(t["xent"])
    return out


def regan(t: dict, n: np.ndarray, params: dict, idx: np.ndarray | None = None) -> dict:
    """Per-document MM and ASD z-scores under each fitted human model (token blocks of CHUNK)."""
    N = int(n.sum())
    idx = np.arange(N) if idx is None else idx
    out = {}
    for name, p in params.items():
        acc = {k: np.empty(N) for k in ("match", "pi", "gap", "mu", "v")}
        for s0 in range(0, N, CHUNK):
            sl = idx[s0:s0 + CHUNK]
            tm = td.token_moments(*tok_opts(t, sl), p["s"], p["c"], p["link"])
            for k in acc:
                acc[k][s0:s0 + len(sl)] = tm[k]
        z = td.doc_z(acc, n)
        out[f"{name}_mm"], out[f"{name}_asd"] = z["z_mm"], z["z_asd"]
    return out


def token_nll(t: dict, idx: np.ndarray, p: dict) -> np.ndarray:
    out = np.empty(len(idx))
    for s0 in range(0, len(idx), CHUNK):
        G, m, o = tok_opts(t, idx[s0:s0 + CHUNK])
        P = td.probs(G, m, p["s"], p["c"], p["link"])
        out[s0:s0 + len(o)] = -np.log(np.maximum(P[np.arange(len(o)), o], 1e-300))
    return out


def restrict(n: np.ndarray, L: int):
    """Indices of the first L tokens of every document, and the cut lengths."""
    pos = np.arange(n.sum()) - np.repeat(np.concatenate([[0], np.cumsum(n)[:-1]]), n)
    return np.flatnonzero(pos < L), np.minimum(n, L)


def auroc(h: np.ndarray, mach: np.ndarray) -> float:
    r = rankdata(np.concatenate([h, mach]))
    return float((r[len(h):].sum() - len(mach) * (len(mach) + 1) / 2) / (len(h) * len(mach)))


def conformal_threshold(cal: np.ndarray, alpha: float = ALPHA) -> float:
    """Smallest threshold with at most alpha of n calibration scores above it, finite-sample (split conformal)."""
    s = np.sort(cal)
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return float(s[min(k, len(s) - 1)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q06")
    a = ap.parse_args()
    t0 = time.time()
    docs, tok, meta = load(a.tag)
    n = docs["n_tok"].to_numpy()
    tok_doc = np.repeat(np.arange(len(docs)), n)
    cal_h = ((docs.split == "calib") & (docs.label == 0)).to_numpy()
    test = (docs.split == "test").to_numpy()
    hum, mach = test & (docs.label == 0).to_numpy(), test & (docs.label == 1).to_numpy()
    rng = np.random.default_rng(SEED)

    # ---- human model: fit on calibration human tokens; held-out token NLL on test human tokens
    cal_tok = np.flatnonzero(cal_h[tok_doc])
    fit_idx = np.sort(rng.choice(cal_tok, size=min(FIT_TOKENS, len(cal_tok)), replace=False))
    Gf, mf, of = tok_opts(tok, fit_idx)
    params = {"UNT": {"link": "softmax", "s": 1.0, "c": 1.0, "nll": td.nll(Gf, mf, of, 1.0, 1.0, "softmax"),
                      "converged": True}}
    for name, (link, two) in FITS.items():
        params[name] = td.fit(Gf, mf, of, link, two)
        print(f"fit {name}: {params[name]}  ({time.time() - t0:.0f}s)", flush=True)
    del Gf, mf, of
    hum_tok = np.flatnonzero(hum[tok_doc])
    tok_nll = {name: token_nll(tok, hum_tok, p) for name, p in params.items()}
    primary_link = min(("SM2", "LL2"), key=lambda k: params[k]["nll"])

    # ---- per-document scores
    S = baselines(tok, n) | regan(tok, n, params)
    rho = {k: float(np.corrcoef(S[f"{k}_mm"][cal_h], S[f"{k}_asd"][cal_h])[0, 1]) for k in params}
    for k in params:
        S[f"{k}_comb"] = (S[f"{k}_mm"] + S[f"{k}_asd"]) / np.sqrt(2 + 2 * rho[k])
    zstats = ["fdg"] + (["fdg_x"] if "fdg_x" in S else []) + [f"{k}_{s}" for k in params for s in ("mm", "asd", "comb")]
    affine = {k: (float(S[k][cal_h].mean()), float(S[k][cal_h].std(ddof=1))) for k in zstats}
    for k in zstats:
        S[f"{k}_cal"] = (S[k] - affine[k][0]) / affine[k][1]
    primary = f"{primary_link}_comb_cal"
    thr = {k: conformal_threshold(S[k][cal_h]) for k in S}

    # ---- source-cluster bootstrap over test sources
    src = docs["source_id"].to_numpy()
    test_src = np.unique(src[test])
    by_src = pd.Series(np.flatnonzero(test)).groupby(src[test]).apply(np.array).to_dict()

    resamples = [np.concatenate([by_src[s] for s in rng.choice(test_src, len(test_src), replace=True)])
                 for _ in range(N_BOOT)]  # shared by every statistic, so comparisons between methods are paired

    def boot(stat_fn):
        v = np.array([stat_fn(idx) for idx in resamples])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    lab = docs["label"].to_numpy()

    def rates(score, thr_, idx):
        h, mm = idx[lab[idx] == 0], idx[lab[idx] == 1]
        return float((score[h] > thr_).mean()), float((score[mm] > thr_).mean())

    detectors = {  # name: (score key, threshold, kind)
        "regan_primary_nominal": (primary, Z_NOM, "nominal z"),
        "regan_primary_conformal": (primary, thr[primary], "conformal"),
        "fdg_nominal": ("fdg", Z_NOM, "nominal z (raw)"),
        "fdg_cal_nominal": ("fdg_cal", Z_NOM, "nominal z (standardised)"),
        "fdg_conformal": ("fdg", thr["fdg"], "conformal"),
        # post hoc (added after the primary result was seen; reported as secondary)
        "regan_asd_nominal": (f"{primary_link}_asd_cal", Z_NOM, "nominal z (standardised), post hoc"),
        "regan_mm_nominal": (f"{primary_link}_mm_cal", Z_NOM, "nominal z (standardised), post hoc"),
        "regan_asd_conformal": (f"{primary_link}_asd_cal", thr[f"{primary_link}_asd_cal"], "conformal, post hoc"),
    }
    if "fdg_x" in S:
        detectors["fdg_x_nominal"] = ("fdg_x", Z_NOM, "nominal z (raw), post hoc")
    for b in ("loglik", "logrank", "entropy", "lrr", "gltr_top1", "fdg_x", "binoculars", "binoculars_obs_ppl"):
        if b in S:
            detectors[f"{b}_conformal"] = (b, thr[b], "conformal")
    tidx = np.flatnonzero(test)
    res_det = {}
    for name, (k, th, kind) in detectors.items():
        fpr, tpr = rates(S[k], th, tidx)
        res_det[name] = {"score": k, "threshold": th, "kind": kind, "fpr": fpr, "tpr": tpr,
                         "auroc": auroc(S[k][hum], S[k][mach]),
                         "by_domain": {d: dict(zip(("fpr", "tpr"), rates(S[k], th, tidx[docs.domain.to_numpy()[tidx] == d])))
                                       | {"auroc": auroc(S[k][hum & (docs.domain == d).to_numpy()],
                                                         S[k][mach & (docs.domain == d).to_numpy()])}
                                       for d in sorted(docs.domain.unique())}}
    print(f"scores and detectors done ({time.time() - t0:.0f}s)", flush=True)
    for name in detectors:
        k, th, _ = detectors[name]
        res_det[name]["fpr_ci95"] = boot(lambda idx, k=k, th=th: rates(S[k], th, idx)[0])
        res_det[name]["tpr_ci95"] = boot(lambda idx, k=k, th=th: rates(S[k], th, idx)[1])
    comps = {}
    for other in [x for x in ("fdg_conformal", "binoculars_conformal", "fdg_x_conformal") if x in detectors]:
        ka, tha, _ = detectors["regan_primary_conformal"]
        kb, thb, _ = detectors[other]
        comps[other] = {
            "tpr_diff": res_det["regan_primary_conformal"]["tpr"] - res_det[other]["tpr"],
            "tpr_diff_ci95": boot(lambda idx: rates(S[ka], tha, idx)[1] - rates(S[kb], thb, idx)[1]),
            "auroc_diff": res_det["regan_primary_conformal"]["auroc"] - res_det[other]["auroc"],
            "auroc_diff_ci95": boot(lambda idx: auroc(S[ka][idx[lab[idx] == 0]], S[ka][idx[lab[idx] == 1]])
                                    - auroc(S[kb][idx[lab[idx] == 0]], S[kb][idx[lab[idx] == 1]]))}
    # human-model link comparison on test human tokens (document-cluster bootstrap)
    ht_doc = tok_doc[hum_tok]
    docs_h = np.unique(ht_doc)
    pos_of = pd.Series(np.arange(len(hum_tok))).groupby(ht_doc).apply(np.array).to_dict()
    link_cmp = {}
    for a_, b_ in (("LL2", "SM2"), ("SM2", "UNT"), ("SM1", "SM2"), ("LL1", "LL2")):
        d = tok_nll[a_] - tok_nll[b_]
        bs = [d[np.concatenate([pos_of[x] for x in rng.choice(docs_h, len(docs_h))])].mean() for _ in range(N_BOOT)]
        link_cmp[f"{a_}_minus_{b_}"] = {"nll": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)),
                                                                          float(np.percentile(bs, 97.5))]}
    print(f"bootstrap done ({time.time() - t0:.0f}s)", flush=True)

    # ---- human z distribution (raw and standardised) on calibration and test human texts
    zdist = {k: {"calib_mean": float(S[k][cal_h].mean()), "calib_sd": float(S[k][cal_h].std(ddof=1)),
                 "test_mean": float(S[k][hum].mean()), "test_sd": float(S[k][hum].std(ddof=1)),
                 "test_fpr_nominal": {a_: float((S[k][hum] > z).mean()) for a_, z in NOMINAL.items()}}
             for k in zstats + [f"{z}_cal" for z in zstats]}

    # ---- leave-one-domain-out: everything calibrated on the other three domains
    lodo = {}
    dom = docs["domain"].to_numpy()
    for D in sorted(docs.domain.unique()):
        cal_o = cal_h & (dom != D)
        sel = np.flatnonzero(cal_o[tok_doc])
        fi = np.sort(rng.choice(sel, size=min(FIT_TOKENS, len(sel)), replace=False))
        p_o = {primary_link: td.fit(*tok_opts(tok, fi), *FITS[primary_link])}
        R = regan(tok, n, p_o)
        r_o = float(np.corrcoef(R[f"{primary_link}_mm"][cal_o], R[f"{primary_link}_asd"][cal_o])[0, 1])
        comb = (R[f"{primary_link}_mm"] + R[f"{primary_link}_asd"]) / np.sqrt(2 + 2 * r_o)
        comb = (comb - comb[cal_o].mean()) / comb[cal_o].std(ddof=1)
        fz = (S["fdg"] - S["fdg"][cal_o].mean()) / S["fdg"][cal_o].std(ddof=1)
        asd = R[f"{primary_link}_asd"]
        asd = (asd - asd[cal_o].mean()) / asd[cal_o].std(ddof=1)
        idx = np.flatnonzero(test & (dom == D))
        row = {"params": p_o[primary_link],
               "regan_primary_nominal": rates(comb, Z_NOM, idx), "regan_primary_conformal":
               rates(comb, conformal_threshold(comb[cal_o]), idx),
               "fdg_nominal": rates(S["fdg"], Z_NOM, idx), "fdg_cal_nominal": rates(fz, Z_NOM, idx),
               "regan_asd_nominal": rates(asd, Z_NOM, idx)}
        if "fdg_x" in S:
            row["fdg_x_nominal"] = rates(S["fdg_x"], Z_NOM, idx)
        for b in ("fdg", "binoculars", "loglik", "logrank", "lrr", "entropy", "gltr_top1"):
            if b in S:
                row[f"{b}_conformal"] = rates(S[b], conformal_threshold(S[b][cal_o]), idx)
        lodo[D] = {k: (dict(zip(("fpr", "tpr"), v)) if isinstance(v, tuple) else v) for k, v in row.items()}
        print(f"LODO {D}: primary FPR/TPR {row['regan_primary_nominal']}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- shorter texts: first L tokens, thresholds from full-length calibration
    by_len = {}
    for L in LENGTHS:
        iL, nL = restrict(n, L)
        SL = baselines(tok, nL, iL) | regan(tok, nL, {primary_link: params[primary_link]}, iL)
        SL["primary"] = ((SL[f"{primary_link}_mm"] + SL[f"{primary_link}_asd"]) / np.sqrt(2 + 2 * rho[primary_link])
                         - affine[f"{primary_link}_comb"][0]) / affine[f"{primary_link}_comb"][1]
        row = {"regan_primary_nominal": rates(SL["primary"], Z_NOM, tidx),
               "fdg_nominal": rates(SL["fdg"], Z_NOM, tidx),
               "fdg_cal_nominal": rates((SL["fdg"] - affine["fdg"][0]) / affine["fdg"][1], Z_NOM, tidx),
               "regan_asd_nominal": rates((SL[f"{primary_link}_asd"] - affine[f"{primary_link}_asd"][0])
                                          / affine[f"{primary_link}_asd"][1], Z_NOM, tidx)}
        if "fdg_x" in SL:
            row["fdg_x_nominal"] = rates(SL["fdg_x"], Z_NOM, tidx)
        for b in ("fdg", "binoculars", "loglik", "logrank", "lrr", "entropy", "gltr_top1"):
            if b in SL:
                row[f"{b}_conformal"] = rates(SL[b], thr[b], tidx)
        by_len[str(L)] = {k: dict(zip(("fpr", "tpr"), v)) for k, v in row.items()}
    print(f"length study done ({time.time() - t0:.0f}s)", flush=True)

    # ---- TPR by generator and decoding at each detector's 1% threshold
    gen = {}
    keys = {"regan_primary_nominal": (primary, Z_NOM), "fdg_conformal": ("fdg", thr["fdg"]),
            "loglik_conformal": ("loglik", thr["loglik"])}
    if "binoculars" in S:
        keys["binoculars_conformal"] = ("binoculars", thr["binoculars"])
    for (mdl, dec), g in docs[mach].groupby(["model", "decoding"]):
        ii = g.index.to_numpy()
        gen[f"{mdl}|{dec}"] = {"n": int(len(ii))} | {k: float((S[sk][ii] > th).mean()) for k, (sk, th) in keys.items()}

    out = {"script": SCRIPT, "tag": a.tag, "scoring": meta, "status": "complete",
           "data": {"n_docs": int(len(docs)), "calib_human": int(cal_h.sum()), "test_human": int(hum.sum()),
                    "test_machine": int(mach.sum()), "test_sources": int(len(test_src)),
                    "tokens_median": {f"{'human' if lb == 0 else 'machine'}": float(np.median(n[test & (lab == lb)]))
                                      for lb in (0, 1)},
                    "fit_tokens": int(len(fit_idx)),
                    "by_domain": {d: {"calib_human": int((cal_h & (dom == d)).sum()), "test_human": int((hum & (dom == d)).sum()),
                                      "test_machine": int((mach & (dom == d)).sum())} for d in sorted(set(dom))}},
           "alpha": ALPHA, "z_nominal": float(Z_NOM), "n_boot": N_BOOT, "seed": SEED,
           "human_model": {"params": params, "primary_link": primary_link, "mm_asd_corr": rho,
                           "affine": {k: {"mean": v[0], "sd": v[1]} for k, v in affine.items()},
                           "test_token_nll": {k: float(v.mean()) for k, v in tok_nll.items()},
                           "link_comparison": link_cmp,
                           "unt_vs_fdg_corr": float(np.corrcoef(S["UNT_asd"], S["fdg"])[0, 1])},
           "primary": primary,
           "post_hoc": ["regan_asd_nominal", "regan_asd_conformal", "regan_mm_nominal", "fdg_x_nominal", "the q06i run (instruct scorer)"],
           "detectors": res_det, "comparisons": comps, "z_distribution": zdist,
           "leave_one_domain_out": lodo, "by_length": by_len, "by_generator": gen,
           "runtime_s": round(time.time() - t0, 1)}
    ART.mkdir(parents=True, exist_ok=True)
    (ART / f"textdet_{a.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    keep = ["doc_id", "source_id", "domain", "split", "label", "model", "decoding", "repetition_penalty", "n_tok"]
    pd.concat([docs[keep], pd.DataFrame(S)], axis=1).to_parquet(TD / f"doc_scores_{a.tag}.parquet")
    print(json.dumps({k: {kk: res_det[k][kk] for kk in ("fpr", "tpr", "auroc")} for k in res_det}, indent=1))
    print(f"wrote data/artifacts/textdet_{a.tag}.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
