"""Does Regan's loglog-linear link fit human move choice better than the softmax used throughout AI?

K. W. Regan (talk, April 2026) states that the generic log-linear model, log(1/p_i) - log(1/p_1) = beta*delta_i (softmax),
"is ubiquitous in AI but does not work for chess", and that his loglog-linear model,
    log(1/p_i) / log(1/p_1) = exp(beta*delta_i),   i.e.   p_i = p_1 ** exp(beta*delta_i),
does; in his full model beta*delta_i is replaced by (delta_i / s) ** c (the depth term h is not modelled here).
This experiment tests that claim on held-out human decisions.

Data: positions of the leakage-safe benchmark with a Stockfish value for every legal move (experiments/29; depth 12).
  delta_i = v_1 - v_i in pawns (v clipped to +-10), and a scaled version
  delta_i = F(v_1) - F(v_i), F(z) = sign(z) ln(1 + |z|), i.e. the integral of dz / (1 + |z|): differences count less
  when one side is already ahead (Regan's white paper: human error grows in proportion to the overall advantage).

Models, all fitted separately per Elo band of the player to move, on a random sample of TRAINING games:
  SM1  softmax           p_i  ~  exp(-delta_i / s)                 (1 parameter)
  SM2  softmax, power    p_i  ~  exp(-(delta_i / s) ** c)          (2 parameters)
  LL1  loglog-linear     p_i  =  p_1 ** exp(delta_i / s)           (1 parameter)
  LL2  loglog-linear     p_i  =  p_1 ** exp((delta_i / s) ** c)    (2 parameters; Regan's form without h)
p_1 is fixed by normalization (sum_i p_i = 1, solved by Newton's method). Fitting: maximum likelihood (primary) and
Regan's frequency method (secondary: choose s, c so the projected best-move rate and average scaled difference equal
the observed ones on training data). References on the same test positions: Maia-3 79M (a neural human-move model
that sees the board, not engine values) and the uniform distribution over legal moves.

Evaluation on held-out TEST games (whole games; interim while experiments/29 is still running):
  mean NLL of the played move; paired source-game cluster bootstrap (2,000 resamples) for differences;
  calibration of the best-move probability; projected vs actual best-move rate and average scaled difference;
  the observed / predicted share of choices by value-loss bin (where each link over- or under-predicts).
Note: every model here is monotone in delta, so its top-1 prediction is always the engine's best move and top-1
accuracy cannot separate them; likelihood and calibration can.

Output: data/artifacts/loglog_vs_softmax.json, docs/figures/loglog_vs_softmax.{svg,png}
Run:    .venv/Scripts/python experiments/30_loglog_vs_softmax.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402
from analyzer.compare.dists import maia_dist  # noqa: E402

SCRIPT = "experiments/30_loglog_vs_softmax.py"
VALUES = config.INTERIM / "allmoves"
TM = config.INTERIM / "three_model"
BANDS = [(1000, 1400), (1400, 1800), (1800, 2200), (2200, 2700)]
MODELS = {"SM1": ("softmax", False), "SM2": ("softmax", True), "LL1": ("loglog", False), "LL2": ("loglog", True)}
LABELS = {"SM1": "Softmax (s)", "SM2": "Softmax (s, c)", "LL1": "Loglog-linear (s)", "LL2": "Loglog-linear (s, c)",
          "MAIA": "Maia-3 79M (reference)", "UNIF": "Uniform (reference)"}
DELTA_BINS = [0.0, 1e-9, 0.10, 0.25, 0.50, 1.00, 2.00, np.inf]
BIN_LABELS = ["0 (best)", "0–0.1", "0.1–0.25", "0.25–0.5", "0.5–1", "1–2", "> 2"]
N_BOOT, SEED = 2000, 20261224
X_CLIP = 30.0           # exponent cap: exp(30) is already a probability of p_1**1e13 = 0
FLOOR = 1e-6            # same probability floor as the rest of the project


def band_of(elo: int) -> str:
    for lo, hi in BANDS:
        if lo <= elo < hi:
            return f"{lo}-{hi - 1}"
    return "other"


def load(split: str) -> pd.DataFrame:
    p = VALUES / f"{split}.jsonl"
    vals = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["complete"]:
                vals[r["position_id"]] = r["values_cp"]
    t = pd.read_parquet(TM / f"targets_{split}.parquet")
    t = t[t["position_id"].isin(vals)].copy()
    t["ply"] = t["ply"].astype(int)
    t["player_elo"] = t["player_elo"].astype(int)
    t["band"] = t["player_elo"].map(band_of)
    t["values"] = t["position_id"].map(vals)
    return t.reset_index(drop=True)


def arrays(t: pd.DataFrame, scaled: bool):
    """Padded delta matrix [n, K] (nan = no move), played index, legal-move counts, move lists."""
    K = int(t["values"].map(len).max())
    D = np.full((len(t), K), np.nan)
    j = np.zeros(len(t), dtype=int)
    moves = []
    for r, (vals, played) in enumerate(zip(t["values"], t["played_move_uci"])):
        mv = list(vals)
        v = np.clip(np.array([vals[m] for m in mv], dtype=float), -1000, 1000) / 100.0
        if scaled:
            v = np.sign(v) * np.log1p(np.abs(v))
        D[r, :len(mv)] = v.max() - v
        j[r] = mv.index(played)
        moves.append(mv)
    return D, j, moves


def logprobs(D: np.ndarray, s: float, c: float, link: str) -> np.ndarray:
    """log p over the padded move axis (-inf on padding)."""
    mask = ~np.isnan(D)
    x = np.where(mask, np.minimum((np.nan_to_num(D) / s) ** c, X_CLIP), np.inf)
    if link == "softmax":
        z = -x
        m = np.max(np.where(mask, z, -np.inf), axis=1, keepdims=True)
        return z - (m + np.log(np.sum(np.where(mask, np.exp(z - m), 0.0), axis=1, keepdims=True)))
    a = np.exp(np.where(mask, x, 0.0))                        # a_i >= 1, a = 1 for the best move(s)
    n1 = np.sum(mask & (a <= 1.0 + 1e-12), axis=1)
    q = -np.log(np.maximum(n1, 1)).astype(float)              # f(q) >= 0 here; root lies in [-ln K, -ln n1]
    for _ in range(60):                                       # Newton on the convex increasing f(q) = sum e^{q a} - 1
        e = np.where(mask, np.exp(q[:, None] * a), 0.0)
        f = e.sum(1) - 1.0
        fp = (a * e).sum(1)
        step = f / fp
        q = q - step
        if np.max(np.abs(step)) < 1e-12:
            break
    return np.where(mask, q[:, None] * a, -np.inf)


def nll_vec(D, j, s, c, link):
    lp = logprobs(D, s, c, link)
    return -np.maximum(lp[np.arange(len(j)), j], np.log(FLOOR))


def fit_mle(D, j, link, power):
    def obj(th):
        s, c = np.exp(th[0]), (np.exp(th[1]) if power else 1.0)
        return float(nll_vec(D, j, s, c, link).mean())
    best = None
    for s0 in (0.1, 0.5):                                     # two starts; the likelihood is smooth in (log s, log c)
        th0 = [np.log(s0), 0.0] if power else [np.log(s0)]
        r = minimize(obj, th0, method="L-BFGS-B", bounds=[(-8, 4)] + ([(-3, 2)] if power else []),
                     options={"ftol": 1e-10, "gtol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    s, c = float(np.exp(best.x[0])), (float(np.exp(best.x[1])) if power else 1.0)
    return {"s": s, "c": c, "train_nll": float(best.fun)}


def projected(D, s, c, link):
    """Projected best-move (equal-optimal) rate and average scaled difference."""
    p = np.exp(logprobs(D, s, c, link))
    best = np.nan_to_num(D) <= 1e-9
    return float((p * best).sum(1).mean()), float((p * np.nan_to_num(D)).sum(1).mean())


def fit_moments(D, j, Dsc, link):
    """Regan-style frequency fit: projected EV-match rate and ASD equal the observed ones."""
    obs_ev = float((D[np.arange(len(j)), j] <= 1e-9).mean())
    obs_asd = float(Dsc[np.arange(len(j)), j].mean())

    def obj(th):
        s, c = np.exp(th)
        ev = projected(D, s, c, link)[0]
        asd = projected(Dsc, s, c, link)[1]
        return ((ev - obs_ev) / obs_ev) ** 2 + ((asd - obs_asd) / obs_asd) ** 2
    best = min((minimize(obj, [np.log(s0), 0.0], method="L-BFGS-B", bounds=[(-8, 4), (-3, 2)],
                         options={"ftol": 1e-14, "gtol": 1e-9})
                for s0 in (0.1, 0.5)), key=lambda r: r.fun)
    s, c = np.exp(best.x)
    return {"s": float(s), "c": float(c), "moment_residual": float(best.fun)}


def main():
    t0 = time.time()
    tr, te = load("train"), load("test")
    if len(tr) < 500 or len(te) == 0:
        raise SystemExit(f"not enough valued positions yet (train {len(tr)}, test {len(te)})")
    meta_te = json.loads((VALUES / "test.meta.json").read_text())
    per_game = pd.read_parquet(TM / "targets_test.parquet").groupby("source_game_id")["position_id"].apply(set)
    full = [g for g in te["source_game_id"].unique() if per_game[g] <= set(te["position_id"])]
    te = te[te["source_game_id"].isin(full)].reset_index(drop=True)
    print(f"train {len(tr)} positions ({tr['source_game_id'].nunique()} games); test {len(te)} positions "
          f"({len(full)}/{len(per_game)} games fully valued)", flush=True)

    results = {"fits": {}, "test": {}}
    nll = {}                                                  # model -> per-position NLL on test
    for scaled in (False, True):
        tag = "scaled" if scaled else "raw"
        for name, (link, power) in MODELS.items():
            key = f"{name}_{tag}"
            nll[key] = np.empty(len(te))
            results["fits"][key] = {}
            for band in sorted(tr["band"].unique()):
                a, b = tr[tr["band"] == band], te[te["band"] == band]
                Da, ja, _ = arrays(a, scaled)
                fit = fit_mle(Da, ja, link, power)
                if b.empty:
                    results["fits"][key][band] = fit
                    continue
                Db, jb, _ = arrays(b, scaled)
                nll[key][b.index.to_numpy()] = nll_vec(Db, jb, fit["s"], fit["c"], link)
                Db_sc, _, _ = arrays(b, True)
                p = np.exp(logprobs(Db, fit["s"], fit["c"], link))
                fit["test_projected_ev_rate"] = float((p * (np.nan_to_num(Db) <= 1e-9)).sum(1).mean())
                fit["test_actual_ev_rate"] = float((Db[np.arange(len(jb)), jb] <= 1e-9).mean())
                fit["test_projected_asd"] = float((p * np.nan_to_num(Db_sc)).sum(1).mean())
                fit["test_actual_asd"] = float(Db_sc[np.arange(len(jb)), jb].mean())
                results["fits"][key][band] = fit
            print(f"  {key:<11} test NLL {nll[key].mean():.4f}", flush=True)

    # secondary: Regan-style frequency (moment) fitting of the two-parameter models, scaled deltas
    results["moment_fits"] = {}
    for name in ("SM2", "LL2"):
        link = MODELS[name][0]
        key = f"{name}_scaled_moments"
        nll[key] = np.empty(len(te))
        results["moment_fits"][key] = {}
        for band in sorted(tr["band"].unique()):
            a, b = tr[tr["band"] == band], te[te["band"] == band]
            Da, ja, _ = arrays(a, True)
            fit = fit_moments(Da, ja, Da, link)
            if not b.empty:
                Db, jb, _ = arrays(b, True)
                nll[key][b.index.to_numpy()] = nll_vec(Db, jb, fit["s"], fit["c"], link)
            results["moment_fits"][key][band] = fit
        print(f"  {key:<20} test NLL {nll[key].mean():.4f}", flush=True)

    # references on the same positions
    nll["MAIA"] = np.array([-np.log(max(maia_dist("M", g, p).get(m, 0.0), FLOOR))
                            for g, p, m in zip(te["source_game_id"], te["ply"], te["played_move_uci"])])
    nll["UNIF"] = np.log(te["values"].map(len).to_numpy(float))

    # paired cluster bootstrap over test source games
    games = te["source_game_id"].to_numpy()
    idx = pd.Series(np.arange(len(te))).groupby(games).apply(np.array).to_dict()
    gl = np.array(list(idx))
    rng = np.random.default_rng(SEED)
    boots = {k: np.empty(N_BOOT) for k in nll}
    for bi in range(N_BOOT):
        ix = np.concatenate([idx[g] for g in rng.choice(gl, len(gl), replace=True)])
        for k, v in nll.items():
            boots[k][bi] = v[ix].mean()
    for k, v in nll.items():
        results["test"][k] = {"mean_nll": float(v.mean()),
                              "ci95": [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]}
    pairs = [("SM2_scaled", "SM1_scaled"), ("SM2_scaled", "LL1_scaled"), ("SM1_raw", "LL1_raw"), ("SM2_raw", "LL2_raw"), ("SM1_scaled", "LL1_scaled"), ("SM2_scaled", "LL2_scaled"),
             ("SM2_scaled", "SM2_raw"), ("LL2_scaled", "LL2_raw"), ("LL2_scaled", "LL2_scaled_moments"),
             ("SM2_scaled", "SM2_scaled_moments"), ("SM2_scaled", "LL2_scaled_moments"), ("LL2_scaled", "MAIA")]
    results["paired_differences"] = []
    for a, b in pairs:
        d = boots[b] - boots[a]
        results["paired_differences"].append({
            "from": a, "to": b, "delta_mean_nll": float(nll[b].mean() - nll[a].mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "share_ge_0": float((d >= 0).mean()), "note": "negative = 'to' fits better (lower NLL)"})

    # per Elo band: LL2 - SM2 (scaled), paired bootstrap over the test games that have positions in the band
    results["by_band"] = {}
    rng_b = np.random.default_rng(SEED + 1)
    for band in sorted(te["band"].unique()):
        rows = te.index[te["band"] == band].to_numpy()
        bidx = pd.Series(rows).groupby(games[rows]).apply(np.array).to_dict()
        bg = np.array(list(bidx))
        diff = nll["LL2_scaled"] - nll["SM2_scaled"]
        bd = np.array([diff[np.concatenate([bidx[g] for g in rng_b.choice(bg, len(bg), replace=True)])].mean()
                       for _ in range(N_BOOT)])
        results["by_band"][band] = {
            "positions": int(len(rows)), "games": int(len(bg)),
            "SM2_scaled_nll": float(nll["SM2_scaled"][rows].mean()), "LL2_scaled_nll": float(nll["LL2_scaled"][rows].mean()),
            "delta_LL2_minus_SM2": float(diff[rows].mean()),
            "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}

    # where each link errs: observed vs predicted share of choices by value-loss bin (best fits, scaled deltas)
    shape = {}
    Draw, jraw, _ = arrays(te, False)
    for name in ("SM2", "LL2"):
        key = f"{name}_scaled"
        P = np.zeros_like(Draw)
        for band in te["band"].unique():
            rows = te.index[te["band"] == band].to_numpy()
            Db, _, _ = arrays(te.loc[rows], True)
            f = results["fits"][key][band]
            P[rows, :Db.shape[1]] = np.exp(logprobs(Db, f["s"], f["c"], MODELS[name][0]))
        pred, obs = [], []
        dr = np.nan_to_num(Draw, nan=-1)
        played_d = Draw[np.arange(len(jraw)), jraw]
        for lo, hi in zip(DELTA_BINS[:-1], DELTA_BINS[1:]):
            inb = (dr >= lo) & (dr < hi) if lo > 0 else (dr >= 0) & (dr < hi)
            pred.append(float((P * inb).sum()))
            obs.append(float(((played_d >= lo) & (played_d < hi)).sum() if lo > 0 else (played_d < hi).sum()))
        shape[key] = {"bins_pawns": BIN_LABELS, "predicted_choices": pred, "observed_choices": obs,
                      "observed_over_predicted": [o / p if p > 0 else None for o, p in zip(obs, pred)]}
    results["choice_share_by_value_loss"] = shape

    out = {"generator": SCRIPT, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "question": "Does Regan's loglog-linear link fit held-out human move choice better than softmax?",
           "status": "complete" if len(full) == len(per_game) else "interim",
           "coverage": {"train_positions": int(len(tr)), "train_games": int(tr["source_game_id"].nunique()),
                        "test_positions": int(len(te)), "test_games": len(full), "test_games_total": int(len(per_game))},
           "values": {"engine": meta_te["engine"], "depth": meta_te["depth"], "multipv": meta_te["multipv"]},
           "deltas": {"raw": "v_1 - v_i in pawns, v clipped to +-10",
                      "scaled": "F(v_1) - F(v_i), F(z) = sign(z) ln(1+|z|)"},
           "bands": [f"{lo}-{hi - 1}" for lo, hi in BANDS], "labels": LABELS,
           "bootstrap": {"n": N_BOOT, "seed": SEED, "cluster": "test source game"}, **results,
           "elapsed_s": round(time.time() - t0, 1)}
    dest = config.ARTIFACTS / "loglog_vs_softmax.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest.relative_to(ROOT)} ({out['status']}) in {out['elapsed_s']}s")
    for d in results["paired_differences"]:
        print(f"  {d['from']:>18} -> {d['to']:<20} dNLL {d['delta_mean_nll']:+.4f} "
              f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
