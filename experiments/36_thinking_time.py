"""Is thinking bad for you? Decision quality against time consumed and time available, on held-out games.

Regan's CSE 702 seminar asks: "What is the relationship between the quality of decisions and the time to make them,
both time available and time consumed?" In his RIT colloquium (Nov. 2024, "Time and Difficulty") he reports that
moves made quickly have a far higher intrinsic performance rating than moves made after long thought (players rated
2000-2200: about 3235 at <= 10 s against about 1235-1460 after 5-15 min; the same for under-8s), calls it
"Thinking Is Bad For You", and notes that a utility-only entropy proposed by his students tracks both thinking time
and quality. This experiment tests that finding on held-out online games and asks whether difficulty explains it.

Analysis plan, fixed in this file before the analysis was run (bins were chosen from the distribution of time spent
and time left only, not from any outcome):
  Data:    the 12,863 test positions of the leakage-safe benchmark (321 whole games, mostly 10-minute rapid) with a
           Stockfish depth-12 value for every legal move (experiments/29) and Lichess clock times for every move.
  Time:    spent = clock before the move (the player's clock after their previous move, or the base time) - clock
           after it + increment, clipped at 0; left = clock before the move.
  Model:   the per-Elo-band human models fitted on TRAINING games in experiments/30 (no refit here).
           Primary: Regan's loglog-linear link with (s, c), raw deltas (LL2_raw), whose projected best-move rate is
           the best calibrated of the four links. Robustness: the softmax with (s, c) (SM2_raw).
  Outcome: per move, the EV-match residual M - pi (M = 1 if the played move has the best value, pi = the model's
           projected probability of a best-value move): positive = the player found the best move more often than
           the model projects for that position and that rating. Secondary: the scaled-difference residual
           projected ASD - actual ASD (scaled deltas, ln(1 + |v|) transform; positive = lost less value).
  Difficulty (computed from values only): hazard = the model's expected scaled loss sum_i p_i delta_i (Regan's
           E_L); H_U = entropy of w_i ~ exp(-delta_i / 0.5 pawn) over legal moves, our utility-only entropy
           (analogous to, not identical with, the H_U of Regan's seminar).
  Bins:    spent < 2, 2-5, 5-10, 10-30, 30-60, >= 60 s; left < 60, 60-120, 120-300, >= 300 s; every bin
           includes its lower edge and excludes its upper edge (Lichess clocks have whole seconds).
  H1 (Regan's finding): the EV-match residual falls with time spent: coefficient on log2(1 + spent) < 0 in an OLS
           regression of M - pi on log2(1 + spent) with controls H_U, log(hazard), time-left bins and Elo band;
           95% CI from a cluster bootstrap over games (2,000 resamples) excludes 0.
  H2 (time pressure): the EV-match residual with < 60 s left is below that with >= 300 s left (same bootstrap).
  Also: residual by time-spent bin within H_U tertiles; the same regression without controls (how much of the
           slope the measured difficulty explains); mean hazard, H_U and time left per time-spent bin.
  Post hoc (added after the first run, labelled as such in the output): the within-player slope, from the same
           regression after demeaning every variable within each (game, colour), so that each player is compared only
           with themselves in that game.
Caveats: online rapid, not in-person classical; one search depth; no depth term h; observational (long thinks may
select positions that are hard in ways depth-12 values do not show).

Output: data/artifacts/thinking_time.json
Run:    .venv/Scripts/python experiments/36_thinking_time.py
"""
from __future__ import annotations

import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("e30", HERE / "30_loglog_vs_softmax.py")
e30 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e30)

SCRIPT = "experiments/36_thinking_time.py"
ART = ROOT / "data" / "artifacts"
GAMES = ROOT / "data" / "interim" / "games.jsonl"
SPENT_BINS = [0, 2, 5, 10, 30, 60, np.inf]
SPENT_LABELS = ["< 2 s", "2–5 s", "5–10 s", "10–30 s", "30–60 s", "≥ 60 s"]
LEFT_BINS = [0, 60, 120, 300, np.inf]
LEFT_LABELS = ["< 1 min", "1–2 min", "2–5 min", "≥ 5 min"]
TAU_HU = 0.5
MODELS = {"LL2_raw": "loglog", "SM2_raw": "softmax"}
PRIMARY = "LL2_raw"
N_BOOT, SEED = 2000, 20261225


def clocks(te: pd.DataFrame) -> pd.DataFrame:
    games = {}
    for line in GAMES.read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        games[g["game_id"]] = g
    spent, left, tc = [], [], []
    for gid, ply in zip(te["source_game_id"], te["ply"]):
        g = games[gid]
        base, inc = (int(x) for x in g["time_control"].split("+"))
        c = g["clocks"]
        prev = c[ply - 2] if ply >= 2 else float(base)
        spent.append(max(prev - c[ply] + inc, 0.0))
        left.append(prev)
        tc.append(g["time_control"])
    te = te.copy()
    te["spent"], te["left"], te["time_control"] = spent, left, tc
    return te


def per_move(te: pd.DataFrame, fits: dict, link: str) -> pd.DataFrame:
    """Observed and projected best-move and scaled-difference statistics per position under the band model."""
    out = pd.DataFrame(index=te.index)
    for band, b in te.groupby("band"):
        D, j, _ = e30.arrays(b, scaled=False)
        Dsc, _, _ = e30.arrays(b, scaled=True)
        f = fits[band]
        p = np.exp(e30.logprobs(D, f["s"], f["c"], link))
        best = np.nan_to_num(D, nan=np.inf) <= 1e-9
        dsc = np.nan_to_num(Dsc)
        rows = np.arange(len(j))
        w = np.where(np.isnan(D), 0.0, np.exp(-np.nan_to_num(D) / TAU_HU))
        w = w / w.sum(1, keepdims=True)
        out.loc[b.index, "M"] = best[rows, j].astype(float)
        out.loc[b.index, "pi"] = (p * best).sum(1)
        out.loc[b.index, "asd"] = dsc[rows, j]
        out.loc[b.index, "asd_proj"] = (p * dsc).sum(1)
        out.loc[b.index, "asd_var"] = np.maximum((p * dsc ** 2).sum(1) - (p * dsc).sum(1) ** 2, 0.0)
        out.loc[b.index, "hazard"] = (p * dsc).sum(1)
        out.loc[b.index, "H_U"] = -(np.where(w > 0, w * np.log(np.where(w > 0, w, 1.0)), 0.0)).sum(1)
    out["r_ev"] = out["M"] - out["pi"]
    out["r_asd"] = out["asd_proj"] - out["asd"]
    return out


def design(df: pd.DataFrame, controls: bool) -> np.ndarray:
    cols = [np.ones(len(df)), np.log2(1.0 + df["spent"].to_numpy())]
    if controls:
        cols += [df["H_U"].to_numpy(), np.log(np.maximum(df["hazard"].to_numpy(), 1e-3))]
        lb = pd.cut(df["left"], LEFT_BINS, right=False, labels=False).to_numpy()
        cols += [(lb == k).astype(float) for k in range(len(LEFT_LABELS) - 1)]       # reference: >= 5 min
        bands = sorted(df["band"].unique())
        cols += [(df["band"] == b).to_numpy(float) for b in bands[1:]]
    return np.column_stack(cols)


def summarise(df: pd.DataFrame, idx: dict, gl: np.ndarray, draws: np.ndarray) -> dict:
    """Point estimates and cluster-bootstrap CIs for every pre-specified quantity."""
    sb = pd.cut(df["spent"], SPENT_BINS, right=False, labels=False).to_numpy()
    lb = pd.cut(df["left"], LEFT_BINS, right=False, labels=False).to_numpy()
    hu_cut = np.quantile(df["H_U"], [1 / 3, 2 / 3])
    ht = np.digitize(df["H_U"], hu_cut)
    sb3 = np.digitize(df["spent"], [5, 30])                                           # < 5 s, 5-30 s, >= 30 s
    X = {k: design(df, k == "controlled") for k in ("raw", "controlled")}
    y = {"ev": df["r_ev"].to_numpy(), "asd": df["r_asd"].to_numpy()}
    player = pd.factorize(df["source_game_id"] + ":" + df["color"])[0]
    Xw = design(df, True)[:, [1, 2, 3, 4, 5, 6]]                                  # log time, H_U, log hazard, time left

    def within(ix, yv):
        g = player[ix]
        cnt = np.bincount(g)
        keep = cnt[g] > 1
        ix, g = ix[keep], g[keep]
        A = np.column_stack([Xw[ix], yv[ix]])
        means = np.stack([np.bincount(g, weights=A[:, k]) / np.maximum(np.bincount(g), 1) for k in range(A.shape[1])], 1)
        A = A - means[g]
        return np.linalg.lstsq(A[:, :-1], A[:, -1], rcond=None)[0][0]

    def stats(ix):
        s = {}
        for k in range(len(SPENT_LABELS)):
            m = ix[sb[ix] == k]
            s[f"spent{k}_ev"], s[f"spent{k}_asd"] = y["ev"][m].mean(), y["asd"][m].mean()
        for k in range(len(LEFT_LABELS)):
            m = ix[lb[ix] == k]
            s[f"left{k}_ev"], s[f"left{k}_asd"] = y["ev"][m].mean(), y["asd"][m].mean()
        for h in range(3):
            for k in range(3):
                m = ix[(ht[ix] == h) & (sb3[ix] == k)]
                s[f"hu{h}_sp{k}_ev"] = y["ev"][m].mean() if len(m) else np.nan
        for xk, Xm in X.items():
            for yk, yv in y.items():
                beta = np.linalg.lstsq(Xm[ix], yv[ix], rcond=None)[0]
                s[f"slope_{xk}_{yk}"] = beta[1]
        for yk, yv in y.items():
            s[f"posthoc_slope_within_{yk}"] = within(ix, yv)
        s["h2_ev"] = s["left0_ev"] - s[f"left{len(LEFT_LABELS) - 1}_ev"]
        s["h2_asd"] = s["left0_asd"] - s[f"left{len(LEFT_LABELS) - 1}_asd"]
        return s

    point = stats(np.arange(len(df)))
    boots = [stats(np.concatenate([idx[g] for g in gl[d]])) for d in draws]
    res = {}
    for k, v in point.items():
        b = np.array([bb[k] for bb in boots], dtype=float)
        b = b[~np.isnan(b)]
        res[k] = {"value": float(v), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                  "share_lt_0": float((b < 0).mean())}
    return res


def tables(df: pd.DataFrame) -> dict:
    sb = pd.cut(df["spent"], SPENT_BINS, right=False, labels=SPENT_LABELS)
    lb = pd.cut(df["left"], LEFT_BINS, right=False, labels=LEFT_LABELS)

    def tab(by):
        g = df.groupby(by, observed=False)
        z_ev = g.apply(lambda d: d["r_ev"].sum() / np.sqrt((d["pi"] * (1 - d["pi"])).sum()), include_groups=False)
        z_asd = g.apply(lambda d: d["r_asd"].sum() / np.sqrt(d["asd_var"].sum()), include_groups=False)
        t = pd.DataFrame({"n": g.size(), "actual_ev": g["M"].mean(), "projected_ev": g["pi"].mean(),
                          "actual_asd": g["asd"].mean(), "projected_asd": g["asd_proj"].mean(),
                          "z_ev": z_ev, "z_asd": z_asd, "hazard": g["hazard"].mean(), "H_U": g["H_U"].mean(),
                          "median_spent_s": g["spent"].median(), "median_left_s": g["left"].median()})
        return {str(k): {c: float(v) for c, v in row.items()} for k, row in t.iterrows()}
    return {"by_spent": tab(sb), "by_left": tab(lb)}


def main() -> None:
    t0 = time.time()
    fits_all = json.loads((ART / "loglog_vs_softmax.json").read_text(encoding="utf-8"))["fits"]
    te = e30.load("test")
    per_game = pd.read_parquet(e30.TM / "targets_test.parquet").groupby("source_game_id")["position_id"].apply(set)
    full = [g for g in te["source_game_id"].unique() if per_game[g] <= set(te["position_id"])]
    te = clocks(te[te["source_game_id"].isin(full)].reset_index(drop=True))
    print(f"test positions {len(te)} from {len(full)} games", flush=True)

    games = te["source_game_id"].to_numpy()
    idx = pd.Series(np.arange(len(te))).groupby(games).apply(np.array).to_dict()
    gl = np.array(list(idx))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(gl), size=(N_BOOT, len(gl)))                      # same resamples for every model

    out = {"generator": SCRIPT, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "question": "Regan CSE 702 item 4: decision quality vs time consumed and time available",
           "plan": "fixed in the docstring of " + SCRIPT + " before the analysis was run",
           "data": {"positions": int(len(te)), "games": int(len(full)),
                    "time_controls": te.drop_duplicates("source_game_id")["time_control"].value_counts().head(8).to_dict(),
                    "spent_quantiles_s": {str(q): float(np.percentile(te["spent"], q)) for q in (5, 25, 50, 75, 95, 99)}},
           "bins": {"spent": SPENT_LABELS, "left": LEFT_LABELS, "H_U_tau_pawns": TAU_HU},
           "bootstrap": {"n": N_BOOT, "seed": SEED, "cluster": "source game"}, "primary": PRIMARY, "models": {}}
    for name, link in MODELS.items():
        df = pd.concat([te[["source_game_id", "color", "band", "spent", "left"]], per_move(te, fits_all[name], link)], axis=1)
        out["models"][name] = {"link": link, "overall": {"actual_ev": float(df["M"].mean()), "projected_ev": float(df["pi"].mean()),
                                                         "actual_asd": float(df["asd"].mean()), "projected_asd": float(df["asd_proj"].mean())},
                               "tables": tables(df), "estimates": summarise(df, idx, gl, draws),
                               "corr_log_spent": {k: float(np.corrcoef(np.log2(1 + df["spent"]), df[k])[0, 1])
                                                  for k in ("H_U", "hazard")}}
        e = out["models"][name]["estimates"]
        print(f"{name}: slope EV raw {e['slope_raw_ev']['value']:+.4f} {e['slope_raw_ev']['ci95']}, controlled "
              f"{e['slope_controlled_ev']['value']:+.4f} {e['slope_controlled_ev']['ci95']}; H2 EV {e['h2_ev']['value']:+.4f} "
              f"{e['h2_ev']['ci95']}; within-player (post hoc) {e['posthoc_slope_within_ev']['value']:+.4f} "
              f"{e['posthoc_slope_within_ev']['ci95']}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    (ART / "thinking_time.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote data/artifacts/thinking_time.json in {out['elapsed_s']} s")


if __name__ == "__main__":
    main()
