"""Do long thinks mark positions whose difficulty only shows at depth? A follow-up to experiments/36.

experiments/36 found that the best-move rate falls, relative to the human model's projection, as the time spent on a
move grows, and that the difficulty measurable from depth-12 values (the model's expected loss, a utility-only
entropy) explains almost none of it. The first explanation left open is difficulty invisible at depth 12: positions
where the truly best move looks bad to a shallow search, or where a shallow search prefers a move that deep search
refutes. Regan's full model has a term h for this, built from values at several depths. This experiment measures it.

Analysis plan, fixed in this file before the depth profiles (experiments/38) were computed:
  Data:    the experiments/36 positions with a complete depth profile whose depth-12 values equal experiments/29's.
  Values:  pawns from the side to move, clipped to +-10, on Regan's scale F(v) = sign(v) ln(1 + |v|).
           Shallow depths are 1-6; the reference is depth 12.
  HIDDEN (primary): the mean over shallow depths d of F(best value at depth d) - F(best depth-d value among the
           depth-12 best moves): 0 when the truly best move is also best at every shallow depth; large when a shallow
           search rates it far below its rival.
  TRAP (secondary): 1 if some move is best at a shallow depth but loses at least 0.5 pawn (unscaled) at depth 12.
  FELL (descriptive, misses only): the played move is not best at depth 12 but was best at some shallow depth.
  H3:      adding HIDDEN and TRAP to the controls of experiments/36's H1 regression moves the coefficient on
           log2(1 + seconds spent) toward zero; reported as the change in slope with a cluster-bootstrap 95% CI
           (same 2,000 game resamples and seed as experiments/36) and as the share of the H1 slope it explains.
  Also:    correlations of log time with HIDDEN and TRAP; the best-move residual by time spent for HIDDEN = 0 and
           HIDDEN > 0; among misses, the share that FELL by time spent.
Primary model: Regan's loglog-linear link (LL2_raw), as in experiments/36.

Output: data/artifacts/thinking_depth.json
Run:    .venv/Scripts/python experiments/39_thinking_depth.py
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
spec = importlib.util.spec_from_file_location("e36", HERE / "36_thinking_time.py")
e36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e36)
e30 = e36.e30

SCRIPT = "experiments/39_thinking_depth.py"
DEPTHS = ROOT / "data" / "interim" / "allmoves" / "test_depths.jsonl"
SHALLOW = range(1, 7)
DEEP = 12
TRAP_PAWNS = 0.5
SPENT3 = [5, 30]                                             # < 5 s, 5-30 s, >= 30 s (as experiments/36)


def F(v_cp: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v_cp, dtype=float), -1000, 1000) / 100.0
    return np.sign(v) * np.log1p(np.abs(v))


def depth_measures(values_by_depth: dict, played: str) -> dict:
    """HIDDEN, TRAP and FELL for one position from its depth profile {depth: {move: centipawns}}."""
    deep = values_by_depth[str(DEEP)]
    moves = list(deep)
    v12 = np.array([deep[m] for m in moves], dtype=float)
    best12 = v12 >= v12.max()                                 # all moves of best depth-12 value
    hidden, shallow_best = [], set()
    for d in SHALLOW:
        vd = np.array([values_by_depth[str(d)][m] for m in moves], dtype=float)
        hidden.append(float(F(vd.max()) - F(vd[best12].max())))
        shallow_best |= {m for m, x in zip(moves, vd) if x >= vd.max()}
    loss12 = (v12.max() - v12) / 100.0
    trap = any(loss12[moves.index(m)] >= TRAP_PAWNS for m in shallow_best)
    is_best = bool(best12[moves.index(played)])
    return {"HIDDEN": float(np.mean(hidden)), "TRAP": float(trap),
            "FELL": float((not is_best) and played in shallow_best)}


def main() -> None:
    t0 = time.time()
    fits = json.loads((e36.ART / "loglog_vs_softmax.json").read_text(encoding="utf-8"))["fits"]["LL2_raw"]
    te = e30.load("test")
    per_game = pd.read_parquet(e30.TM / "targets_test.parquet").groupby("source_game_id")["position_id"].apply(set)
    full = [g for g in te["source_game_id"].unique() if per_game[g] <= set(te["position_id"])]
    te = e36.clocks(te[te["source_game_id"].isin(full)].reset_index(drop=True))
    prof, n_bad = {}, 0
    for line in DEPTHS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["complete"] and r["matches_exp29"]:
            prof[r["position_id"]] = r["values_by_depth"]
        else:
            n_bad += 1
    n_all = len(te)
    te = te[te["position_id"].isin(prof)].reset_index(drop=True)
    dm = pd.DataFrame([depth_measures(prof[p], m) for p, m in zip(te["position_id"], te["played_move_uci"])])
    df = pd.concat([te[["source_game_id", "color", "band", "spent", "left"]], e36.per_move(te, fits, "loglog"), dm], axis=1)
    print(f"positions with depth profiles {len(df)} of {n_all} ({n_bad} incomplete or not matching experiments/29)", flush=True)

    games = df["source_game_id"].to_numpy()
    idx = pd.Series(np.arange(len(df))).groupby(games).apply(np.array).to_dict()
    gl = np.array(list(idx))
    draws = np.random.default_rng(e36.SEED).integers(0, len(gl), size=(e36.N_BOOT, len(gl)))

    X_h1 = e36.design(df, True)
    X_h3 = np.column_stack([X_h1, df["HIDDEN"].to_numpy(), df["TRAP"].to_numpy()])
    y = df["r_ev"].to_numpy()
    sb3 = np.digitize(df["spent"], SPENT3)
    hid = (df["HIDDEN"].to_numpy() > 0).astype(int)
    miss = df["M"].to_numpy() == 0

    def stats(ix):
        s = {"slope_h1": np.linalg.lstsq(X_h1[ix], y[ix], rcond=None)[0][1],
             "slope_h3": np.linalg.lstsq(X_h3[ix], y[ix], rcond=None)[0][1]}
        s["delta"] = s["slope_h3"] - s["slope_h1"]
        for h in range(2):
            for k in range(3):
                m = ix[(hid[ix] == h) & (sb3[ix] == k)]
                s[f"hidden{h}_sp{k}_ev"] = y[m].mean() if len(m) else np.nan
        for k in range(3):
            m = ix[miss[ix] & (sb3[ix] == k)]
            s[f"fell_sp{k}"] = df["FELL"].to_numpy()[m].mean() if len(m) else np.nan
        return s

    point = stats(np.arange(len(df)))
    boots = [stats(np.concatenate([idx[g] for g in gl[d]])) for d in draws]
    est = {}
    for k, v in point.items():
        b = np.array([bb[k] for bb in boots], dtype=float)
        b = b[~np.isnan(b)]
        est[k] = {"value": float(v), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    lt = np.log2(1 + df["spent"].to_numpy())
    out = {"generator": SCRIPT, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "plan": "fixed in the docstring of " + SCRIPT + " before the depth profiles were computed",
           "data": {"positions": int(len(df)), "positions_in_exp36": int(n_all), "excluded_profiles": int(n_bad),
                    "games": int(df["source_game_id"].nunique()),
                    "share_hidden_gt0": float((df["HIDDEN"] > 0).mean()), "share_trap": float(df["TRAP"].mean()),
                    "share_fell_among_misses": float(df.loc[miss, "FELL"].mean()),
                    "n_hidden": {"0": int((hid == 0).sum()), "gt0": int((hid == 1).sum())},
                    "n_by_spent3": {str(k): int((sb3 == k).sum()) for k in range(3)}},
           "settings": {"shallow_depths": list(SHALLOW), "deep": DEEP, "trap_pawns": TRAP_PAWNS, "model": "LL2_raw",
                        "bootstrap": {"n": e36.N_BOOT, "seed": e36.SEED}},
           "corr_log_spent": {k: float(np.corrcoef(lt, df[k])[0, 1]) for k in ("HIDDEN", "TRAP")},
           "mean_by_spent3": {str(k): {c: float(df.loc[sb3 == k, c].mean()) for c in ("HIDDEN", "TRAP")} for k in range(3)},
           "estimates": est,
           "share_of_h1_slope_explained": float(point["delta"] / -point["slope_h1"])}
    out["elapsed_s"] = round(time.time() - t0, 1)
    (e36.ART / "thinking_depth.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"slope H1 {point['slope_h1']:+.4f}, with depth controls {point['slope_h3']:+.4f}; change {point['delta']:+.4f} "
          f"{est['delta']['ci95']}; corr(log t, HIDDEN) {out['corr_log_spent']['HIDDEN']:+.3f}")
    print(f"wrote data/artifacts/thinking_depth.json in {out['elapsed_s']} s")


if __name__ == "__main__":
    main()
