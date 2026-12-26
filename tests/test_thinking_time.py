"""Thinking-time study (experiments/36): the arithmetic the paper's numbers rest on.

1. Time spent and time left from Lichess clocks: the player's previous clock minus the clock after the move, plus the
   increment; the base time before a player's first move; never negative.
2. Per-move statistics: the best-move indicator, the projected best-move probability, and the utility-only entropy
   H_U (0 with one legal move, ln k with k equal moves).
3. The within-player regression recovers the true slope when players differ in both time use and skill, where the
   pooled regression is biased.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e36", ROOT / "experiments" / "36_thinking_time.py")
e36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e36)


def test_time_spent_and_left(tmp_path, monkeypatch):
    # 180+2: white and black clocks after plies 0..5 (Lichess %clk includes the increment)
    g = {"game_id": "g1", "time_control": "180+2", "clocks": [182.0, 175.0, 170.0, 160.0, 171.0, 150.0]}
    f = tmp_path / "games.jsonl"
    f.write_text(json.dumps(g) + "\n", encoding="utf-8")
    monkeypatch.setattr(e36, "GAMES", f)
    te = pd.DataFrame({"source_game_id": ["g1"] * 6, "ply": list(range(6))})
    out = e36.clocks(te)
    # ply 0: base 180 -> 182 after +2 increment: spent 0; ply 1: 180 -> 175: spent 7
    # ply 2: 182 -> 170: 14; ply 3: 175 -> 160: 17; ply 4: 170 -> 171: 1; ply 5: 160 -> 150: 12
    assert out["spent"].tolist() == [0.0, 7.0, 14.0, 17.0, 1.0, 12.0]
    assert out["left"].tolist() == [180.0, 180.0, 182.0, 175.0, 170.0, 160.0]
    # a clock that rises by more than the increment (rounding, lag compensation) never gives negative time
    g["clocks"] = [182.0, 175.0, 186.0]
    f.write_text(json.dumps(g) + "\n", encoding="utf-8")
    assert e36.clocks(pd.DataFrame({"source_game_id": ["g1"], "ply": [2]}))["spent"].tolist() == [0.0]


def test_per_move_statistics():
    te = pd.DataFrame({
        "band": ["1400-1799"] * 3,
        "values": [{"e2e4": 30}, {"a": 0, "b": 0, "c": 0}, {"a": 50, "b": -250}],
        "played_move_uci": ["e2e4", "b", "b"],
    })
    fits = {"1400-1799": {"s": 0.5, "c": 0.5}}
    out = e36.per_move(te, fits, "loglog")
    assert out["M"].tolist() == [1.0, 1.0, 0.0]                   # a tie for best counts as best
    np.testing.assert_allclose(out["pi"].iloc[:2], [1.0, 1.0])     # one legal move, or all moves equal
    assert 0.0 < out["pi"].iloc[2] < 1.0
    np.testing.assert_allclose(out["H_U"].iloc[:2], [0.0, np.log(3)], atol=1e-12)
    np.testing.assert_allclose(out["r_ev"], out["M"] - out["pi"])
    assert out["asd"].iloc[2] > 0 and out["asd"].iloc[0] == 0      # the played move lost value only in position 3


def test_within_player_slope_removes_player_confounding():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(300):
        skill = rng.normal()
        for _ in range(30):
            log_t = 2.0 + 0.8 * skill + rng.normal()                 # better players also think longer here
            r = 0.3 * skill - 0.05 * log_t + rng.normal(0, 0.3)      # true within-player slope -0.05
            rows.append((f"g{p}", "white", "1400-1799", 2 ** log_t - 1, 400.0, r))
    df = pd.DataFrame(rows, columns=["source_game_id", "color", "band", "spent", "left", "r_ev"])
    n = len(df)                                                       # nuisance inputs, unrelated to r
    df["left"] = rng.choice([30.0, 90.0, 200.0, 400.0], size=n)
    df["H_U"], df["hazard"] = rng.uniform(0.5, 2.5, n), rng.uniform(0.1, 0.5, n)
    df["r_asd"], df["pi"], df["M"], df["asd"], df["asd_proj"], df["asd_var"] = df["r_ev"], 0.5, 0.5, 0.2, 0.2, 0.1
    idx = pd.Series(np.arange(len(df))).groupby(df["source_game_id"].to_numpy()).apply(np.array).to_dict()
    gl = np.array(list(idx))
    draws = np.random.default_rng(1).integers(0, len(gl), size=(20, len(gl)))
    est = e36.summarise(df, idx, gl, draws)
    assert abs(est["posthoc_slope_within_ev"]["value"] + 0.05) < 0.01
    assert est["slope_raw_ev"]["value"] > 0.0                        # pooled slope has the wrong sign here


spec39 = importlib.util.spec_from_file_location("e39", ROOT / "experiments" / "39_thinking_depth.py")
e39 = importlib.util.module_from_spec(spec39)
spec39.loader.exec_module(e39)


def profile(shallow: dict, deep: dict) -> dict:
    return {**{str(d): shallow for d in range(1, 12)}, "12": deep}


def test_depth_measures_obvious_position():
    p = profile({"a": 80, "b": 0, "c": -40}, {"a": 90, "b": -10, "c": -60})
    assert e39.depth_measures(p, "a") == {"HIDDEN": 0.0, "TRAP": 0.0, "FELL": 0.0}
    assert e39.depth_measures(p, "b")["FELL"] == 0.0          # a miss, but not of a shallow-best move


def test_depth_measures_hidden_best_and_trap():
    # shallow search prefers b (+1 pawn) and rates the true best a at 0; depth 12 refutes b (-1 pawn, a loss of 1.5)
    p = profile({"a": 0, "b": 100, "c": -200}, {"a": 50, "b": -100, "c": -200})
    m = e39.depth_measures(p, "b")
    np.testing.assert_allclose(m["HIDDEN"], np.log(2.0))      # F(+1) - F(0) = ln 2 at every shallow depth
    assert m["TRAP"] == 1.0 and m["FELL"] == 1.0
    assert e39.depth_measures(p, "a")["FELL"] == 0.0          # finding the best move is never a FELL
