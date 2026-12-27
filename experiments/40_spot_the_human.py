"""Spot the human: a two-alternative test on held-out positions, and the rounds shown on the website (additive).

Question: shown the move a human played and Stockfish's first choice, which one is the human's?

Pool    : every held-out test position where the human did NOT play Stockfish's first choice (otherwise the two moves
          are the same). No other filter, so no position is chosen for being easy or hard for a model.
Answer  : a model picks the move to which it gives more probability. An exact tie counts one half.
Interval: 95% percentile bootstrap over source games (2,000 resamples), because positions in a game are not independent.
Rounds  : N_PER_BAND positions per rating band, drawn uniformly from the pool with a fixed seed, at most one per game.
          The website shows them in the drawn order.
Status  : exploratory; written after the Qwen evaluation was complete and not part of the frozen plan.

Outputs : data/artifacts/spot_the_human.json, copied to apps/web/public/data/ for the site.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services"))
from analyzer import config  # noqa: E402
from analyzer.compare.dists import load_qwen, maia_dist, validate  # noqa: E402

SEED, N_BOOT, N_PER_BAND = 20261226, 2000, 10
BANDS = [(1000, 1399), (1400, 1799), (1800, 2199), (2200, 2699)]


def choice_score(p_human: float, p_engine: float) -> float:
    """1 if the model prefers the human's move, 0 if it prefers the engine's, 0.5 on an exact tie."""
    return 0.5 if p_human == p_engine else float(p_human > p_engine)


def in_words(board: chess.Board, uci: str) -> str:
    """The move in plain words, for visitors who do not read chess notation."""
    m = chess.Move.from_uci(uci)
    if board.is_castling(m):
        return "castles kingside" if board.is_kingside_castling(m) else "castles queenside"
    name, to = chess.piece_name(board.piece_at(m.from_square).piece_type), chess.square_name(m.to_square)
    if board.is_capture(m):
        taken = "pawn" if board.is_en_passant(m) else chess.piece_name(board.piece_at(m.to_square).piece_type)
        words = f"{name} takes {taken} on {to}"
    else:
        words = f"{name} to {to}"
    return words + (f", promotes to {chess.piece_name(m.promotion)}" if m.promotion else "")


def cluster_ci(games: np.ndarray, x: np.ndarray, rng_seed: int = SEED) -> list[float]:
    """95% bootstrap interval of the mean of x, resampling whole games."""
    g = pd.DataFrame({"g": games, "x": x}).groupby("g")["x"].agg(["sum", "count"]).to_numpy(float)
    ix = np.random.default_rng(rng_seed).integers(0, len(g), (N_BOOT, len(g)))
    s = g[ix].sum(axis=1)
    return [float(v) for v in np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])]


def main() -> None:
    t0 = time.time()
    t = pd.read_parquet(config.INTERIM / "three_model" / "targets_test.parquet")
    t["engine_move"] = [list(s)[0] for s in t["sf_moves"]]
    pool = t[t["played_move_uci"] != t["engine_move"]].reset_index(drop=True)
    qwen = load_qwen("regan_aligned", "test")
    assert qwen is not None and set(t["position_id"]) <= set(qwen), "the held-out Qwen run is not complete"

    rows = []
    for r in pool.itertuples():
        m = validate(maia_dist("M", r.source_game_id, r.ply), r.fen, "M")
        q = validate(qwen[r.position_id]["prob"], r.fen, "Q")
        rows.append((m[r.played_move_uci], m[r.engine_move], q[r.played_move_uci], q[r.engine_move]))
    pool[["m_h", "m_e", "q_h", "q_e"]] = rows
    pool["M"] = [choice_score(a, b) for a, b in zip(pool["m_h"], pool["m_e"])]
    pool["Q"] = [choice_score(a, b) for a, b in zip(pool["q_h"], pool["q_e"])]
    games = pool["source_game_id"].to_numpy()

    acc = {k: {"accuracy": float(pool[k].mean()), "ci95": cluster_ci(games, pool[k].to_numpy())} for k in ("M", "Q")}
    by_band, rounds = [], []
    rng = np.random.default_rng(SEED)
    used: set[str] = set()
    drawn = []
    for lo, hi in BANDS:
        b = pool[(pool["player_elo"].astype(int) >= lo) & (pool["player_elo"].astype(int) <= hi)]
        by_band.append({"band": f"{lo}-{hi}", "n": int(len(b)), "M": float(b["M"].mean()), "Q": float(b["Q"].mean())})
        take = []
        for i in rng.permutation(b.index.to_numpy()):
            if pool.at[i, "source_game_id"] not in used:
                used.add(pool.at[i, "source_game_id"])
                take.append(i)
            if len(take) == N_PER_BAND:
                break
        drawn.append(take)
    for k in range(N_PER_BAND):          # one position from each rating band in turn
        for take in drawn:
            r = pool.loc[take[k]]
            board = chess.Board(r["fen"])
            san = {u: board.san(chess.Move.from_uci(u)) for u in (r["played_move_uci"], r["engine_move"])}
            words = {u: in_words(board, u) for u in san}
            if len(set(words.values())) == 1:     # e.g. two rooks that can both go to d8
                words = {u: f"{w} (from {u[:2]})" for u, w in words.items()}
            rounds.append({
                "fen": r["fen"], "side": r["side_to_move"], "elo": int(r["player_elo"]), "move_number": board.fullmove_number,
                "human": {"uci": r["played_move_uci"], "san": san[r["played_move_uci"]], "words": words[r["played_move_uci"]], "maia": round(r["m_h"], 4), "qwen": round(r["q_h"], 4)},
                "engine": {"uci": r["engine_move"], "san": san[r["engine_move"]], "words": words[r["engine_move"]], "maia": round(r["m_e"], 4), "qwen": round(r["q_e"], 4)},
                "maia_correct": r["M"], "qwen_correct": r["Q"],
                "human_first": bool(rng.integers(0, 2)),
            })
    out = {
        "generator": "experiments/40_spot_the_human.py",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "exploratory",
        "question": "Shown the human's move and Stockfish's first choice, which one did the human play?",
        "pool": {"positions": int(len(pool)), "games": int(pool["source_game_id"].nunique()), "of_test_positions": int(len(t)),
                 "rule": "every held-out position where the human did not play Stockfish's first choice"},
        "models": {"M": {"label": "Maia-3 79M", **acc["M"]}, "Q": {"label": "Qwen3-8B-Base", **acc["Q"]}, "chance": 0.5},
        "ties": {k: int((pool[k] == 0.5).sum()) for k in ("M", "Q")},
        "by_band": by_band,
        "bootstrap": {"n": N_BOOT, "seed": SEED, "cluster": "source game"},
        "rounds_rule": f"{N_PER_BAND} per rating band, uniform from the pool with seed {SEED}, at most one per game",
        "rounds": rounds,
    }
    (config.ARTIFACTS / "spot_the_human.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (config.WEB_DATA / "spot_the_human.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("pool", "models", "ties", "by_band")}, indent=1), f"{time.time() - t0:.0f}s")
    print("rounds:", len(rounds), "Maia", sum(r["maia_correct"] for r in rounds), "Qwen", sum(r["qwen_correct"] for r in rounds))


if __name__ == "__main__":
    main()
