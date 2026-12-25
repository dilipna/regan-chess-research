"""Stockfish values for EVERY legal move of the benchmark positions (needed to fit move-choice models).

The main pipeline stores MultiPV 5, so moves outside the top five have no value. Regan's model and the softmax
baseline need a utility for every legal move, so this pass re-analyses positions with MultiPV = number of legal moves,
at the same settings as the main pipeline: Stockfish 19, fixed depth 12, Threads 1, 64 MB hash, fresh hash per position
(each position is its own `game`), so results are reproducible and independent of worker scheduling.

Positions are processed as whole source games: a seeded random sample of training games (for fitting) and test games in
Lichess-id order (random), so a partial run is a random subset of whole games. Resumable; touch `<out>.stop` to stop.

    .venv/Scripts/python experiments/29_all_move_values.py --split train --games 120 --workers 10
    .venv/Scripts/python experiments/29_all_move_values.py --split test --workers 10
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

SEED = 20261224
OUT_DIR = config.INTERIM / "allmoves"
_ENGINE = None


def _init():
    global _ENGINE
    import chess.engine
    _ENGINE = chess.engine.SimpleEngine.popen_uci(config.STOCKFISH_PATH)
    _ENGINE.configure({"Threads": 1, "Hash": config.SF_HASH_MB})


def _analyse(job):
    import chess
    import chess.engine
    pid, fen = job
    b = chess.Board(fen)
    k = b.legal_moves.count()
    infos = _ENGINE.analyse(b, chess.engine.Limit(depth=config.SF_DEPTH), multipv=k, game=pid)
    vals = {i["pv"][0].uci(): int(i["score"].pov(b.turn).score(mate_score=config.MATE_CP)) for i in infos if i.get("pv")}
    depth = min(int(i.get("depth", 0)) for i in infos)
    return {"position_id": pid, "n_legal": k, "values_cp": vals, "min_depth": depth,
            "complete": len(vals) == k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--games", type=int, default=0, help="seeded random sample of source games (0 = all, in id order)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t = pd.read_parquet(config.INTERIM / "three_model" / f"targets_{args.split}.parquet")
    games = sorted(t["source_game_id"].unique())
    if args.games:
        rng = np.random.default_rng(SEED)
        games = sorted(rng.choice(games, size=min(args.games, len(games)), replace=False).tolist())
    t = t[t["source_game_id"].isin(games)].copy()
    t["ply"] = t["ply"].astype(int)
    t = t.sort_values(["source_game_id", "ply", "color"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.split}.jsonl"
    stop = out.with_suffix(".stop")
    done = set()
    if out.exists():
        good = []
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["position_id"])
                good.append(line)
            except (json.JSONDecodeError, KeyError):
                break                                    # drop a partial trailing line
        out.write_text("".join(g + "\n" for g in good), encoding="utf-8")
    jobs = [(r.position_id, r.fen) for r in t.itertuples() if r.position_id not in done]
    print(f"{args.split}: {len(games)} games, {len(t)} positions, {len(done)} done, {len(jobs)} to go "
          f"({args.workers} workers)", flush=True)

    meta = {"generator": "experiments/29_all_move_values.py", "split": args.split, "seed": SEED,
            "games_sampled": args.games or "all", "source_games": games, "n_positions": int(len(t)),
            "engine": "Stockfish 19", "depth": config.SF_DEPTH, "threads": 1, "hash_mb": config.SF_HASH_MB,
            "multipv": "number of legal moves", "mate_cp": config.MATE_CP,
            "score_convention": "centipawns from the side to move; mate mapped to +/-MATE_CP"}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))

    t0 = time.time()
    n = 0
    with mp.Pool(args.workers, initializer=_init) as pool, open(out, "a", encoding="utf-8") as fh:
        for rec in pool.imap(_analyse, jobs, chunksize=1):
            fh.write(json.dumps(rec) + "\n")
            n += 1
            if n % 200 == 0:
                fh.flush()
                rate = n / (time.time() - t0) * 3600
                print(f"  {len(done) + n}/{len(t)} | {rate:,.0f} pos/h | ETA {(len(jobs) - n) / rate:.1f} h", flush=True)
            if stop.exists():
                print("stop file found; stopping cleanly", flush=True)
                pool.terminate()
                break
    print(f"done: {n} positions in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
