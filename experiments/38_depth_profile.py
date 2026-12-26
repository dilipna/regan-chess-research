"""Stockfish values for every legal move at EVERY search depth 1..12 (the depth profile Regan's h term uses).

Same settings as experiments/29 (Stockfish 19, Threads 1, 64 MB hash, fresh hash per position, MultiPV = number of
legal moves, fixed depth 12), but the analysis is read iteration by iteration, so each position gets the value of every
legal move at depths 1, 2, ..., 12. With one thread and a fresh hash the search is deterministic, so the depth-12
values must equal those of experiments/29; every record stores whether they do (`matches_exp29`).

Used by experiments/39 to test whether "long thinks" mark positions whose difficulty only shows at depth: positions
where the truly best move looks bad to a shallow search.

    .venv/Scripts/python experiments/38_depth_profile.py --split test --workers 8
Resumable; touch data/interim/allmoves/test_depths.stop to stop cleanly.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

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
    by_depth: dict[int, dict[str, int]] = {}
    with _ENGINE.analysis(b, chess.engine.Limit(depth=config.SF_DEPTH), multipv=k, game=pid) as an:
        for info in an:
            if "pv" in info and "depth" in info and "score" in info:
                by_depth.setdefault(int(info["depth"]), {})[info["pv"][0].uci()] = int(
                    info["score"].pov(b.turn).score(mate_score=config.MATE_CP))
    complete = all(len(by_depth.get(d, {})) == k for d in range(1, config.SF_DEPTH + 1))
    return {"position_id": pid, "n_legal": k, "values_by_depth": {str(d): v for d, v in sorted(by_depth.items())},
            "complete": complete}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N positions only (smoke test; separate output file)")
    args = ap.parse_args()

    ref = {}
    for line in (OUT_DIR / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["complete"]:
            ref[r["position_id"]] = r["values_cp"]
    t = pd.read_parquet(config.INTERIM / "three_model" / f"targets_{args.split}.parquet")
    t = t[t["position_id"].isin(ref)].copy()
    t["ply"] = t["ply"].astype(int)
    t = t.sort_values(["source_game_id", "ply", "color"])
    if args.limit:
        t = t.head(args.limit)

    out = OUT_DIR / f"{args.split}_depths{'_smoke' if args.limit else ''}.jsonl"
    stop = OUT_DIR / f"{args.split}_depths.stop"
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
    print(f"{args.split}: {len(t)} positions, {len(done)} done, {len(jobs)} to go ({args.workers} workers)", flush=True)
    meta = {"generator": "experiments/38_depth_profile.py", "split": args.split, "engine": "Stockfish 19",
            "max_depth": config.SF_DEPTH, "threads": 1, "hash_mb": config.SF_HASH_MB, "multipv": "number of legal moves",
            "mate_cp": config.MATE_CP, "score_convention": "centipawns from the side to move; mate mapped to +/-MATE_CP"}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))

    t0, n, mism = time.time(), 0, 0
    with mp.Pool(args.workers, initializer=_init) as pool, open(out, "a", encoding="utf-8") as fh:
        for rec in pool.imap(_analyse, jobs, chunksize=1):
            rec["matches_exp29"] = rec["values_by_depth"].get(str(config.SF_DEPTH)) == ref[rec["position_id"]]
            mism += not rec["matches_exp29"]
            fh.write(json.dumps(rec) + "\n")
            n += 1
            if n % 200 == 0:
                fh.flush()
                rate = n / (time.time() - t0) * 3600
                print(f"  {len(done) + n}/{len(t)} | {rate:,.0f} pos/h | depth-12 mismatches {mism} | "
                      f"ETA {(len(jobs) - n) / rate:.1f} h", flush=True)
            if stop.exists():
                print("stop file found; stopping cleanly", flush=True)
                pool.terminate()
                break
    print(f"done: {n} positions in {time.time() - t0:.0f}s; depth-12 mismatches with experiments/29: {mism}", flush=True)


if __name__ == "__main__":
    main()
