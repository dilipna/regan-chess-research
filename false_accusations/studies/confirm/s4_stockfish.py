"""Stockfish values of every legal move (depth 10), or the fixed 5% check subset at depth 12 (--check).
Resumable; create <data>/stop to stop cleanly."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time

from common import (CHECK_DEPTH, DATA, DEPTH, ELIGIBLE_CP, HASH_MB, PREFILTER_CP, PREFILTER_DEPTH, config,
                    own_positions, player_files, read_jsonl)

_ENGINE = None


def _init():
    global _ENGINE
    import chess.engine
    _ENGINE = chess.engine.SimpleEngine.popen_uci(config.STOCKFISH_PATH)
    _ENGINE.configure({"Threads": 1, "Hash": HASH_MB})


def _values(board, depth, key):
    import chess.engine
    infos = _ENGINE.analyse(board, chess.engine.Limit(depth=depth), multipv=board.legal_moves.count(), game=key)
    return {i["pv"][0].uci(): int(i["score"].pov(board.turn).score(mate_score=config.MATE_CP))
            for i in infos if i.get("pv")}


def _analyse(job):
    import chess
    import chess.engine
    pid, fen, depth, prefilter = job
    board = chess.Board(fen)
    pre = None
    if prefilter:
        info = _ENGINE.analyse(board, chess.engine.Limit(depth=PREFILTER_DEPTH), game=(pid, PREFILTER_DEPTH))
        pre = int(info["score"].pov(board.turn).score(mate_score=config.MATE_CP))
        if abs(pre) > PREFILTER_CP:
            return {"id": pid, "pre": pre, "cp": None}
    vals = _values(board, depth, (pid, depth))
    return {"id": pid, "pre": pre, "cp": vals, "complete": len(vals) == board.legal_moves.count()}


def keep_awake_and_quiet():
    """Windows: do not sleep while this process runs; run it and its engines below normal priority."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetThreadExecutionState(0x80000000 | 0x00000001)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x00004000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N players (smoke test)")
    args = ap.parse_args()
    keep_awake_and_quiet()

    fens: dict[str, str] = {}
    players = player_files()
    for p in players[:args.limit] if args.limit else players:
        for g in p["games"]:
            for ply, board, _ in own_positions(g):
                fens.setdefault(f"{g['gid']}|{ply}", board.fen())

    if args.check:
        main_run = read_jsonl(DATA / "sf.jsonl")
        picked = [r["id"] for r in main_run
                  if r["cp"] and abs(max(r["cp"].values())) <= ELIGIBLE_CP
                  and int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 20 == 0 and r["id"] in fens]
        out, ids, depth, prefilter = DATA / "sf_check.jsonl", picked, CHECK_DEPTH, False
    else:
        out, ids, depth, prefilter = DATA / "sf.jsonl", list(fens), DEPTH, True

    done = {r["id"] for r in read_jsonl(out)}
    jobs = [(i, fens[i], depth, prefilter) for i in ids if i not in done]
    print(f"depth {depth}: {len(ids):,} positions, {len(done):,} done, {len(jobs):,} to go, "
          f"{args.workers} workers", flush=True)
    stop = DATA / "stop"
    t0, n = time.time(), 0
    with mp.Pool(args.workers, initializer=_init) as pool, open(out, "a", encoding="utf-8") as fh:
        for rec in pool.imap(_analyse, jobs, chunksize=4):
            fh.write(json.dumps(rec) + "\n")
            n += 1
            if n % 2000 == 0:
                fh.flush()
                rate = n / (time.time() - t0) * 3600
                print(f"  {len(done) + n:,}/{len(ids):,} | {rate:,.0f}/h | ETA {(len(jobs) - n) / rate:.1f} h", flush=True)
            if stop.exists():
                print("stop file found", flush=True)
                pool.terminate()
                break
    print(f"done: {n:,} positions in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
