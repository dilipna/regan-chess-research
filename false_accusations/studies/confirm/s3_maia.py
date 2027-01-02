"""Maia-3 79M move probabilities for every candidate position, at the player's rating and +200 / +400. Resumable.

Same input construction as services/analyzer/maia/model.py (current position plus up to 7 earlier ones,
side-to-move and opponent rating); the encoding is done once and reused for the three ratings."""
from __future__ import annotations

import argparse
import base64
import json
import time
from collections import deque
from pathlib import Path

import chess
import numpy as np
import torch

from common import DATA, ELO_OFFSETS, FIRST_PLY, END_PLY, player_files, read_jsonl
from analyzer.maia.model import MaiaModel

REVISION = "a107d6ceb7b298cb04ae1da4edffe2939858b894"
HF_REF = Path.home() / ".cache" / "huggingface" / "hub" / "models--UofTCSSLab--Maia3-79M" / "refs" / "main"
BATCH = 256


def encode(m: MaiaModel, game: dict):
    """One entry per scored ply of this player: tokens, legal mask, legal moves, vocabulary indices, ratings."""
    board = chess.Board(game["start_fen"])
    mine = chess.WHITE if game["color"] == "white" else chess.BLACK
    history = deque(maxlen=m.cfg.history)
    history.append(m._tok(board))
    self_elo, opp_elo = ((game["white_elo"], game["black_elo"]) if mine == chess.WHITE
                         else (game["black_elo"], game["white_elo"]))
    out = []
    for ply, uci in enumerate(game["moves_uci"]):
        if ply >= END_PLY:
            break
        if ply >= FIRST_PLY and board.turn == mine and board.legal_moves.count() >= 2:
            legal = [mv.uci() for mv in board.legal_moves]
            idx = [m.move_index[u if mine == chess.WHITE else m._mirror(u)] for u in legal]
            out.append((ply, m._encode(history), m._mask(board, m.move_index), legal, idx, self_elo, opp_elo))
        board.push(chess.Move.from_uci(uci))
        history.append(m._tok(board))
    return out


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.astype("<f4").tobytes()).decode()


@torch.no_grad()
def score(m: MaiaModel, jobs: list) -> list[dict]:
    rows = [{"ply": j[0], "moves": " ".join(j[3])} for j in jobs]
    for s in range(0, len(jobs), BATCH):
        chunk = jobs[s:s + BATCH]
        tokens = torch.stack([j[1] for j in chunk])
        mask = torch.stack([j[2] for j in chunk]).bool()
        for off in ELO_OFFSETS:
            logits = m._forward(tokens, [j[5] + off for j in chunk], [j[6] for j in chunk])
            probs = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1).numpy()
            for k, j in enumerate(chunk):
                rows[s + k][f"p{off}"] = b64(probs[k, j[4]])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N players (smoke test)")
    args = ap.parse_args()
    out = DATA / "maia.jsonl"
    done = {r["key"] for r in read_jsonl(out)}
    players = player_files()
    if args.limit:
        players = players[:args.limit]
    m = MaiaModel("maia3-79m")
    m.cfg.use_amp = False  # full precision: results do not depend on how positions are batched
    rev = HF_REF.read_text().strip() if HF_REF.exists() else None
    assert rev == REVISION, f"Maia-3 79M revision {rev} != pinned {REVISION}"
    print(f"players {len(players)}; player-games done {len(done)}; device {m.device}", flush=True)
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as fh:
        for i, p in enumerate(players, 1):
            games = [(f"{p['pid']}|{g['gid']}", g) for g in p["games"]]
            games = [(k, g) for k, g in games if k not in done]
            enc = [(k, encode(m, g)) for k, g in games]
            rows = score(m, [j for _, jobs in enc for j in jobs])
            at = 0
            for key, jobs in enc:
                fh.write(json.dumps({"key": key, "positions": rows[at:at + len(jobs)]}) + "\n")
                at += len(jobs)
            fh.flush()
            n += len(rows)
            if i % 25 == 0:
                print(f"  players {i}/{len(players)} | positions {n:,} | {n / (time.time() - t0):.0f}/s", flush=True)
    print(f"done: {n:,} positions in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
