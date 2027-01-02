"""Shared constants and helpers for the confirmatory study. See PREREGISTRATION.md."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

# Kept outside the repository (and outside OneDrive): it holds other people's usernames.
DATA = Path(os.environ.get("LIMITS_DATA", Path.home() / "chess-limits-data"))
SEED = 20261227
FIRST_PLY, END_PLY = 16, 160          # player's own moves at FIRST_PLY <= ply < END_PLY
PREFILTER_DEPTH, PREFILTER_CP = 8, 500
DEPTH, CHECK_DEPTH, ELIGIBLE_CP = 10, 12, 300
HASH_MB = 16
N_HONEST, N_FLAGGED = 500, 100
MIN_DAYS, GAMES_PER_DAY = 10, 2
ELO_OFFSETS = (0, 200, 400)

HDR = re.compile(r'^\[(\w+) "(.*)"\]', re.M)


def headers_of(pgn: str) -> dict:
    return dict(HDR.findall(pgn))


def eligible_headers(h: dict, rated_by_query: bool = False) -> bool:
    """Rated standard rapid/classical game between two rated humans in range, ended normally or on time.
    The export names tournament games after the tournament, so there the rated=true query is what guarantees it."""
    try:
        base, inc = (int(x) for x in h["TimeControl"].split("+"))
        elos = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return False
    return ((rated_by_query or h.get("Event", "").lower().startswith("rated"))
            and h.get("Variant", "Standard") == "Standard"
            and h.get("Termination") in ("Normal", "Time forfeit")
            and base + 40 * inc >= 480
            and all(1000 <= e < 2700 for e in elos)
            and "BOT" not in (h.get("WhiteTitle"), h.get("BlackTitle"))
            and h.get("White") != h.get("Black"))


def seed_for(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, (SEED, *parts))).encode()).digest()[:8], "big")


def read_jsonl(path: Path) -> list[dict]:
    """Records of a resumable JSONL file; a partial trailing line (from an interrupted run) is cut off."""
    if not path.exists():
        return []
    good, recs = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                break
            good.append(line if line.endswith("\n") else line + "\n")
    path.write_text("".join(good), encoding="utf-8")
    return recs


def player_files() -> list[dict]:
    """Selected players in selection order: flagged first (so validation data exists early), then honest."""
    log = read_jsonl(DATA / "fetch_log.jsonl")
    chosen = [r for r in log if r["qualified"]]
    chosen.sort(key=lambda r: (r["group"] != "flagged", r["order"]))
    return [json.loads((DATA / "players" / f"{r['pid']}.json").read_text(encoding="utf-8")) for r in chosen]


def own_positions(game: dict):
    """(ply, board before the move, played uci) for the player's scored plies in one game."""
    import chess
    board = chess.Board(game["start_fen"])
    mine = chess.WHITE if game["color"] == "white" else chess.BLACK
    for ply, uci in enumerate(game["moves_uci"]):
        if ply >= END_PLY:
            break
        if ply >= FIRST_PLY and board.turn == mine and board.legal_moves.count() >= 2:
            yield ply, board.copy(), uci
        board.push(chess.Move.from_uci(uci))
