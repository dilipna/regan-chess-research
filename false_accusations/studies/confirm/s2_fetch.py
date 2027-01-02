"""Download candidates' June-July 2026 games, keep those with >= 10 days of >= 2 eligible games, draw 20 games.
Resumable. One request at a time; waits when the server asks."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import http.client
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import zstandard

from common import (DATA, GAMES_PER_DAY, MIN_DAYS, N_FLAGGED, N_HONEST, config, eligible_headers, headers_of,
                    read_jsonl, seed_for)
from analyzer.chesscore.pgn import parse_pgn_text

UA = "research-script (repeat-play statistics)"
MAX_GAMES = 200


def ms(y, m, d):
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp() * 1000)


SINCE, UNTIL = ms(2026, 6, 1), ms(2026, 8, 2)


def fetch(username: str) -> str | None:
    q = urllib.parse.urlencode({"since": SINCE, "until": UNTIL, "rated": "true", "perfType": "rapid,classical",
                                "max": MAX_GAMES, "clocks": "true", "moves": "true", "tags": "true"})
    url = f"https://lichess.org/api/games/user/{urllib.parse.quote(username)}?{q}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/x-chess-pgn", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            wait = 65 if e.code == 429 else 20 * (attempt + 1)
            print(f"  HTTP {e.code}; waiting {wait}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
            print(f"  {type(e).__name__}; waiting {30 * (attempt + 1)}s", flush=True)
            time.sleep(30 * (attempt + 1))
    raise SystemExit("game export keeps failing; rerun to resume")


STATUS_BATCH, STATUS_GAP = 300, 60.0  # the service allows anonymous callers few lookups


class Statuses:
    """Account status (flagged / closed / ok), looked up only as the walk through the frame reaches a player."""

    def __init__(self, names: list[str]):
        self.names, self.last, self.gap = names, 0.0, STATUS_GAP
        self.path = DATA / "status.json"
        self.known = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def get(self, i: int) -> str:
        if self.names[i] not in self.known:
            start = i - i % STATUS_BATCH
            self._lookup(self.names[start:start + STATUS_BATCH])
        return self.known[self.names[i]]

    def _lookup(self, chunk: list[str]):
        for attempt in range(8):
            time.sleep(max(0.0, self.last + self.gap - time.time()))
            self.last = time.time()
            try:
                req = urllib.request.Request("https://lichess.org/api/users", data=",".join(chunk).encode(),
                                             headers={"Content-Type": "text/plain", "User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    users = {u["id"]: u for u in json.load(r)}
                break
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError,
                    ValueError) as e:
                self.gap = min(self.gap * 1.5, 600.0)
                print(f"  status lookup refused ({e}); waiting {120 * (attempt + 1)}s", flush=True)
                time.sleep(120 * (attempt + 1))
        else:
            raise SystemExit("status lookups keep failing; rerun later to resume")
        for n in chunk:
            u = users.get(n.lower())
            self.known[n] = ("closed" if u is None or u.get("disabled")
                             else "flagged" if u.get("tosViolation") else "ok")
        self.path.write_text(json.dumps(self.known), encoding="utf-8")


def select(username: str, pgn: str, pid: str, excluded: set[str]):
    """-> (stats, sampled games or None)."""
    by_day: dict[str, list] = collections.defaultdict(list)
    texts = [t for t in re.split(r"\n(?=\[Event )", pgn) if t.startswith("[Event ")]
    n_ok = 0
    for t in texts:
        h = headers_of(t)
        gid = "li_" + (h.get("GameId") or h.get("Site", "").rsplit("/", 1)[-1])
        if not eligible_headers(h, rated_by_query=True) or gid in excluded or t.count("%clk") < 17:
            continue
        side = "white" if h["White"].lower() == username.lower() else "black" if h["Black"].lower() == username.lower() else None
        if side:
            by_day[h["UTCDate"]].append((h["UTCTime"], gid, side, h, t))
            n_ok += 1
    days = sorted(d for d, g in by_day.items() if len(g) >= GAMES_PER_DAY)
    stats = {"n_fetched": len(texts), "n_eligible": n_ok, "n_days": len(days)}
    if len(days) < MIN_DAYS:
        return stats, None
    rng = random.Random(seed_for("games", pid))
    games = []
    for day in sorted(rng.sample(days, MIN_DAYS)):
        for utc, gid, side, h, t in sorted(rng.sample(sorted(by_day[day], key=lambda x: x[:2]), GAMES_PER_DAY),
                                           key=lambda x: x[:2]):
            recs = parse_pgn_text(t, max_games=1)
            if not recs:
                return stats, None  # an unreadable game: skip the player rather than redraw
            r = recs[0]
            diff = h.get("WhiteRatingDiff" if side == "white" else "BlackRatingDiff")
            games.append({"gid": gid, "date": day, "time": utc, "color": side, "white_elo": r.white_elo,
                          "black_elo": r.black_elo, "time_control": r.time_control, "termination": r.termination,
                          "rating_diff": int(diff) if diff else None, "start_fen": r.start_fen,
                          "moves_uci": r.moves_uci, "clocks": r.clocks})
    return stats, games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--honest", type=int, default=N_HONEST)
    ap.add_argument("--flagged", type=int, default=N_FLAGGED)
    args = ap.parse_args()
    frame = json.loads((DATA / "frame.json").read_text(encoding="utf-8"))
    excluded = {json.loads(l)["game_id"]
                for l in (config.INTERIM / "games.jsonl").read_text(encoding="utf-8").splitlines()}
    (DATA / "players").mkdir(exist_ok=True)
    (DATA / "pgn").mkdir(exist_ok=True)
    log_path = DATA / "fetch_log.jsonl"
    log = read_jsonl(log_path)
    done = {r["pid"] for r in log}
    have = collections.Counter(r["group"] for r in log if r["qualified"])
    want = {"honest": args.honest, "flagged": args.flagged}
    print(f"resuming with {dict(have)}; excluded benchmark games: {len(excluded)}", flush=True)
    t0, n = time.time(), 0
    statuses = Statuses(frame["players"])
    with open(log_path, "a", encoding="utf-8") as fh:
        for order, name in enumerate(frame["players"]):
            if all(have[g] >= want[g] for g in want):
                break
            status = statuses.get(order)
            if status == "closed":
                continue
            group = "flagged" if status == "flagged" else "honest"
            pid = hashlib.sha256(f"{frame['salt']}|{name.lower()}".encode()).hexdigest()[:12]
            if have[group] >= want[group] or pid in done:
                continue
            pgn = fetch(name)
            stats, games = select(name, pgn or "", pid, excluded)
            if games:
                (DATA / "pgn" / f"{pid}.pgn.zst").write_bytes(zstandard.ZstdCompressor(level=9).compress(pgn.encode()))
                (DATA / "players" / f"{pid}.json").write_text(
                    json.dumps({"pid": pid, "group": group, "games": games}), encoding="utf-8")
                have[group] += 1
            fh.write(json.dumps({"pid": pid, "order": order, "group": group, "qualified": bool(games), **stats}) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0:
                print(f"  candidates {n} this run | qualified honest {have['honest']}/{want['honest']}, "
                      f"flagged {have['flagged']}/{want['flagged']} | {(time.time() - t0) / 60:.0f} min", flush=True)
            time.sleep(1.0)
    print("done:", dict(have))


if __name__ == "__main__":
    main()
