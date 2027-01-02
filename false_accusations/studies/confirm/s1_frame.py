"""Sampling frame: players with >= 5 eligible games in the local dump, in one seeded random order."""
from __future__ import annotations

import collections
import io
import json
import random
import time

import zstandard

from common import DATA, SEED, config, eligible_headers, headers_of

SRC = config.RAW / "lichess_2026-08_head.pgn.zst"


def scan() -> collections.Counter:
    count, buf = collections.Counter(), ""
    with open(SRC, "rb") as fh:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8", errors="replace")
        try:
            while True:
                chunk = text.read(1 << 22)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split("\n\n[Event ")
                buf = parts[-1]
                for p in parts[:-1]:
                    h = headers_of((p if p.startswith("[Event") else "[Event " + p).split("\n\n", 1)[0])
                    if eligible_headers(h):
                        count[h["White"]] += 1
                        count[h["Black"]] += 1
        except zstandard.ZstdError:
            pass  # the local file is a truncated download
    return count


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / "frame.json"
    if out.exists():
        print("frame exists")
        return
    count = scan()
    names = sorted(n for n, k in count.items() if k >= 5)
    random.Random(SEED).shuffle(names)
    print(f"players: {len(count):,}; with >= 5 eligible games: {len(names):,}", flush=True)
    out.write_text(json.dumps({"seed": SEED, "source": SRC.name, "players": names,
                               "salt": random.SystemRandom().getrandbits(64),
                               "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")


if __name__ == "__main__":
    main()
