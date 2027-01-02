"""Download random windows of the Blog Authorship Corpus and keep writers with 10 usable posts (see README.md)."""
import json, random, re, sys, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path.home() / "chess-limits-data" / "authors" / "posts.jsonl"
URL = ("https://datasets-server.huggingface.co/rows?dataset=tasksource%2Fblog_authorship_corpus&config=default"
       "&split=train&offset={}&length=100")
ROWS, WINDOWS, POSTS = 681_284, int(sys.argv[1]) if len(sys.argv) > 1 else 300, 10
COMMON = {"the", "and", "to", "of", "a", "i", "in", "it", "that", "is", "was", "for", "my", "you", "on", "with"}
rng = random.Random(20261229)


def get(offset):
    for wait in (2, 5, 15, 30):
        try:
            with urllib.request.urlopen(URL.format(offset), timeout=30) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception:  # rate limit or dropped connection
            time.sleep(wait)
    return []


def usable(text):
    words = re.findall(r"[a-z']+", text.lower())
    return len(text) >= 700 and len(words) > 100 and sum(w in COMMON for w in words) / len(words) > 0.2


offsets = [rng.randrange(0, ROWS - 100) for _ in range(WINDOWS)]
with ThreadPoolExecutor(4) as pool:
    windows = list(pool.map(get, offsets))
writers = defaultdict(dict)                      # writer -> date -> post (one post per date)
for rows in windows:
    for r in rows:
        text = " ".join(r["text"].split())
        if usable(text):
            writers[r["id"]].setdefault(r["date"], text)
n = 0
with open(OUT, "w", encoding="utf-8") as fh:
    for w in sorted(writers):
        if len(writers[w]) >= POSTS:
            n += 1
            for d in rng.sample(sorted(writers[w]), POSTS):
                fh.write(json.dumps({"writer": w, "text": writers[w][d][:3000]}) + "\n")
print(f"{sum(map(bool, windows))}/{WINDOWS} windows, {len(writers)} writers seen, {n} kept")
