"""Choose writers and texts for the text study (PLAN.md, "Texts"). Reads no detector score.

    python build.py count      eligible writers per source, nothing written
    python build.py write      draws the sample into ~/chess-limits-data/writers/texts/<source>.jsonl
"""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path.home() / "chess-limits-data"
RAW, OUT = DATA / "writers" / "raw", DATA / "writers" / "texts"
CUTOFF = "2022-11-01"                # ChatGPT was released on 30 November 2022
WRITERS, SEED = 1000, "writers-2026-12-30"
TEXTS = {"blogs": 20, "answers": 20, "abstracts": 10, "reviews": 200}
MIN_CHARS, MIN_WORDS, KEEP_CHARS = 700, 110, 3000
COMMON = {"the", "and", "to", "of", "a", "i", "in", "it", "that", "is", "was", "for", "my", "you", "on", "with", "we"}
MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def usable(text: str) -> bool:
    if len(text) < MIN_CHARS:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    return len(words) >= MIN_WORDS and sum(w in COMMON for w in words) / len(words) > 0.2


def squeeze(text: str) -> str:
    return " ".join((text or "").split())


def blogs():
    pilot = {json.loads(x)["writer"] for x in open(DATA / "authors" / "posts.jsonl", encoding="utf-8")}
    for f in sorted(RAW.glob("blog_*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(20_000, columns=["id", "date", "text", "topic"]):
            for r in b.to_pylist():
                d, m, y = (r["date"].split(",") + ["", ""])[:3]   # "05,September,2003"
                if r["id"] not in pilot and m[:3] in MONTHS and d.isdigit():   # the pilot's writers are never reused
                    yield str(r["id"]), f"{y}-{MONTHS[m[:3]]:02d}-{int(d):02d}", squeeze(r["text"]), r["topic"]


def rfc_date(s: str) -> str:                                    # "Fri, 01 May 2009 01:52:14 GMT"
    d, m, y = s.split()[1:4]
    return f"{y}-{MONTHS[m]:02d}-{int(d):02d}"


def abstracts():
    """Abstracts of papers with one author, whose every version is older than the cutoff."""
    for f in sorted(RAW.glob("arxiv_*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(20_000, columns=["authors_parsed", "versions", "abstract", "categories"]):
            for r in b.to_pylist():
                a, v = r["authors_parsed"], r["versions"]
                a = json.loads(a) if isinstance(a, str) else a
                if len(a) != 1 or len(re.sub(r"[^A-Za-z]", "", a[0][1].split(" ")[0])) < 3:
                    continue                                    # one author, first name written out
                v = json.loads(v) if isinstance(v, str) else v
                if rfc_date(v[-1]["created"]) < CUTOFF:
                    yield "|".join(a[0][:3]), rfc_date(v[0]["created"]), squeeze(r["abstract"]), re.split(r"[ .]", r["categories"])[0]


def strip_html(s: str) -> str:
    s = re.sub(r"(?is)<(pre|blockquote)\b.*?</\1>", " ", s)     # code and quotations are not the writer's prose
    return squeeze(html.unescape(re.sub(r"(?s)<[^>]+>", " ", s)))


def answers():
    """Stack Exchange answers never edited after the cutoff."""
    for f in sorted(RAW.glob("se_*.parquet")):
        site = re.sub(r"^se_|\d*$", "", f.stem)
        for b in pq.ParquetFile(f).iter_batches(500, columns=["Answers"]):
            for r in b.to_pylist():
                for a in r["Answers"] or []:
                    day, edit, who = str(a["CreationDate"])[:10], a.get("LastEditDate"), a.get("OwnerUserId")
                    if who in (None, "", "None", "-1") or day >= CUTOFF or (edit and str(edit)[:10] >= CUTOFF
                                                                             and str(edit) != "None"):
                        continue
                    if len(a["Body"]) >= MIN_CHARS:
                        yield f"{site}:{who}", day, strip_html(a["Body"]), site


def reviews():
    """IMDb62: 62 writers with about 1,000 reviews each (Seroussi et al.); no dates, the review number stands in."""
    for r in pq.read_table(RAW / "imdb62.parquet", columns=["reviewId", "userId", "content"]).to_pylist():
        yield str(r["userId"]), str(r["reviewId"]), squeeze(r["content"]), "film"


SOURCES = {"blogs": blogs, "abstracts": abstracts, "answers": answers, "reviews": reviews}


def main(mode: str, names: list[str]):
    for name in names:
        kept, openings, seen = defaultdict(dict), Counter(), 0
        for who, day, text, subject in SOURCES[name]():
            seen += 1
            if usable(text):
                openings[text[:150]] += 1
                kept[who].setdefault(day, (text[:KEEP_CHARS], subject))    # one text per writer and day
        for who in kept:                                        # openings used twice are reposts or boilerplate
            kept[who] = {d: t for d, t in kept[who].items() if openings[t[0][:150]] == 1}
        sizes = [len(v) for v in kept.values()]
        print(f"{name}: {seen:,} texts read, {sum(sizes):,} usable, writers with at least "
              + ", ".join(f"{k}: {sum(s >= k for s in sizes):,}" for k in (10, 20, 50, 200)), flush=True)
        if mode != "write":
            continue
        need = TEXTS[name]
        rng = random.Random(f"{SEED}/{name}")
        pool = sorted(w for w, v in kept.items() if len(v) >= need)
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for w in rng.sample(pool, min(WRITERS, len(pool))):
                code = hashlib.sha256(f"{SEED}/{w}".encode()).hexdigest()[:12]
                for d in sorted(rng.sample(sorted(kept[w]), need)):
                    fh.write(json.dumps({"writer": code, "date": d, "subject": kept[w][d][1], "text": kept[w][d][0]}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(SOURCES))
