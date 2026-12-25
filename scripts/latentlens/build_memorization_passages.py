"""Build the passage set for the memorization-scaling study (deterministic; no model is run here).

Design: 8 public-domain sources x 3 tiers, every passage >= 900 characters, scored on its first 160 tokens.
  famous    the most-quoted opening of the source (located by a fixed anchor string)
  deep      the first non-heading paragraph at or after the character midpoint of the source's body text, plus the
            following paragraphs until >= 900 characters (a fixed rule, so nothing is hand-picked)
  original  a new paragraph in the same register, written for this study on 2026-12-18, before any model was run on
            it (scripts/latentlens/passages/memorization/original/). It has never been published.
famous vs deep holds author, book and style fixed and varies how often the text is repeated on the web; deep vs original
varies whether the text can have been seen at all.

Texts are downloaded from Project Gutenberg (plain-text UTF-8 files) into data/latentlens/gutenberg/ (git-ignored);
the manifest records each file's URL and SHA-256. Normalization (identical for every tier): Gutenberg header/footer
removed, lines of a paragraph joined with single spaces, _italic_ markers removed, KJV verse numbers removed.

Run: .venv-latent/Scripts/python scripts/latentlens/build_memorization_passages.py
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "latentlens" / "gutenberg"
OUT = Path(__file__).resolve().parent / "passages" / "memorization"
MIN_CHARS = 900

SOURCES = [
    # slug, Gutenberg id, title, anchor of the famous passage
    ("pride_and_prejudice", 1342, "Jane Austen, Pride and Prejudice (1813)", "It is a truth universally acknowledged"),
    ("tale_of_two_cities", 98, "Charles Dickens, A Tale of Two Cities (1859)", "It was the best of times"),
    ("moby_dick", 2701, "Herman Melville, Moby-Dick (1851)", "Call me Ishmael."),
    ("alice", 11, "Lewis Carroll, Alice's Adventures in Wonderland (1865)", "Alice was beginning to get very tired"),
    ("sherlock_holmes", 1661, "Arthur Conan Doyle, The Adventures of Sherlock Holmes (1892)",
     "To Sherlock Holmes she is always"),
    ("kjv_genesis", 10, "King James Bible (1611), Genesis 1 / book midpoint", "In the beginning God created the heaven"),
    ("declaration", 1, "United States Declaration of Independence (1776)", "When in the Course of human events"),
    ("constitution", 5, "Constitution of the United States (1787)", "We the people of the United States"),
]

HEADING = re.compile(r"^(CHAPTER|BOOK|PART|ARTICLE|SECTION|STAVE|LETTER|THE\s+[A-Z]+\s+BOOK|[IVXLC]+\.?\s*$)", re.I)


def fetch(gid: int) -> tuple[str, str, str]:
    RAW.mkdir(parents=True, exist_ok=True)
    url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
    f = RAW / f"pg{gid}.txt"
    if not f.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
    raw = f.read_bytes()
    return raw.decode("utf-8-sig"), url, hashlib.sha256(raw).hexdigest()


def body(text: str) -> str:
    text = text.replace("\r\n", "\n")
    s = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    e = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    assert s and e, "Gutenberg markers not found"
    return text[s.end():e.start()]


def paragraphs(text: str, kjv: bool) -> list[str]:
    out = []
    for block in re.split(r"\n\s*\n", text):
        p = " ".join(line.strip() for line in block.strip().splitlines())
        p = re.sub(r"_(\S(?:[^_]*\S)?)_", r"\1", p)
        if kjv:
            p = re.sub(r"\b\d+:\d+\s+", "", p)
        p = re.sub(r"\s+", " ", p).strip()
        if p:
            out.append(p)
    return out


def is_heading(p: str) -> bool:
    """Structural lines only: illustration captions, and SHORT lines that are a heading keyword or all capitals.
    Content paragraphs that merely start with "Section ..." or are short dialogue lines are kept."""
    if p.startswith("[Illustration"):
        return True
    if len(p) >= 80:
        return False
    letters = [c for c in p if c.isalpha()]
    return bool(HEADING.match(p)) or bool(letters and all(c.isupper() for c in letters))


def accumulate(paras: list[str], start: int) -> str:
    chosen, i = [], start
    while sum(len(c) + 1 for c in chosen) < MIN_CHARS and i < len(paras):
        if not is_heading(paras[i]):
            chosen.append(paras[i])
        i += 1
    return "\n\n".join(chosen)


def main():
    manifest = {"design": __doc__.split("Texts are downloaded")[0].strip(), "min_chars": MIN_CHARS,
                "score_tokens": 160, "sources": []}
    for tier in ("famous", "deep"):
        (OUT / tier).mkdir(parents=True, exist_ok=True)
    for slug, gid, title, anchor in SOURCES:
        text, url, sha = fetch(gid)
        paras = paragraphs(body(text), kjv=(gid == 10))
        fi = next(i for i, p in enumerate(paras) if anchor in p)
        paras[fi] = paras[fi][paras[fi].index(anchor):]
        famous = accumulate(paras, fi)
        total = sum(len(p) for p in paras)
        acc, mid = 0, None
        for i, p in enumerate(paras):
            if acc >= total / 2 and not is_heading(p):
                mid = i
                break
            acc += len(p)
        deep = accumulate(paras, mid)
        assert len(famous) >= MIN_CHARS and len(deep) >= MIN_CHARS, slug
        (OUT / "famous" / f"{slug}.txt").write_text(famous + "\n", encoding="utf-8")
        (OUT / "deep" / f"{slug}.txt").write_text(deep + "\n", encoding="utf-8")
        orig = OUT / "original" / f"{slug}.txt"
        assert orig.exists(), f"missing original control {orig}"
        manifest["sources"].append({"slug": slug, "title": title, "gutenberg_id": gid, "url": url, "sha256": sha,
                                    "famous_anchor": anchor, "deep_paragraph_index": mid, "n_paragraphs": len(paras),
                                    "chars": {"famous": len(famous), "deep": len(deep),
                                              "original": len(orig.read_text(encoding="utf-8").strip())}})
        print(f"{slug:22s} famous {len(famous):5d} chars | deep {len(deep):5d} chars (paragraph {mid}/{len(paras)})")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("->", OUT / "manifest.json")


if __name__ == "__main__":
    main()
