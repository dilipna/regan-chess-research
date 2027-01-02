"""Human abstracts and AI versions of the same abstracts (PLAN.md, "Power against AI text"). Reads no detector score.
Writes ~/chess-limits-data/writers/texts/pairs.jsonl: set, pair, ai (0 or 1), text."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import random
from pathlib import Path

from build import DATA, MIN_CHARS, OUT, RAW, SEED, squeeze

PER_SET = 500
RAID = Path(__file__).resolve().parents[3] / "data" / "interim" / "textdet" / "docs.jsonl"


def hat(generator: str):
    """HAT-Bench: the original (v0) and the fully revised version (v8) of one abstract."""
    csv.field_size_limit(10 ** 9)
    got = collections.defaultdict(dict)
    with open(RAW / f"hat_abstracts_{generator}.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["version"] in ("v0", "v8"):
                got[r["essay_id"]][r["version"]] = squeeze(r["text_clean"])
    return {k: (v["v0"], v["v8"]) for k, v in got.items() if len(v) == 2}


def raid():
    """RAID abstracts of the earlier study's test split: two machine texts for the title of each human one."""
    docs = [d for d in map(json.loads, open(RAID, encoding="utf-8")) if d["split"] == "test" and d["domain"] == "abstracts"]
    human = {d["source_id"]: d["text"] for d in docs if d["label"] == 0}
    return {d["doc_id"]: (human[d["source_id"]], d["text"]) for d in docs if d["label"] == 1}


def main() -> None:
    used = {json.loads(x)["text"][:150] for x in open(OUT / "abstracts.jsonl", encoding="utf-8")}
    rows = []
    for name, pairs in [(f"hat {g}", hat(g)) for g in ("gpt-5.4", "gemini-2.5-flash", "qwen3-8b")] + [("raid", raid())]:
        good = sorted(k for k, v in pairs.items() if min(map(len, v)) >= MIN_CHARS and v[0][:150] not in used)
        for k in random.Random(f"{SEED}/{name}").sample(good, min(PER_SET, len(good))):
            code = hashlib.sha256(f"{name}/{k}".encode()).hexdigest()[:12]
            rows += [{"set": name, "pair": code, "ai": i, "text": t} for i, t in enumerate(pairs[k])]
        print(f"{name}: {len(pairs)} pairs, {len(good)} usable")
    with open(OUT / "pairs.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(len(rows), "texts, sha256", hashlib.sha256((OUT / "pairs.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
