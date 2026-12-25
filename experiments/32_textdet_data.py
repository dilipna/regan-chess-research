"""Human and machine texts for the frequentist AI-text detector (Regan's chess model applied to tokens).

K. W. Regan (CSE 702 seminar, open question 5): "Can this model be extended to offer a simple frequentist alternative
to neural methods of ChatGPT (etc.) cheat detection, noting how the 'best next word' architecture relates to 'best next
move' in game play?"  This script assembles the texts the detector is calibrated and evaluated on.

Source: RAID (Dugan et al., ACL 2024; MIT licence), https://huggingface.co/datasets/liamdugan/raid, read through the
Hugging Face dataset-viewer API (only the converted part of the training split is queryable; it holds the domains
abstracts, books, news and poetry, each with about 1,770 human texts and generations by 11 models).
Only rows with attack = 'none' are used.

Design (fixed before any detector was run):
  * per domain, 800 human texts drawn at random (seed below) and split 50/50 by source text into
    CALIBRATION (human only; the detector and every baseline threshold are fitted on these) and TEST;
  * for every TEST source, two machine generations written from the same title/prompt (paired design, so topic cannot
    separate the classes), each drawn uniformly from the 34 (model, decoding, repetition-penalty) settings RAID has;
  * whitespace is collapsed to single spaces in every text (RAID's human arXiv abstracts keep hard line breaks that
    machine text lacks; a detector should not be able to win on that).
  Machine text is used only for evaluation; nothing is fitted on it.

Output: data/interim/textdet/docs.jsonl (one row per text) and data/interim/textdet/manifest.json
Run:    .venv/Scripts/python experiments/32_textdet_data.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402

OUT = config.INTERIM / "textdet"
CACHE = ROOT / "data" / "raw" / "raid_api"
API = "https://datasets-server.huggingface.co/filter?dataset=liamdugan/raid&config=raid&split=train"
DOMAINS = ["abstracts", "books", "news", "poetry"]
OPEN_MODELS = ["gpt2", "llama-chat", "mistral", "mistral-chat", "mpt", "mpt-chat"]
API_MODELS = ["gpt3", "chatgpt", "gpt4", "cohere", "cohere-chat"]
SETTINGS = ([(m, d, r) for m in OPEN_MODELS for d in ("greedy", "sampling") for r in ("no", "yes")]
            + [(m, d, "no") for m in API_MODELS for d in ("greedy", "sampling")])
N_HUMAN_PER_DOMAIN, AI_PER_TEST_SOURCE, MIN_WORDS, SEED = 800, 2, 50, 20261225


def fetch(where: str, offset: int = 0, length: int = 100) -> dict:
    url = f"{API}&where={urllib.parse.quote(where)}&offset={offset}&length={length}"
    f = CACHE / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                d = json.load(r)
            f.write_text(json.dumps(d), encoding="utf-8")
            return d
        except Exception as e:  # noqa: BLE001  (network: retry with backoff)
            err = e
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"dataset-viewer request failed after retries: {err}\n{url}")


def fetch_all(where: str) -> list[dict]:
    rows, off = [], 0
    while True:
        d = fetch(where, off)
        rows += [r["row"] for r in d["rows"]]
        off += len(d["rows"])
        if not d["rows"] or off >= d["num_rows_total"]:
            return rows


def clean(t: str) -> str:
    return " ".join((t or "").split())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    docs, test_sources = [], []
    for dom in DOMAINS:
        humans = [r for r in fetch_all(f"\"model\"='human' AND \"attack\"='none' AND \"domain\"='{dom}'")
                  if len(clean(r["generation"]).split()) >= MIN_WORDS]
        humans.sort(key=lambda r: r["source_id"])
        pick = rng.choice(len(humans), size=min(N_HUMAN_PER_DOMAIN, len(humans)), replace=False)
        for j, i in enumerate(pick):
            r = humans[i]
            split = "calib" if j < len(pick) // 2 else "test"
            docs.append({"doc_id": r["id"], "source_id": r["source_id"], "domain": dom, "split": split,
                         "label": 0, "model": "human", "decoding": None, "repetition_penalty": None,
                         "text": clean(r["generation"])})
            if split == "test":
                test_sources.append((r["source_id"], dom))
        print(f"{dom}: {len(humans)} human texts available, {len(pick)} drawn", flush=True)

    # two distinct generation settings per test source, then one API query per setting
    want: dict[tuple, list[str]] = {s: [] for s in SETTINGS}
    for sid, _ in test_sources:
        for k in rng.choice(len(SETTINGS), size=AI_PER_TEST_SOURCE, replace=False):
            want[SETTINGS[k]].append(sid)
    dom_of = dict(test_sources)
    n_missing = 0
    for (m, dec, rp), sids in want.items():
        got = {}
        for i in range(0, len(sids), 40):  # the API has no IN operator; OR chains of 40 ids stay under its limit
            ids = " OR ".join(f"\"source_id\"='{x}'" for x in sids[i:i + 40])
            where = (f"\"attack\"='none' AND \"model\"='{m}' AND \"decoding\"='{dec}' "
                     f"AND \"repetition_penalty\"='{rp}' AND ({ids})")
            for r in fetch_all(where):
                got.setdefault(r["source_id"], r)
        for sid in sids:
            r = got.get(sid)
            if r is None or len(clean(r["generation"]).split()) < MIN_WORDS:
                n_missing += 1
                continue
            docs.append({"doc_id": r["id"], "source_id": sid, "domain": dom_of[sid], "split": "test", "label": 1,
                         "model": m, "decoding": dec, "repetition_penalty": rp, "text": clean(r["generation"])})
        print(f"  {m:12s} {dec:8s} rp={rp}: {sum(s in got for s in sids)}/{len(sids)}", flush=True)

    with open(OUT / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    try:
        from huggingface_hub import HfApi  # optional: pin the dataset revision in the manifest
        rev = HfApi().dataset_info("liamdugan/raid").sha
    except Exception:  # noqa: BLE001
        rev = None
    counts = {}
    for d in docs:
        k = f"{d['split']}/{'human' if d['label'] == 0 else 'machine'}/{d['domain']}"
        counts[k] = counts.get(k, 0) + 1
    manifest = {"script": "experiments/32_textdet_data.py", "dataset": "liamdugan/raid", "revision": rev,
                "seed": SEED, "domains": DOMAINS, "settings": [list(s) for s in SETTINGS],
                "n_docs": len(docs), "machine_rows_missing_or_short": n_missing, "counts": dict(sorted(counts.items()))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1), f"\nmissing/short machine rows: {n_missing}", flush=True)


if __name__ == "__main__":
    main()
