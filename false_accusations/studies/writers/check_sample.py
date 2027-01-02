"""Facts about the drawn sample: sizes, token counts, dates, file hashes. Reads no detector score."""
import collections, hashlib, json
from pathlib import Path
from transformers import AutoTokenizer

T = Path.home() / "chess-limits-data" / "writers" / "texts"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
for f in sorted(T.glob("*.jsonl")):
    rows = [json.loads(x) for x in open(f, encoding="utf-8")]
    per = collections.Counter(r["writer"] for r in rows)
    n = [len(x) for x in tok([r["text"] for r in rows], add_special_tokens=False)["input_ids"]]
    subject = collections.Counter(r["subject"] for r in rows).most_common(4)
    print(f"{f.stem}: {len(per)} writers x {set(per.values())} = {len(rows):,} texts; under 128 tokens: {sum(x < 128 for x in n)};"
          f" median {sorted(n)[len(n) // 2]}; dates {min(r['date'] for r in rows)}..{max(r['date'] for r in rows)}; {subject}")
    print("   sha256", hashlib.sha256(f.read_bytes()).hexdigest())
