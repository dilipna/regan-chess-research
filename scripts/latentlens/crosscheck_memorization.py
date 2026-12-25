"""Cross-implementation check of the memorization runs on the largest model.

The memorization study uses latentlens/streaming.py (one decoder layer at a time, logit lens in hooks). This script
re-scores the famous-tier passages with an independent implementation, services/analyzer/qwen/packed.py (packed
scorer, verified against Hugging Face full forward passes to 7.5e-5 nats in float32), run in mixed precision, and
compares the per-token log-probabilities of the true tokens.

Output: results/latentlens/memorization/crosscheck_<model>.json
Run:    .venv-qwen/Scripts/python scripts/latentlens/crosscheck_memorization.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services"))
from analyzer.qwen.packed import StreamedPackedScorer  # noqa: E402

MODEL, REV, SLUG = "Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", "qwen3-8b"


def main():
    res_dir = ROOT / "results" / "latentlens" / "memorization"
    R = json.loads((res_dir / f"{SLUG}.json").read_text(encoding="utf-8"))
    s = StreamedPackedScorer(MODEL, REV, device="cuda", dtype="bfloat16", fp32_residual=True)
    ref = {p["source"]: p for p in R["passages"] if p["tier"] == "famous"}
    got = s.score([s.pack(src, "<|endoftext|>", {"passage": "".join(p["tokens"])}) for src, p in ref.items()])
    rows = []
    for src, p in ref.items():
        a, b = got[src]["passage"]["token_logprobs"], p["final_logp_true"]
        assert len(a) == len(b), (src, len(a), len(b))
        d = [abs(x - y) for x, y in zip(a, b)]
        rows.append({"source": src, "n_tokens": len(a), "mean_logp_independent": sum(a) / len(a),
                     "mean_logp_study": sum(b) / len(b), "mean_abs_diff": sum(d) / len(d), "max_abs_diff": max(d)})
        print(f"{src:22s} mean logp {rows[-1]['mean_logp_independent']:.3f} vs {rows[-1]['mean_logp_study']:.3f}"
              f"  mean|d| {rows[-1]['mean_abs_diff']:.3f}", flush=True)
    out = {"generator": "scripts/latentlens/crosscheck_memorization.py", "model_id": MODEL, "revision": REV,
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "study_implementation": "latentlens/streaming.py, bf16", "independent_implementation":
           "services/analyzer/qwen/packed.py, bf16 weights + float32 residual", "passages": rows,
           "mean_abs_diff_overall": sum(r["mean_abs_diff"] for r in rows) / len(rows)}
    (res_dir / f"crosscheck_{SLUG}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
