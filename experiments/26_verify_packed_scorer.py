"""Record how closely the packed, layer-streamed scorer reproduces reference computations.

All checks use the 7 MoveLens demo positions and the frozen primary prompt.
  A  float32 exactness. Qwen3-0.6B-Base: packed streamed scorer vs QwenScorer.score_naive (one independent full forward
     pass per prompt+candidate sequence). Establishes that packing + streaming compute the same quantity.
  B  agreement with the earlier 8B run. Qwen3-8B-Base, pure-bf16 packed scorer on the GPU vs experiments/23 (KV-cache
     scorer with accelerate CPU/disk offload, CPU bf16 matmuls).
  C  float32 ground truth for the real model. Qwen3-8B-Base through the packed scorer in float32 (exact by A); every
     reduced-precision run is compared with it:
       pure bf16 on the GPU (packed), pure bf16 on the CPU (experiments/23), and bf16 mixed precision on the GPU
       (bf16 weights and matmuls under autocast, float32 residual stream and logits) -- the mode used for the
       held-out run (experiments/25).

Raw per-move scores of every run are cached in data/interim/qwen_verify/ so that re-running only computes what is
missing. Output: data/artifacts/qwen_packed_verification.json
Run: .venv-qwen/Scripts/python experiments/26_verify_packed_scorer.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402
from analyzer.qwen.packed import StreamedPackedScorer  # noqa: E402
from analyzer.qwen.prompt import PROMPT_HASH, build_prompt, candidate_text  # noqa: E402
from analyzer.qwen.runner import record_to_position  # noqa: E402
from analyzer.qwen.scorer import PINNED_REVISIONS, QWEN_MODEL_ID, QWEN_REVISION, QwenScorer, normalize  # noqa: E402

SCRIPT = "experiments/26_verify_packed_scorer.py"
CACHE = config.INTERIM / "qwen_verify"
SMALL = "Qwen/Qwen3-0.6B-Base"


def demo_positions() -> list[dict]:
    ids = json.loads((config.ARTIFACTS / "movelens_demo.json").read_text())["pool"]
    want, found = set(ids), {}
    for split in ("test", "val", "train"):
        for line in (config.INTERIM / "three_model" / f"positions_{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["position_id"] in want:
                found[r["position_id"]] = r
    return [found[i] for i in ids]


def compare(a: dict[str, float], b: dict[str, float]) -> dict:
    """a, b: {move: summed logprob} over the same legal moves; b is the reference."""
    pa, pb = normalize(a), normalize(b)
    moves = sorted(a)
    d_lp = [abs(a[m] - b[m]) for m in moves]
    top_a, top_b = max(pa, key=pa.get), max(pb, key=pb.get)
    ra = {m: r for r, m in enumerate(sorted(moves, key=lambda m: -a[m]))}
    rb = {m: r for r, m in enumerate(sorted(moves, key=lambda m: -b[m]))}
    n = len(moves)
    rho = 1 - 6 * sum((ra[m] - rb[m]) ** 2 for m in moves) / (n * (n * n - 1)) if n > 1 else 1.0
    # probability-weighted error: the moves that carry the probability mass
    w_err = sum(pb[m] * abs(a[m] - b[m]) for m in moves)
    return {"n_moves": n, "max_abs_logprob_diff": max(d_lp), "mean_abs_logprob_diff": sum(d_lp) / n,
            "prob_weighted_abs_logprob_diff": w_err, "max_abs_prob_diff": max(abs(pa[m] - pb[m]) for m in moves),
            "total_variation": 0.5 * sum(abs(pa[m] - pb[m]) for m in moves),
            "top1_agree": top_a == top_b, "top1": [top_a, top_b], "spearman": rho}


def summarize(rows: list[dict]) -> dict:
    k = len(rows)
    return {"positions": k, "max_abs_logprob_diff": max(r["max_abs_logprob_diff"] for r in rows),
            "mean_abs_logprob_diff": sum(r["mean_abs_logprob_diff"] for r in rows) / k,
            "mean_prob_weighted_abs_logprob_diff": sum(r["prob_weighted_abs_logprob_diff"] for r in rows) / k,
            "mean_total_variation": sum(r["total_variation"] for r in rows) / k,
            "max_total_variation": max(r["total_variation"] for r in rows),
            "top1_agreement": sum(r["top1_agree"] for r in rows) / k,
            "min_spearman": min(r["spearman"] for r in rows)}


def cached(name: str, fn) -> dict[str, dict[str, float]]:
    """{position_id: {move: logprob}}, computed once and stored."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    t = time.time()
    out = fn()
    f.write_text(json.dumps(out))
    print(f"  computed {name} in {time.time() - t:.0f}s", flush=True)
    return out


def main():
    import torch
    t0 = time.time()
    recs = demo_positions()
    prompts = {}
    for r in recs:
        prompt, legal = build_prompt(record_to_position(r))
        prompts[r["position_id"]] = (prompt, {m: candidate_text(m) for m in legal})
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def packed(model, rev, dtype, fp32_residual=False, max_tokens=6144):
        def run():
            s = StreamedPackedScorer(model, rev, device=dev, dtype=dtype, fp32_residual=fp32_residual,
                                     max_tokens=max_tokens)
            got = s.score([s.pack(pid, p, c) for pid, (p, c) in prompts.items()])
            del s
            torch.cuda.empty_cache()
            return {pid: {m: v["logprob"] for m, v in got[pid].items()} for pid in got}
        return run

    def naive_small():
        ref = QwenScorer(SMALL, dtype="float32", device=dev, candidate_batch=16)
        out = {pid: {m: v["logprob"] for m, v in ref.score_naive(p, c).items()} for pid, (p, c) in prompts.items()}
        del ref
        torch.cuda.empty_cache()
        return out

    a_packed = cached("small_fp32_packed", packed(SMALL, PINNED_REVISIONS[SMALL], "float32", max_tokens=4096))
    a_naive = cached("small_fp32_naive", naive_small)
    b_bf16 = cached("8b_bf16_packed", packed(QWEN_MODEL_ID, QWEN_REVISION, "bfloat16"))
    c_fp32 = cached("8b_fp32_packed", packed(QWEN_MODEL_ID, QWEN_REVISION, "float32", max_tokens=3072))
    d_mixed = cached("8b_bf16_fp32residual_packed", packed(QWEN_MODEL_ID, QWEN_REVISION, "bfloat16", fp32_residual=True))
    prev = {}
    for line in (config.INTERIM / "qwen_local_demo" / "scores.jsonl").read_text().splitlines():
        q = json.loads(line)
        assert q["prompt_hash"] == PROMPT_HASH["regan_aligned"] and q["model_id"] == QWEN_MODEL_ID
        prev[q["position_id"]] = q["logprob"]

    def rows(run, ref):
        return [{"position_id": pid, **compare(run[pid], ref[pid])} for pid in prompts]

    checks = {
        "A_fp32_packed_vs_full_sequence_0.6B": rows(a_packed, a_naive),
        "B_bf16_gpu_packed_vs_bf16_cpu_offload_8B": rows(b_bf16, prev),
        "C1_bf16_gpu_packed_vs_fp32_8B": rows(b_bf16, c_fp32),
        "C2_bf16_cpu_offload_vs_fp32_8B": rows(prev, c_fp32),
        "C3_mixed_precision_gpu_packed_vs_fp32_8B": rows(d_mixed, c_fp32),
    }
    for k, v in checks.items():
        s = summarize(v)
        print(f"{k:45s} mean|d| {s['mean_abs_logprob_diff']:.4f}  p-weighted {s['mean_prob_weighted_abs_logprob_diff']:.4f}"
              f"  maxTV {s['max_total_variation']:.4f}  top1 {s['top1_agreement']:.2f}  minRho {s['min_spearman']:.4f}")
    out = {"generator": SCRIPT, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "runner": "services/analyzer/qwen/packed.py", "device": dev,
           "positions": [r["position_id"] for r in recs],
           "descriptions": {
               "A_fp32_packed_vs_full_sequence_0.6B": f"{SMALL}, float32: packed streamed scorer vs QwenScorer.score_naive",
               "B_bf16_gpu_packed_vs_bf16_cpu_offload_8B": "pure-bf16 packed scorer (GPU) vs experiments/23 (KV-cache "
                                                           "scorer, accelerate CPU/disk offload, CPU bf16 matmuls)",
               "C1_bf16_gpu_packed_vs_fp32_8B": "pure-bf16 packed scorer (GPU) vs float32 packed scorer (exact by A)",
               "C2_bf16_cpu_offload_vs_fp32_8B": "experiments/23 (pure bf16, CPU) vs float32 packed scorer",
               "C3_mixed_precision_gpu_packed_vs_fp32_8B": "bf16 weights + bf16 autocast matmuls with float32 residual "
                                                           "stream and logits (held-out run mode) vs float32"},
           "checks": {k: {"summary": summarize(v), "per_position": v} for k, v in checks.items()},
           "runtime_s": round(time.time() - t0, 1)}
    (config.ARTIFACTS / "qwen_packed_verification.json").write_text(json.dumps(out, indent=1))
    print("->", config.ARTIFACTS / "qwen_packed_verification.json")


if __name__ == "__main__":
    main()
