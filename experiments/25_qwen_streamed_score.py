"""Score exported positions with the real Qwen3-8B-Base on a 4 GB laptop GPU (the held-out Qwen run).

Same pinned checkpoint, same frozen prompt (hash checked by every downstream reader), same candidate
continuations and the same quantity as services/analyzer/qwen/scorer.py and the planned Modal job
(deploy/modal_app.py::score). Only the schedule differs: services/analyzer/qwen/packed.py packs the prompt and all
legal-move continuations into one sequence with a block (tree) attention mask, and runs the model one decoder layer
at a time over a chunk of positions. Equivalence: tests/test_qwen_packed.py (float32, Qwen3-0.6B-Base) and
experiments/26_verify_packed_scorer.py (bf16, Qwen3-8B-Base against the earlier offloaded KV-cache run).

Output (same schema as analyzer/qwen/runner.py, read by experiments/15 and 14):
    data/interim/qwen/<condition>/<split>.jsonl   one record per position, appended chunk by chunk (resumable)
    data/interim/qwen/<condition>/<split>.runtime.json

Run (separate venv; never in the research .venv):
    .venv-qwen/Scripts/python experiments/25_qwen_streamed_score.py --split test
    .venv-qwen/Scripts/python experiments/25_qwen_streamed_score.py --split val
    .venv-qwen/Scripts/python experiments/25_qwen_streamed_score.py --split test --limit 64 --out <scratch.jsonl>   # benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import config  # noqa: E402
from analyzer.qwen.cache import cache_key  # noqa: E402
from analyzer.qwen.packed import StreamedPackedScorer  # noqa: E402
from analyzer.qwen.prompt import PROMPT_HASH, build_prompt, candidate_text, prompt_spec  # noqa: E402
from analyzer.qwen.runner import record_to_position  # noqa: E402
from analyzer.qwen.scorer import QWEN_MODEL_ID, QWEN_REVISION  # noqa: E402

SCRIPT = "experiments/25_qwen_streamed_score.py"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--condition", default="regan_aligned", choices=list(PROMPT_HASH))
    ap.add_argument("--chunk", type=int, default=128, help="positions per streamed pass over the 36 layers")
    ap.add_argument("--max-tokens", type=int, default=6144, help="packed tokens per GPU micro-batch")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-on-device", action="store_true",
                    help="hold the residual stream on the GPU between layers (little host RAM; use --chunk 64)")
    ap.add_argument("--precision", default="mixed", choices=["mixed", "bf16"],
                    help="mixed: bf16 weights/matmuls, float32 residual stream and logits (default; closest to float32, "
                         "see experiments/26); bf16: pure bf16 forward pass")
    args = ap.parse_args()

    src = config.INTERIM / "three_model" / f"positions_{args.split}.jsonl"
    out = Path(args.out) if args.out else config.INTERIM / "qwen" / args.condition / f"{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in src.read_text().splitlines()]
    if args.limit:
        recs = recs[: args.limit]
    done = set()
    if out.exists():                       # resume; drop a trailing partial line left by an interrupted write
        good = []
        for l in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(l)["position_id"])
                good.append(l)
            except json.JSONDecodeError:
                print("dropping an incomplete trailing record", flush=True)
        out.write_text("".join(g + "\n" for g in good), encoding="utf-8")
    stop_file = out.with_name(out.name + ".stop")       # create this file to stop cleanly after the current chunk
    todo = [r for r in recs if r["position_id"] not in done]
    print(f"{args.split}/{args.condition}: {len(todo)} positions to score ({len(done)} already done) -> {out}", flush=True)
    if not todo:
        return

    t0 = time.time()
    s = StreamedPackedScorer(QWEN_MODEL_ID, QWEN_REVISION, device=args.device, dtype="bfloat16",
                             max_tokens=args.max_tokens, fp32_residual=args.precision == "mixed")
    print(f"tokenizer + embeddings loaded in {time.time() - t0:.0f}s", flush=True)
    rt_path = out.with_name(out.stem + ".runtime.json")
    earlier = json.loads(rt_path.read_text()).get("sessions", []) if rt_path.exists() else []
    n_tokens_total, n_done, t_start = 0, 0, time.time()
    session_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0:c0 + args.chunk]
        items, meta = [], {}
        for r in chunk:
            pos = record_to_position(r)
            prompt, legal = build_prompt(pos, args.condition)
            items.append(s.pack(r["position_id"], prompt, {m: candidate_text(m) for m in legal}))
            meta[r["position_id"]] = (legal, cache_key(pos, legal, model_id=QWEN_MODEL_ID, revision=QWEN_REVISION,
                                                       dtype="bfloat16", condition=args.condition))
        tc = time.time()
        res = s.score(items, keep_on_device=args.keep_on_device)
        n_tok = sum(len(it) for it in items)
        n_tokens_total += n_tok
        with open(out, "a", encoding="utf-8") as fh:
            for r in chunk:
                pid = r["position_id"]
                legal, key = meta[pid]
                sc = res[pid]
                fh.write(json.dumps({"position_id": pid, "condition": args.condition, "model_id": QWEN_MODEL_ID,
                                     "revision": QWEN_REVISION, "dtype": "bfloat16",
                                     "prompt_hash": PROMPT_HASH[args.condition], "cache_key": key, "candidates": legal,
                                     "logprob": {m: sc[m]["logprob"] for m in legal},
                                     "n_tokens": {m: sc[m]["n_tokens"] for m in legal}}) + "\n")
        n_done += len(chunk)
        el = time.time() - t_start
        rate = n_done / el
        print(f"  {len(done) + n_done}/{len(recs)} positions | chunk {len(chunk)} pos, {n_tok} packed tokens in "
              f"{time.time() - tc:.0f}s | {rate * 3600:.0f} pos/h | io {s.io_seconds:.0f}s compute {s.compute_seconds:.0f}s"
              f" | ETA {(len(todo) - n_done) / rate / 3600:.1f} h", flush=True)
        rt = {"generator": SCRIPT, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "split": args.split, "condition": args.condition, "prompt": prompt_spec(args.condition),
              **s.runtime_info(), "positions_scored_this_run": n_done, "packed_tokens_this_run": n_tokens_total,
              "wall_seconds_this_run": round(el, 1), "io_seconds": round(s.io_seconds, 1),
              "compute_seconds": round(s.compute_seconds, 1), "chunk_positions": args.chunk,
              "residual_stream_held_on": "gpu" if args.keep_on_device else "cpu",
              "difference_from_planned_modal_run": "same checkpoint, prompt, candidates, dtype and quantity; packed tree "
              "attention + layer streaming on a local 4 GB GPU instead of prompt-KV-cache batching on one large GPU. "
              "bf16 rounding can differ slightly with batch composition and attention kernel.",
              "verification": "data/artifacts/qwen_packed_verification.json",
              "sessions": earlier + [{"started_utc": session_start, "positions": n_done, "packed_tokens": n_tokens_total,
                                      "wall_seconds": round(el, 1)}]}
        rt_path.write_text(json.dumps(rt, indent=1))
        if stop_file.exists():
            stop_file.unlink()
            print(f"stop file found: paused after {len(done) + n_done} positions (rerun to resume)", flush=True)
            return
    print(f"done: {n_done} positions in {(time.time() - t_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
