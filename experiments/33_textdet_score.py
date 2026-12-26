"""Per-token statistics of every text under a scoring language model (input to the frequentist detector).

For each text of experiments/32 and each predicted token t, with q_t the scoring model's next-token distribution
(computed in float32 from the model's final hidden state):
  lp      log q_t(x_t)                         (log-likelihood baselines)
  rank    number of tokens with q_t > q_t(x_t)  (0 = the model's best token; log-rank baselines)
  l1      log q_t of the best token
  gaps    l1 - log q_t of the K best tokens     (the "value losses" delta of Regan's model; float16)
  logtail log of the probability mass outside the K best tokens
  H, E2   -sum q log q and sum q (log q)^2      (Fast-DetectGPT's analytic mean and variance)
With a second ("performer") model p_t of the same tokenizer (the instruction-tuned sibling), also
  lp_perf log p_t(x_t)                          (Binoculars' perplexity term, as in the reference implementation)
  xent    -sum q log p                          (Binoculars' cross-perplexity: observer q weights performer log p)
  mux,E2x sum p log q, sum p (log q)^2          (Fast-DetectGPT with sampling model p and scoring model q)

Texts are cut to their first MAX_TOK tokens; an <|endoftext|> token is prepended so the first token is predicted.
Output: data/interim/textdet/scores/<tag>/part_###.npz (resumable; parts of PART docs, in docs.jsonl order)
Run:    .venv-latent/Scripts/python experiments/33_textdet_score.py --tag q06   (Qwen3-0.6B-Base + Qwen3-0.6B)
        .venv-latent/Scripts/python experiments/33_textdet_score.py --tag q17   (Qwen3-1.7B-Base)
        .venv-latent/Scripts/python experiments/33_textdet_score.py --tag q06i  (Qwen3-0.6B instruct alone)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
TD = ROOT / "data" / "interim" / "textdet"
CONFIGS = {  # tag: (scoring model, revision), (performer model, revision) or None
    "q06": (("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"), ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")),
    "q17": (("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"), None),
    # the instruction-tuned model as the only scorer: a scorer NOT trained to match human text (post hoc, see 34)
    "q06i": (("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"), None),
}
K, MAX_TOK, PART = 64, 512, 400
# (positions, vocabulary rows) per float32 logit block; the 1.7B model leaves little of a 4 GB GPU free, and
# overflowing into shared memory makes it ~8x slower
CHUNKS = {"q06": (128, 32768), "q17": (32, 8192), "q06i": (128, 32768)}
POS_CHUNK, VOCAB_CHUNK = CHUNKS["q06"]


def load(model_id: str, revision: str | None, device: str = "cuda"):
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM
    rev = revision or HfApi().model_info(model_id).sha
    m = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.bfloat16, device_map=device)
    m.eval()
    return m, rev


@torch.no_grad()
def logq_chunks(model, ids: torch.Tensor):
    """Yield (start, log-softmax rows in float32) for position chunks of one sequence."""
    h = model.model(input_ids=ids[None]).last_hidden_state[0]  # final-normed hidden states, bf16
    W = model.lm_head.weight
    for s in range(0, h.shape[0], POS_CHUNK):
        hc = h[s:s + POS_CHUNK].float()
        logits = torch.cat([hc @ W[v:v + VOCAB_CHUNK].float().T for v in range(0, W.shape[0], VOCAB_CHUNK)], dim=1)
        yield s, torch.log_softmax(logits, dim=-1)


@torch.no_grad()
def score_doc(ids: torch.Tensor, scorer, performer) -> dict:
    x, tgt = ids[:-1], ids[1:]
    out = {k: [] for k in ("lp", "rank", "l1", "gaps", "logtail", "H", "E2", "lp_perf", "xent", "mux", "E2x")}
    perf = performer and logq_chunks(performer, x)
    for s, lq in logq_chunks(scorer, x):
        t = tgt[s:s + lq.shape[0]]
        lp = lq.gather(1, t[:, None])[:, 0]
        q = lq.exp()
        top = lq.topk(K, dim=1).values
        out["lp"].append(lp)
        out["rank"].append((lq > lp[:, None]).sum(1))
        out["l1"].append(top[:, 0])
        out["gaps"].append((top[:, :1] - top).half())
        out["logtail"].append(torch.log1p(-top.exp().sum(1).clamp(max=1 - 1e-7)))
        out["H"].append(-(q * lq).sum(1))
        out["E2"].append((q * lq * lq).sum(1))
        if perf:
            _, lpp = next(perf)
            assert lpp.shape == lq.shape, "scorer and performer must share the vocabulary"
            p = lpp.exp()
            out["lp_perf"].append(lpp.gather(1, t[:, None])[:, 0])
            out["xent"].append(-(q * lpp).sum(1))
            out["mux"].append((p * lq).sum(1))
            out["E2x"].append((p * lq * lq).sum(1))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", choices=sorted(CONFIGS), default="q06")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N texts (smoke test)")
    a = ap.parse_args()
    global POS_CHUNK, VOCAB_CHUNK
    POS_CHUNK, VOCAB_CHUNK = CHUNKS[a.tag]
    torch.backends.cuda.matmul.allow_tf32 = False
    from transformers import AutoTokenizer
    docs = [json.loads(line) for line in open(TD / "docs.jsonl", encoding="utf-8")]
    if a.limit:
        docs = docs[:a.limit]
    (sid, srev), perf_cfg = CONFIGS[a.tag]
    out_dir = TD / "scores" / (a.tag + ("_smoke" if a.limit else ""))  # a smoke test never pollutes the real run
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(sid, revision=srev)
    bos = tok.convert_tokens_to_ids("<|endoftext|>")
    t0 = time.time()
    scorer, srev = load(sid, srev)
    performer, prev = load(*perf_cfg) if perf_cfg else (None, None)
    print(f"[{a.tag}] models loaded in {time.time() - t0:.0f}s; {len(docs)} texts", flush=True)
    meta = {"tag": a.tag, "scorer": sid, "scorer_revision": srev, "performer": perf_cfg and perf_cfg[0],
            "performer_revision": prev, "K": K, "max_tokens": MAX_TOK, "part_size": PART, "bos": "<|endoftext|>",
            "logits": "float32 from the bf16 final hidden state", "n_docs": len(docs)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    t0, n_tok = time.time(), 0
    for p0 in range(0, len(docs), PART):
        f = out_dir / f"part_{p0 // PART:03d}.npz"
        if f.exists():
            continue
        rows, lens = [], []
        for d in docs[p0:p0 + PART]:
            ids = [bos] + tok(d["text"], add_special_tokens=False)["input_ids"][:MAX_TOK]
            r = score_doc(torch.tensor(ids, device="cuda"), scorer, performer)
            rows.append(r)
            lens.append(len(ids) - 1)
        n_tok += sum(lens)
        arr = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez(f, doc_id=np.array([d["doc_id"] for d in docs[p0:p0 + PART]]), n_tok=np.array(lens), **arr)
        el = time.time() - t0
        print(f"[{a.tag}] {min(p0 + PART, len(docs))}/{len(docs)} texts | {n_tok / el:.0f} tok/s | "
              f"{el / 60:.1f} min", flush=True)
    print(f"[{a.tag}] done", flush=True)


if __name__ == "__main__":
    main()
