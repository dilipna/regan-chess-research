"""Memorization scaling study: verbatim recall vs model size, duplication tier and depth (Qwen3 base models).

For each model and each of the 24 passages (8 sources x famous / deep / original, scripts/latentlens/passages/
memorization/manifest.json), the first 160 tokens are scored with teacher forcing after the <|endoftext|> document
separator. At every depth k (0 = embeddings, k = after block k) the residual stream of every position is passed
through the model's own final RMSNorm and LM head ("intermediate diagnostic projection", logit lens) and the rank,
probability and top-1 identity of the TRUE next token are recorded. Only depth L is the model's actual prediction.

All passages advance through the model together, one decoder layer at a time (layer streaming), and the projection is
applied inside the layer hook, so no per-depth hidden states are stored: one read of the weights per model.

Output: results/latentlens/memorization/<model>.json
Run:    .venv-latent/Scripts/python scripts/latentlens/run_memorization_scaling.py [--models 0.6B,1.7B,4B,8B]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from latentlens.common import RESULTS, model_slug, provenance, seed_everything, write_json  # noqa: E402

PASSAGES = Path(__file__).resolve().parent / "passages" / "memorization"
N_TOKENS = 160
TIERS = ("famous", "deep", "original")
MODELS = {
    "0.6B": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    "1.7B": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    "4B": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
    "8B": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"),
}


def load_passages() -> list[dict]:
    man = json.loads((PASSAGES / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for s in man["sources"]:
        for tier in TIERS:
            out.append({"source": s["slug"], "tier": tier, "title": s["title"],
                        "text": (PASSAGES / tier / f"{s['slug']}.txt").read_text(encoding="utf-8").strip()})
    return out


def run_model(model_id: str, revision: str, passages: list[dict], device: str) -> dict:
    import torch
    from latentlens.adapter import make_adapter, make_batches
    from latentlens.recall import score_logits

    a = make_adapter(model_id, revision=revision, device=device, dtype="bfloat16", loader="stream",
                     local_files_only=True)
    a.load_model()
    L = a.get_layer_count()
    docs = []
    for p in passages:
        body = a.tokenize(p["text"])
        assert len(body) >= N_TOKENS, (p["source"], p["tier"], len(body))
        docs.append([a.doc_prefix_id] + body[:N_TOKENS])
    targets = [torch.tensor(d[1:]) for d in docs]
    # stats[doc][depth] = dict of per-position tensors
    stats: list[list[dict | None]] = [[None] * (L + 1) for _ in docs]

    def collect(site, layer, h, b):
        depth = 0 if site == "embed" else layer + 1
        for r, doc in enumerate(b.index):
            T = len(docs[doc])
            logits = a.project_to_logits(h[r, : T - 1])
            s = score_logits(logits, targets[doc].to(logits.device))
            stats[doc][depth] = {k: s[k].cpu() for k in ("rank", "logp_true", "top_id")}

    t0 = time.time()
    batches = make_batches(docs, 8, a.doc_prefix_id, skip_prefix=1)
    a.forward_hidden_states(batches, {i: {"resid_post"} for i in range(L)}, collect, embed_collector=collect)
    tok = a.tokenizer
    out_passages = []
    for p, doc, st in zip(passages, docs, stats):
        final = st[L]
        rank_by_depth = torch.stack([st[k]["rank"] for k in range(L + 1)])        # [L+1, T-1]
        top1 = rank_by_depth == 1
        # emergence depth of each finally-correct token: first depth from which it stays top-1 through depth L
        emerge = []
        for t in range(top1.shape[1]):
            if not top1[L, t]:
                emerge.append(None)
                continue
            k = L
            while k > 0 and top1[k - 1, t]:
                k -= 1
            emerge.append(k)
        out_passages.append({
            "source": p["source"], "tier": p["tier"], "title": p["title"], "n_scored": len(doc) - 1,
            "top1_recall": float(top1[L].float().mean()), "mean_logp_true": float(final["logp_true"].mean()),
            "final_rank": [int(x) for x in final["rank"]],
            "final_logp_true": [round(float(x), 4) for x in final["logp_true"]],
            "tokens": [tok.decode([i]) for i in doc[1:]],
            "final_top": [tok.decode([int(i)]) for i in final["top_id"]],
            "emergence_depth": emerge,
            "top1_rate_by_depth": [float(top1[k].float().mean()) for k in range(L + 1)],
            "mean_log10_rank_by_depth": [float(rank_by_depth[k].float().log10().mean()) for k in range(L + 1)],
            "rank_by_depth": rank_by_depth.tolist(),
        })
    runtime = time.time() - t0
    info = a.inspect_architecture()
    n_params = None
    try:
        from safetensors import safe_open
        n_params = 0
        for f in set(a.stream.weight_map.values()):
            with safe_open(str(f), framework="pt") as fh:
                for k in fh.keys():
                    n_params += int(torch.Size(fh.get_slice(k).get_shape()).numel())
    except Exception:
        pass
    a.cleanup()
    return {"schema": "latentlens.memorization/1", "model_id": model_id, "revision": revision, "n_layers": L,
            "architecture": info, "n_parameters": n_params, "dtype": "bfloat16", "loader": "stream",
            "n_tokens_scored_per_passage": N_TOKENS, "prefix": "<|endoftext|>",
            "diagnostic_projection": "final RMSNorm + LM head applied to the residual stream after each block",
            "passages": out_passages, "runtime_s": round(runtime, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="0.6B,1.7B,4B,8B")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    seed_everything(0)
    passages = load_passages()
    print(f"{len(passages)} passages ({N_TOKENS} scored tokens each)", flush=True)
    for key in args.models.split(","):
        model_id, rev = MODELS[key]
        t = time.time()
        res = run_model(model_id, rev, passages, args.device)
        res["provenance"] = provenance(script="scripts/latentlens/run_memorization_scaling.py")
        path = write_json(RESULTS / "memorization" / f"{model_slug(model_id)}.json", res, digits=5, compact=True)
        by_tier = {tier: sum(p["top1_recall"] for p in res["passages"] if p["tier"] == tier) / 8 for tier in TIERS}
        print(f"{key}: " + "  ".join(f"{k} {v:.3f}" for k, v in by_tier.items()) + f"  ({time.time() - t:.0f}s) -> {path}",
              flush=True)


if __name__ == "__main__":
    main()
