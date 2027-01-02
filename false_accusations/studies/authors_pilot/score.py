"""Fast-DetectGPT analytic score of the first 128 tokens of every post (Qwen3-0.6B-Base; see README.md)."""
import json, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DIR = Path.home() / "chess-limits-data" / "authors"
MODEL, REV, L, BATCH, POS = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", 128, 8, 128
posts = [json.loads(x) for x in open(DIR / "posts.jsonl", encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda").eval()
bos = tok.convert_tokens_to_ids("<|endoftext|>")
ids = [tok(p["text"], add_special_tokens=False)["input_ids"][:L] for p in posts]
keep = [i for i, x in enumerate(ids) if len(x) == L]
print(f"{len(keep)}/{len(posts)} posts have {L} tokens", flush=True)
x = torch.tensor([[bos] + ids[i] for i in keep])
out, t0 = np.zeros((len(keep), 3)), time.time()     # sums of log-likelihood, entropy, variance
with torch.no_grad():
    W = model.lm_head.weight.float()
    for s in range(0, len(keep), BATCH):
        b = x[s:s + BATCH].cuda()
        h = model.model(input_ids=b[:, :-1]).last_hidden_state.flatten(0, 1).float()
        t, rows = b[:, 1:].flatten(), []
        for a in range(0, len(h), POS):
            lq = torch.log_softmax(h[a:a + POS] @ W.T, -1)
            q = lq.exp()
            H = -(q * lq).sum(1)
            rows.append(torch.stack([lq.gather(1, t[a:a + POS, None])[:, 0], H, (q * lq * lq).sum(1) - H * H], 1))
        if s % 400 == 0:
            print(s, f"{time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
        out[s:s + BATCH] = torch.cat(rows).view(len(b), L, 3).sum(1).cpu().numpy()
np.savez(DIR / "scores.npz", writer=np.array([posts[i]["writer"] for i in keep]), sums=out)
print(f"done in {time.time() - t0:.0f} s")
