"""Why does a score move when a text is batched differently? Fast-DetectGPT on RAID texts at three precisions."""
import numpy as np, torch
from transformers import AutoModelForCausalLM
import check, score as S

cutter = S.Cutter()
rows = check.raid(100)
texts = [" ".join(d["text"].split()[:40 + 17 * (k % 6)]) for k, (_, d) in enumerate(rows[:24])]
out = {}
for name, dtype in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
    d = S.LanguageModels.__new__(S.LanguageModels)
    m = AutoModelForCausalLM.from_pretrained(S.BASE[0], revision=S.BASE[1], dtype=dtype, device_map="cuda").eval()
    d.cutter, d.models = cutter, [m, m]
    out[name] = [S.run(d, cutter, texts)[0][:, 0], np.concatenate([S.run(d, cutter, [t])[0][:, 0] for t in texts])]
    del d, m
    torch.cuda.empty_cache()
sd, true = out["float32"][0].std(), out["float32"][1]
for name, (together, alone) in out.items():
    print(f"{name:9s} batched against alone: median {np.median(abs(together - alone)) / sd:.5f}, largest {abs(together - alone).max() / sd:.5f} sd"
          f" | against float32: median {np.median(abs(together - true)) / sd:.5f}, largest {abs(together - true).max() / sd:.5f} sd")
