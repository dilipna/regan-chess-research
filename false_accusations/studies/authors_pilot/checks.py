"""Post hoc robustness of the pilot: duplicate openings, a few extreme writers, interval on the 10-post share."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
D = Path.home() / "chess-limits-data" / "authors"
d = np.load(D / "scores.npz"); ll, H, v = d["sums"].T
Z = ((ll + H) / np.sqrt(v)).reshape(-1, 10); w = d["writer"].reshape(-1, 10)
assert (w == w[:, :1]).all()
text = [json.loads(x)["text"] for x in open(D / "posts.jsonl", encoding="utf-8")]
dup = Counter(t[:150] for t in text); isdup = np.array([dup[t[:150]] > 1 for t in text]).reshape(-1, 10)
print("posts sharing their opening with another post:", int(isdup.sum()), "writers:", int(isdup.any(1).sum()))
def share(M):
    C = M - M.mean(); return ((C.sum(1)**2 - (C**2).sum(1)) / 90).mean() / (C**2).mean()
o = np.argsort(Z.mean(1)); n = len(o)
print("share: all %.3f | no duplicates %.3f | drop top 2%% %.3f | drop top and bottom 5%% %.3f" % (
    share(Z), share(Z[~isdup.any(1)]), share(Z[o[:-6]]), share(Z[o[13:-13]])))
def flag(M, rng, reps=40):
    out = []
    for _ in range(reps):
        p = rng.permutation(len(M)); a, b = M[p[:len(M)//2]].ravel(), M[p[len(M)//2:]]
        t = np.quantile((a - a.mean()) / a.std(), .99)
        out.append((((b - a.mean()) / a.std()).sum(1) / np.sqrt(10) > t).mean())
    return np.mean(out)
rng = np.random.default_rng(1)
b = [flag(Z[rng.integers(0, n, n)], rng) for _ in range(1000)]
print("10-post false flags %.3f, bootstrap 95%% %s; no duplicates %.3f" % (flag(Z, rng, 200), np.percentile(b, [2.5, 97.5]).round(3), flag(Z[~isdup.any(1)], rng, 200)))
