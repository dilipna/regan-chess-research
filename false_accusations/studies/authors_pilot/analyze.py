"""Measures 2 and 3 of README.md. Prints totals only."""
from pathlib import Path
import json
import numpy as np

d = np.load(Path.home() / "chess-limits-data" / "authors" / "scores.npz")
ll, H, var = d["sums"].T
z = (ll + H) / np.sqrt(var)
who, writer, count = np.unique(d["writer"], return_inverse=True, return_counts=True)
full = count == 10
Z = np.stack([z[writer == i] for i in np.flatnonzero(full)])        # writers x 10 posts
P, K = Z.shape
rng = np.random.default_rng(20261229)


def share(M):
    """Writer share of the variance of a post, from products of different posts by one writer."""
    C = M - M.mean()
    return float(((C.sum(1) ** 2 - (C ** 2).sum(1)) / (K * (K - 1))).mean() / (C ** 2).mean())


def flags(M, a, b, k, alpha=0.01):
    cal = M[a].ravel()
    m, s = cal.mean(), cal.std()
    t = np.quantile((cal - m) / s, 1 - alpha)
    return float((((M[b][:, :k] - m) / s).sum(1) / np.sqrt(k) > t).mean())


shuffle = lambda: rng.permutation(Z.ravel()).reshape(P, K)          # noqa: E731
boot = [share(Z[rng.integers(0, P, P)]) for _ in range(4000)]
null = [share(shuffle()) for _ in range(4000)]
out = {"writers": P, "posts": P * K, "z_mean": z.mean(), "z_sd": z.std(), "writer_share": share(Z),
       "ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "p_permutation": (1 + sum(n >= share(Z) for n in null)) / 4001}
for k in (1, 2, 5, 10):
    real, fake = [], []
    for _ in range(200):
        o = rng.permutation(P)
        M = np.take_along_axis(Z, rng.permuted(np.tile(np.arange(K), (P, 1)), axis=1), 1)
        real.append(flags(M, o[:P // 2], o[P // 2:], k))
        fake.append(flags(shuffle(), o[:P // 2], o[P // 2:], k))
    out[f"flagged_{k}_posts"] = {"real": np.mean(real), "shuffled": np.mean(fake)}
print(json.dumps(out, indent=1, default=float))
