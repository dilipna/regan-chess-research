"""How many writers does the study need? Simulated normal scores only; no real text. Used to choose sizes in PLAN.md.

A post scores u + e with var(u) = rho, var(e) = 1 - rho. k posts are combined as sum / sqrt(k), so an honest writer's
combined score has variance 1 + (k - 1) rho. The threshold is the 99% point of single posts of the calibration half."""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(0)
Z = norm.ppf(0.99)
print("false flags implied by rho at a 1% threshold:")
for rho in (0.02, 0.05, 0.10, 0.13, 0.20):
    print(f"  rho {rho:.2f}:", {k: f"{100 * norm.sf(Z / np.sqrt(1 + (k - 1) * rho)):.1f}%" for k in (1, 5, 10, 20, 50)})
print("share of 400 simulated studies whose 95% interval for (combined share, 20 posts) lies above 1%, and its width:")
for writers in (300, 600, 1000):
    for rho in (0.02, 0.05, 0.13):
        n, k = writers // 2, 20
        wins, widths = 0, []
        for _ in range(400):
            u = rng.normal(0, np.sqrt(rho), writers)
            x = u[:, None] + rng.normal(0, np.sqrt(1 - rho), (writers, k))
            m, s = x[:n].mean(), x[:n].std()
            t = np.quantile((x[:n] - m) / s, 0.99)
            p = (((x[n:] - m) / s).sum(1) / np.sqrt(k) > t).mean()
            b = rng.binomial(n, p, 500) / n
            lo, hi = np.percentile(b, [2.5, 97.5])
            wins += lo > 0.01
            widths.append(hi - lo)
        print(f"  {writers} writers, rho {rho:.2f}: {wins / 400:.2f}  width {100 * np.mean(widths):.1f} points")
