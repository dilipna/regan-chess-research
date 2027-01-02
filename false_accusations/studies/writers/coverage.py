"""How often does the 95% interval for false flags after 10 texts contain the truth? Made-up scores, share 0.13."""
import sys
import numpy as np
from scipy.stats import norm
import analyze as A, measure as M
rng, key = np.random.default_rng(int(sys.argv[1])), ("combined", 10, 0.01)
truth = norm.sf(norm.ppf(0.99) / M.inflation(0.13, 10))
for _ in range(20):
    x = rng.normal(0, 0.13 ** 0.5, (1000, 1)) + rng.normal(0, 0.87 ** 0.5, (1000, 10))
    lo, hi = np.percentile([A.average(A.rates(*h, [10]) for h in A.redrawn_halves(x, rng, 4))[key] for _ in range(150)], [2.5, 97.5])
    print(int(lo <= truth <= hi), hi - lo)
