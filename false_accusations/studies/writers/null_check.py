"""p-values of the main test when there is no writer effect, at the study's real size (1,000 writers)."""
import sys
import numpy as np
import measure as M
rng = np.random.default_rng(int(sys.argv[1]))
print(*[M.permutation_p(rng.normal(size=(1000, 10)), 10, 0.01, rng, 39, 5) for _ in range(40)])
