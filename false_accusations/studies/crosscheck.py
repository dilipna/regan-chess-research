"""The tool against the study's own, separately written code: same made-up scores, same halves, so same answers."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE / "writers")]
import measure  # noqa: E402
from honestflag.core import Groups, _rates, person_share  # noqa: E402

SAME = {"one item": "single text", "any item": "any text", "combined": "combined",
        "corrected by share": "corrected by share", "corrected by people": "corrected by writers"}
rng, compared = np.random.default_rng(12), 0
for share in (0.0, 0.05, 0.15, 0.4):
    for digits in (1, 12):                                   # 1 digit: many tied scores
        for _ in range(10):
            x = (rng.normal(0, share ** .5, (400, 1)) + rng.normal(0, (1 - share) ** .5, (400, 10))).round(digits)
            values, rank = np.unique(x, return_inverse=True)
            rank, ten = rank.reshape(x.shape), np.full(200, 10)
            assert abs(person_share(x.ravel(), np.repeat(np.arange(400), 10))
                       - measure.writer_share(measure.normal_scores(x, x))) < 1e-9
            for alpha in (.01, .05):
                mine = _rates(Groups(rank[:200].ravel(), ten), Groups(rank[200:].ravel(), ten), (1, 2, 5, 10), alpha,
                              len(values))
                for k in (1, 2, 5, 10):
                    study = measure.rules(x[:200], x[200:], k, alpha)
                    for a, b in SAME.items():
                        assert abs(mine[a, k] - study[b].mean()) < 1e-12, (share, digits, alpha, k, a)
                        compared += 1
print(f"{compared:,} shares of flagged people compared, all identical")
