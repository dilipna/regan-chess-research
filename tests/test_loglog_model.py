"""Move-choice link functions (experiments/30): normalization, Regan's defining identity, and parameter recovery.

The recovery tests are the important ones: on synthetic decisions drawn from a known link, maximum likelihood must
recover the parameters and must prefer the true link, so the held-out comparison is able to tell the links apart.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e30", ROOT / "experiments" / "30_loglog_vs_softmax.py")
e30 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e30)


def synthetic_deltas(n, rng, k_lo=8, k_hi=40):
    """Positions with a best move (delta 0), sometimes a tie, and alternatives with spread-out losses."""
    K = k_hi
    D = np.full((n, K), np.nan)
    for r in range(n):
        k = rng.integers(k_lo, k_hi + 1)
        d = np.sort(rng.gamma(0.7, 0.8, size=k))
        d -= d[0]
        if rng.random() < 0.15:
            d[1] = 0.0
        D[r, :k] = d
    return D


def sample(D, s, c, link, rng):
    p = np.exp(e30.logprobs(D, s, c, link))
    p = np.nan_to_num(p)
    return np.array([rng.choice(D.shape[1], p=row / row.sum()) for row in p])


@pytest.mark.parametrize("link", ["softmax", "loglog"])
def test_probabilities_normalize(link):
    D = synthetic_deltas(200, np.random.default_rng(0))
    p = np.exp(e30.logprobs(D, 0.3, 0.8, link))
    assert np.allclose(np.nansum(np.where(np.isnan(D), 0, p), axis=1), 1.0, atol=1e-9)
    assert np.all(p[np.isnan(D)] == 0)


def test_loglog_satisfies_reganss_identity():
    # log(1/p_i) / log(1/p_1) = exp((delta_i / s) ** c)
    D = synthetic_deltas(50, np.random.default_rng(1))
    s, c = 0.25, 0.9
    lp = e30.logprobs(D, s, c, "loglog")
    mask = ~np.isnan(D)
    best = np.nanargmin(D, axis=1)
    ratio = lp / lp[np.arange(len(D)), best][:, None]
    x = np.minimum((np.nan_to_num(D) / s) ** c, e30.X_CLIP)
    ok = mask & (x < 20)                                 # beyond that p_i underflows to 0 by design
    assert np.allclose(ratio[ok], np.exp(x[ok]), rtol=1e-8)


def test_ties_get_equal_probability():
    D = np.array([[0.0, 0.0, 0.4, 1.2, np.nan]])
    for link in ("softmax", "loglog"):
        p = np.exp(e30.logprobs(D, 0.3, 1.0, link))[0]
        assert p[0] == pytest.approx(p[1]) and p[0] > p[2] > p[3]


@pytest.mark.parametrize("true_link,other", [("loglog", "softmax"), ("softmax", "loglog")])
def test_mle_recovers_parameters_and_prefers_true_link(true_link, other):
    rng = np.random.default_rng(7)
    D = synthetic_deltas(2500, rng, k_hi=30)
    s_true, c_true = 0.35, 0.8
    j = sample(D, s_true, c_true, true_link, rng)
    fit = e30.fit_mle(D, j, true_link, power=True)
    assert fit["s"] == pytest.approx(s_true, rel=0.15) and fit["c"] == pytest.approx(c_true, rel=0.15)
    wrong = e30.fit_mle(D, j, other, power=True)
    assert fit["train_nll"] < wrong["train_nll"]
