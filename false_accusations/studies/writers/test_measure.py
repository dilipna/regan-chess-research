"""Made-up scores with a known writer share."""
import numpy as np
from scipy.stats import norm

import measure as M


def fake(rng, writers, k, rho, skew=False):
    x = rng.normal(0, np.sqrt(rho), (writers, 1)) + rng.normal(0, np.sqrt(1 - rho), (writers, k))
    return np.exp(x) if skew else x


def test_share_is_recovered_whatever_the_scale():
    rng = np.random.default_rng(1)
    for rho in (0.0, 0.13, 0.4):
        x = fake(rng, 4000, 10, rho, skew=True)
        assert abs(M.writer_share(M.normal_scores(x, x)) - rho) < 0.02


def test_single_text_flags_alpha_and_combining_inflates_as_predicted():
    rng = np.random.default_rng(2)
    r = M.split_rates(fake(rng, 6000, 10, 0.13), 10, 0.01, rng, 10)
    assert abs(r["single text"] - 0.01) < 0.003
    assert abs(r["combined"] - norm.sf(2.3263 / np.sqrt(1 + 9 * 0.13))) < 0.008
    assert abs(r["predicted"] - r["combined"]) < 0.008


def test_both_corrections_restore_alpha():
    rng = np.random.default_rng(3)
    r = M.split_rates(fake(rng, 6000, 10, 0.13), 10, 0.01, rng, 20)
    assert abs(r["corrected by share"] - 0.01) < 0.004 and abs(r["corrected by writers"] - 0.01) < 0.004


def test_sequential_promise_breaks_with_offsets_and_holds_when_modelled():
    rng = np.random.default_rng(4)
    x = fake(rng, 4000, 200, 0.13)
    crossed = lambda rho: (M.sequential(x, rho).max(1) >= np.log(20)).mean()     # noqa: E731
    assert (M.sequential(fake(rng, 4000, 200, 0.0), 0.0).max(1) >= np.log(20)).mean() < 0.05
    assert crossed(0.0) > 0.10 and crossed(0.13) < 0.05


def test_no_writer_effect_does_not_give_small_p_values():
    # 100 test writers give 0, 1 or 2 flags, so ties push p up; at 1,000 writers p is uniform (null_check.py)
    rng = np.random.default_rng(5)
    p = np.array([M.permutation_p(fake(rng, 200, 10, 0.0), 10, 0.01, rng, 39, 2) for _ in range(150)])
    assert (p <= 0.05).mean() < 0.11 and p.mean() > 0.45


def test_identical_scores_do_not_break_the_ranking():
    z = M.normal_scores(np.zeros((5, 4)), np.array([[0.0, 1.0, -1.0]]))
    assert abs(z[0, 0]) < 0.1 and z[0, 1] > 1.5 and z[0, 2] < -1.5
