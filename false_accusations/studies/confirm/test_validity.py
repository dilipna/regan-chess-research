"""The sequential tests on synthetic players whose behaviour is known."""
import itertools

import numpy as np
import pytest

import stats as S
import validity as V


def positions(rng, N, K=25):
    legal = np.zeros((N, K), bool)
    for i, m in enumerate(rng.integers(2, K + 1, N)):
        legal[i, :m] = True
    p = rng.gamma(0.4, size=(N, K)) * legal + 1e-12 * legal
    p /= p.sum(1, keepdims=True)
    W = np.clip(rng.beta(3, 3, (N, 1)) - np.abs(rng.normal(0, 0.25, (N, K))), 0, 1) * legal
    return p, W, legal


def draw(rng, p):
    return (np.cumsum(p, 1) < rng.random(len(p))[:, None] * p.sum(1, keepdims=True)).sum(1)


def players(rng, P=400, games=10, moves=30, su=1.5, sg=0.5):
    N = P * games * moves
    p, W, legal = positions(rng, N)
    player, game = np.repeat(np.arange(P), games * moves), np.repeat(np.arange(P * games), moves)
    lam = rng.normal(0, su, P)[player] + rng.normal(0, sg, P * games)[game]
    q = p * np.exp(lam[:, None] * W) * legal
    return p, W, legal, draw(rng, q / q.sum(1, keepdims=True)), game, player


def likelihoods(p, W, legal, J, shift):
    return V.loglik(p, W, J, V.log_normaliser(p, W, legal, V.GRID + shift), V.GRID + shift)


def test_without_offsets_the_marginal_is_the_plain_likelihood():
    rng = np.random.default_rng(0)
    p, W, legal, J, game, player = players(rng, P=3, games=2, moves=5)
    got = V.log_marginals(likelihoods(p, W, legal, J, 0.0), game, player, np.zeros((3, 2)))
    n = np.arange(len(J))
    assert got == pytest.approx(V.per_player_cumsum(np.log(p[n, J] / p.sum(1)), player), abs=1e-4)


def test_the_marginal_matches_brute_force():
    rng = np.random.default_rng(1)
    grid = np.arange(-2, 3) * 1.0
    ll = np.log(rng.random((6, 5)))
    game, player = np.repeat([0, 1], 3), np.zeros(6, int)
    got = V.log_marginals(ll, game, player, np.array([[1.0, 0.7]]), grid)
    prior, kernel = V.offset_weights(1.0, grid), V.game_kernel(0.7, grid)
    for t in range(6):
        total = 0.0
        for a, b1, b2 in itertools.product(range(5), repeat=3):
            w = prior[a] * kernel[b1, a] * np.exp(ll[:min(t + 1, 3), b1].sum())
            w *= kernel[b2, a] * np.exp(ll[3:t + 1, b2].sum())     # sums to one over b2 before game 2
            total += w
        assert got[t] == pytest.approx(np.log(total), abs=1e-9)


def test_spreads_are_recovered():
    rng = np.random.default_rng(2)
    p, W, legal, J, game, player = players(rng, P=500, games=10, moves=30, su=1.2, sg=1.0)
    ll = likelihoods(p, W, legal, J, 0.0)
    per_game = np.add.reduceat(ll.astype(float), np.arange(0, len(J), 30), axis=0)
    su, sg = V.fit_spreads(per_game, np.repeat(np.arange(500), 10))
    assert su == pytest.approx(1.2, abs=0.2)
    assert sg == pytest.approx(1.0, abs=0.35)


def test_offsets_break_the_plain_promise_and_the_hierarchical_test_keeps_it():
    rng = np.random.default_rng(3)
    p, W, legal, J, game, player = players(rng)
    E = (p * W).sum(1)
    lam = V.tilt_for_gain(p, W, legal, E, 0.02)
    ll0, ll1 = likelihoods(p, W, legal, J, 0.0), likelihoods(p, W, legal, J, lam)
    plain = V.player_max(V.per_player_cumsum(ll1[:, V.ZERO] - ll0[:, V.ZERO], player), player)
    spreads = np.tile([1.5, 0.5], (400, 1))
    hier = V.player_max(V.log_marginals(ll1, game, player, spreads)
                        - V.log_marginals(ll0, game, player, spreads), player)
    alpha = 0.05
    print(f"tilt {lam:.3f}; alarmed: plain {np.mean(plain >= np.log(20)):.3f}, hierarchical {np.mean(hier >= np.log(20)):.3f}")
    assert np.mean(plain >= np.log(1 / alpha)) > 2 * alpha
    assert np.mean(hier >= np.log(1 / alpha)) <= alpha + 0.02


def test_the_plain_test_keeps_its_promise_when_the_model_is_true():
    rng = np.random.default_rng(4)
    p, W, legal, J, game, player = players(rng, su=0.0, sg=0.0)
    E = (p * W).sum(1)
    lam = V.tilt_for_gain(p, W, legal, E, 0.02)
    q = S.tilted(p, W, legal, lam)
    assert S.gain(q, W, E) == pytest.approx(0.02, abs=1e-4)
    ll0, ll1 = likelihoods(p, W, legal, J, 0.0), likelihoods(p, W, legal, J, lam)
    plain = V.player_max(V.per_player_cumsum(ll1[:, V.ZERO] - ll0[:, V.ZERO], player), player)
    assert np.mean(plain >= np.log(20)) <= 0.05 + 0.02


def test_cross_colour_pairs_recover_the_persistent_variance():
    est = []
    for k in range(40):
        rng = np.random.default_rng(300 + k)
        player, day = np.repeat(np.arange(500), 20), np.repeat(np.arange(5000), 2)
        n = rng.poisson(15, 10_000) + 1.0
        T = n * (rng.normal(0, 0.006, 500)[player] + rng.normal(0, 0.004, 5000)[day]) + rng.normal(0, np.sqrt(n * 0.008))
        sums = V.cross_colour_sums(T, n, player, day, rng.random(10_000) < 0.5, 500).sum(0)
        est.append(sums[0] / sums[1])
    assert np.mean(est) == pytest.approx(0.006 ** 2, rel=0.12)


def test_exact_interval():
    assert V.exact_interval(0, 100)[0] == 0.0
    assert V.exact_interval(5, 100) == pytest.approx([0.0164, 0.1128], abs=1e-3)
