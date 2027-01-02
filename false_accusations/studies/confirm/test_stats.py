"""The estimators on synthetic data with known answers."""
import numpy as np
import pytest

import stats as S


def synthetic_games(rng, players=500, days=10, per_day=2, su=0.006, sd=0.004, sg=0.008, v=0.008, n_mean=15):
    P = np.repeat(np.arange(players), days * per_day)
    D = np.repeat(np.arange(players * days), per_day)
    n = rng.poisson(n_mean, len(P)) + 1.0
    V = n * v
    T = n * (rng.normal(0, su, players)[P] + rng.normal(0, sd, players * days)[D] + rng.normal(0, sg, len(P)))
    return T + rng.normal(0, np.sqrt(V)), V, n, P, D


def test_variance_components_are_recovered():
    est = []
    for k in range(60):
        rng = np.random.default_rng(k)
        T, V, n, P, D = synthetic_games(rng)
        est.append(S.components(S.player_sums(T, V, n, P, D, 500).sum(0)))
    for name, truth in (("persistent", 0.006), ("day", 0.004), ("game", 0.008)):
        assert np.mean([e[name] for e in est]) == pytest.approx(truth ** 2, rel=0.12), name


def test_bootstrap_interval_covers_the_persistent_variance():
    covered = 0
    for k in range(60):
        rng = np.random.default_rng(100 + k)
        T, V, n, P, D = synthetic_games(rng, players=300)
        sums = S.player_sums(T, V, n, P, D, 300)
        boot = S.components(S.bootstrap_weights(300, 800, rng) @ sums)["persistent"]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        covered += lo <= 0.006 ** 2 <= hi
    assert covered >= 51          # nominal 57 of 60


def test_permutation_test_separates_null_from_effect():
    rng = np.random.default_rng(1)
    stratum = rng.integers(0, 4, 500 * 20)
    T, V, n, P, D = synthetic_games(rng, su=0.006)
    assert S.permutation_test(T, n, P, D, stratum, rng, draws=500) < 0.01
    ps = []
    for k in range(20):
        rng = np.random.default_rng(200 + k)
        T, V, n, P, D = synthetic_games(rng, players=150, su=0.0)
        ps.append(S.permutation_test(T, n, P, D, stratum[:len(T)], rng, draws=200))
    assert np.mean(np.array(ps) < 0.05) <= 0.2


def test_games_needed_gives_half_power():
    rng = np.random.default_rng(3)
    su, sd, sg, v, n, delta, z = 0.003, 0.004, 0.008, 0.008, 20, 0.02, 3.09
    comp = {"persistent": su ** 2, "day": sd ** 2, "game": sg ** 2}
    G = int(2 * round(float(S.games_needed(delta, z, comp, v, n)) / 2))
    R, days = 40_000, G // 2
    total = delta * G * n + n * G * rng.normal(0, su, R) + 2 * n * rng.normal(0, sd, (R, days)).sum(1) \
        + n * rng.normal(0, sg, (R, G)).sum(1) + rng.normal(0, np.sqrt(G * n * v), R)
    threshold = z * np.sqrt(G * n * v + (n * G * su) ** 2 + days * (2 * n * sd) ** 2 + G * (n * sg) ** 2)
    assert np.mean(total > threshold) == pytest.approx(0.5, abs=0.04)
    assert np.isinf(S.games_needed(z * su * 0.99, z, comp, v, n))


def synthetic_decisions(rng, N=6000, K=25):
    legal = np.zeros((N, K), bool)
    for i, m in enumerate(rng.integers(2, K + 1, N)):
        legal[i, :m] = True
    base = rng.gamma(0.4, size=(N, K)) * legal + 1e-12 * legal
    base /= base.sum(1, keepdims=True)
    logm = np.where(legal, np.log(np.where(legal, base, 1.0)), 0.0)
    W = np.clip(rng.beta(3, 3, (N, 1)) - np.abs(rng.normal(0, 0.12, (N, K))), 0, 1) * legal
    games = S.Games(player=np.repeat(np.arange(100), 6), day=np.repeat(np.arange(300), 2),
                    order=np.arange(600), rating=rng.uniform(1200, 2400, 600), c=rng.normal(0, 0.3, 600),
                    flagged=np.zeros(600, bool), classical=np.zeros(600, bool), rating_diff=np.zeros(600))
    dec = S.Decisions({0: logm, 200: logm, 400: logm}, W, legal, np.zeros(N, int), np.repeat(np.arange(600), N // 600),
                      np.zeros(N))
    return dec, games


def draw(rng, p):
    return (np.cumsum(p, 1) < rng.random(len(p))[:, None] * p.sum(1, keepdims=True)).sum(1)


def test_calibration_recovers_the_parameters():
    rng = np.random.default_rng(4)
    dec, games = synthetic_decisions(rng, N=60_000)
    X = S.covariates(dec, games)
    truth = np.array([0.1, -0.1, 0.05, 3.0, 1.0, 0.5])
    dec.J[:] = draw(rng, S.probs(dec, X, truth, np.arange(len(dec.J))))
    got = S.fit_calibration(dec, X, np.arange(len(dec.J)))
    assert got[:3] == pytest.approx(truth[:3], abs=0.05)
    for k, tol in enumerate((0.3, 0.2, 0.65)):           # about three times the spread over seeds of each
        assert got[3 + k] == pytest.approx(truth[3 + k], abs=tol), k
    fit = S.cross_fit(dec, games, np.arange(100) % 5)
    assert abs(fit.centre) < 0.002
    assert fit.p.sum(1) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["tilt", "random engine", "critical moments"])
def test_cheaters_hit_their_target_and_coupling_reproduces_them(kind):
    rng = np.random.default_rng(5)
    dec, _ = synthetic_decisions(rng, N=6000)
    p = np.exp(np.where(dec.legal, dec.logm[0], -np.inf))
    E = (p * dec.W).sum(1)
    q = S.cheater(kind, 0.03, p, dec.W, dec.legal, E)
    assert q.sum(1) == pytest.approx(1.0)
    assert S.gain(q, dec.W, E) == pytest.approx(0.03, rel=1e-3)
    assert not (q[~dec.legal] > 0).any()
    n = np.arange(len(E))
    got = []
    for _ in range(40):
        J = draw(rng, p)                                   # honest moves that really follow p
        out = S.Coupling(p, q, J).sample(rng)
        assert dec.legal[n, out].all()
        got.append((dec.W[n, out] - E).mean())
    assert np.mean(got) == pytest.approx(0.03, abs=0.001)
    same = S.Coupling(p, p, J).sample(rng)
    assert (same == J).all()


def test_day_table_keeps_time_order():
    player = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    day = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    out = S.day_table(np.arange(8.0), player, day, 2, 2)
    assert out.tolist() == [[1, 5], [9, 13]]
    assert S.day_subsets(10, 10, 50, np.random.default_rng(0)).tolist() == [[1] * 10]
    assert (S.day_subsets(10, 2, 30, np.random.default_rng(0)).sum(1) == 2).all()
