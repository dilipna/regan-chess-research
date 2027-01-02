import numpy as np
import pytest

import analyze as A
import measure as M


def fake(rng, n, k, rho):
    return rng.normal(0, rho ** 0.5, (n, 1)) + rng.normal(0, (1 - rho) ** 0.5, (n, k))


def test_fast_rates_equal_the_plain_rules():
    rng = np.random.default_rng(1)
    cal, test = fake(rng, 300, 20, 0.2), fake(rng, 300, 20, 0.2)
    fast = A.rates(cal, test, [2, 10, 20])
    for (rule, k, a), v in fast.items():
        assert v == pytest.approx(float(np.mean(M.rules(cal, test, k, a)[rule])))


def test_no_writer_is_in_both_halves():
    rng = np.random.default_rng(2)
    x = np.arange(200)[:, None] * np.ones((1, 4))
    for cal, test in [A.halves(x, rng), A.halves(x, rng, True), A.in_order(x, rng, True), *A.redrawn_halves(x, rng, 5)]:
        assert not set(cal[:, 0]) & set(test[:, 0])


def test_holm():
    assert A.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def cells(rejecting):
    v = {"value": 0.05, "ci": [0.03, 0.07]}
    return [{"detector": d, "source": s, "p": 0.0005 if (d, s) in rejecting else 0.9,
             "rates": {"10": {"0.01": {r: dict(v) for r in (*A.RULES, "predicted")}}}, "_draws": {r: [0.01, 0.011] for r in A.RULES}}
            for d in A.DETECTORS for s in A.SOURCES]


def test_the_claims_follow_the_plan():
    every = [(d, s) for d in A.DETECTORS for s in A.SOURCES]
    assert A.decide(cells(every))["1"] == "general"
    assert A.decide(cells([]))["1"] == "not found"
    assert A.decide(cells(every[:3]))["1"] == "depends on detector or source"
    assert A.decide(cells([c for c in every if c[0] != "radar"]))["1"] == "depends on detector or source"   # nine, uneven


def test_known_writing_removes_the_offset():
    rng = np.random.default_rng(3)
    without, with_ = A.own_history(fake(rng, 200_000, 10, 0.3), 0.3)
    assert abs(without.std() - 1) < 0.01 and abs(with_.std() - 1) < 0.01     # both keep honest writers standard normal
    z = fake(rng, 200_000, 10, 0.3)
    z[:, 5:] += 1.0
    a, b = A.own_history(z, 0.3)
    assert b.mean() > a.mean() * 1.1                                          # and a cheater stands out more


def test_pairs_of_all_texts_give_the_usual_share():
    rng = np.random.default_rng(4)
    z = fake(rng, 500, 10, 0.2)
    every = np.broadcast_to(~np.eye(10, dtype=bool), (500, 10, 10))
    assert A.pair_share(z, every) == pytest.approx(M.writer_share(z))
