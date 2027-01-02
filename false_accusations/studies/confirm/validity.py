"""Do sequential ("anytime-valid") cheating tests keep their false-alarm promise for real players?
Amendment 1 of PREREGISTRATION.md. Pure functions on arrays, tested on synthetic data (test_validity.py).

The plain test is a likelihood ratio between "moves follow the model at the player's rating" and "moves follow it,
tilted towards better moves". Ville's inequality bounds by alpha the chance that the ratio ever reaches 1/alpha,
but only if the first statement is exactly true. The hierarchical test gives every player an unknown offset, and
every game another, with spreads learned from OTHER players, and averages both sides over them. Its bound then
holds on average over players like those, and evidence stops growing once a gain cannot be told from an offset.

A tilt lam turns the model p into p_lam(m) proportional to p(m) exp(lam w(m)). Offsets are tilts, so they add."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import beta

STEP = 0.1
GRID = np.arange(-80, 81) * STEP
ZERO = 80                                   # position of the tilt 0 in GRID


def _logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    top = x.max(axis, keepdims=True)
    return np.squeeze(top, axis) + np.log(np.exp(x - top).sum(axis))


def log_normaliser(p, W, legal, tilts, chunk: int = 20_000) -> np.ndarray:
    """(N, len(tilts)): log sum_m p(m) exp(tilt * w(m)) for every decision."""
    out = np.empty((len(p), len(tilts)), np.float32)
    for s in range(0, len(p), chunk):
        pp = np.where(legal[s:s + chunk], p[s:s + chunk], 0.0).astype(float)
        pp /= pp.sum(1, keepdims=True)
        ww = W[s:s + chunk].astype(float)
        for j, lam in enumerate(tilts):
            out[s:s + chunk, j] = np.log((pp * np.exp(lam * ww)).sum(1))
    return out


def loglik(p, W, moves, logZ, tilts) -> np.ndarray:
    """(N, len(tilts)): log probability of the given moves under every tilt."""
    n = np.arange(len(moves))
    logp = np.log(np.clip(p[n, moves].astype(float), 1e-30, None))
    out = logp[:, None] + np.asarray(tilts)[None, :] * W[n, moves].astype(float)[:, None] - logZ
    return out.astype(np.float32)


def tilt_for_gain(p, W, legal, E, target: float) -> float:
    """The tilt whose model-expected gain per move is `target` on these positions."""
    wmax = np.where(legal, W, -np.inf).max(1, keepdims=True)

    def excess(lam):
        q = p * np.exp(lam * (W - wmax))
        return float(((q * W).sum(1) / q.sum(1) - E).mean()) - target

    high = 1.0
    while excess(high) < 0 and high < 500:
        high *= 2
    return float(brentq(excess, 0.0, high, xtol=1e-4))


def offset_weights(sd: float, grid=GRID) -> np.ndarray:
    """A normal distribution of mean 0 on the grid; all on 0 when sd is (near) zero."""
    x = -0.5 * (grid / max(float(sd), 1e-6)) ** 2
    return np.exp(x - _logsumexp(x))


def game_kernel(sd: float, grid=GRID) -> np.ndarray:
    """(tilt, player offset): probability of a game's total tilt given the player's offset."""
    x = -0.5 * ((grid[:, None] - grid[None, :]) / max(float(sd), 1e-6)) ** 2
    return np.exp(x - x.max(0)) / np.exp(x - x.max(0)).sum(0)


def _over_games(cum: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """log of sum_tilt exp(cum[tilt]) * kernel[tilt, offset], row by row."""
    top = cum.max(1, keepdims=True)
    return top + np.log(np.maximum(np.exp(cum - top) @ kernel, 1e-300))


def starts(x: np.ndarray) -> np.ndarray:
    """First row of each run of equal labels."""
    return np.flatnonzero(np.r_[True, x[1:] != x[:-1]])


def log_marginals(ll: np.ndarray, game: np.ndarray, player: np.ndarray, spreads: np.ndarray, grid=GRID) -> np.ndarray:
    """(N,): log probability of each player's moves so far, averaged over offsets.

    ll (N, len(grid)) is sorted by player and then by time; game and player label its rows, players being
    0..P-1; spreads (P, 2) holds each player's (between-player sd, between-game sd)."""
    out = np.empty(len(ll))
    cache, current = {}, None
    cuts = np.r_[starts(game), len(ll)]
    for s, e in zip(cuts[:-1], cuts[1:]):
        if player[s] != current:
            current = player[s]
            su, sg = (float(x) for x in spreads[current])
            if (su, sg) not in cache:
                with np.errstate(divide="ignore"):
                    cache[(su, sg)] = (np.log(offset_weights(su, grid)), game_kernel(sg, grid))
            log_prior, kernel = cache[(su, sg)]
            carried = np.zeros(len(grid))
        so_far = _over_games(np.cumsum(ll[s:e], axis=0, dtype=float), kernel)
        out[s:e] = _logsumexp(carried + so_far + log_prior, axis=1)
        carried = carried + so_far[-1]
    return out


def fit_spreads(per_game_ll: np.ndarray, game_player: np.ndarray, grid=GRID) -> tuple[float, float]:
    """Maximum-likelihood (between-player sd, between-game sd) from whole games of the training players."""
    _, who = np.unique(game_player, return_inverse=True)
    per_game_ll = per_game_ll.astype(float)

    def nll(x):
        su, sg = np.abs(x)
        with np.errstate(divide="ignore"):
            log_prior = np.log(offset_weights(su, grid))
        per_player = np.zeros((int(who.max()) + 1, len(grid)))
        np.add.at(per_player, who, _over_games(per_game_ll, game_kernel(sg, grid)))
        return -_logsumexp(per_player + log_prior, axis=1).sum() / len(who)

    res = minimize(nll, np.array([0.5, 0.5]), method="Nelder-Mead", bounds=[(0, 3)] * 2,
                   options={"xatol": 0.01, "fatol": 1e-10, "maxiter": 400,
                            "initial_simplex": [[0.5, 0.5], [1.0, 0.5], [0.5, 1.0]]})
    su, sg = np.abs(res.x)
    return float(su), float(sg)


def per_player_cumsum(x: np.ndarray, player: np.ndarray) -> np.ndarray:
    total = np.cumsum(x, dtype=float)
    first = starts(player)
    before = np.r_[0.0, total][first]
    return total - np.repeat(before, np.diff(np.r_[first, len(x)]))


def player_max(x: np.ndarray, player: np.ndarray) -> np.ndarray:
    """(P,) largest value each player's running statistic reached."""
    return np.maximum.reduceat(x, starts(player))


def exact_interval(k: int, n: int) -> list[float]:
    """Clopper-Pearson 95% interval for a share."""
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def cross_colour_sums(T, n, player, day, white, n_players: int) -> np.ndarray:
    """(P, 2) numerator and denominator of the persistent variance from pairs on different days AND colours."""
    n_days = int(day.max()) + 1
    owner = np.zeros(n_days, int)
    owner[day] = player
    out = []
    for x in (T, n):
        w, b = np.where(white, x, 0.0), np.where(white, 0.0, x)
        same_day = np.bincount(day, w, n_days) * np.bincount(day, b, n_days)
        out.append(np.bincount(player, w, n_players) * np.bincount(player, b, n_players)
                   - np.bincount(owner, same_day, n_players))
    return np.column_stack(out)
