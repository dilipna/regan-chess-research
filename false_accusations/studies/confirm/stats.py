"""Statistics of the confirmatory study (PREREGISTRATION.md). Pure functions on arrays, so that they can be
tested on synthetic data with known answers (test_stats.py)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize

Z_LEVELS = {"1e-5": 4.265, "1e-3": 3.090}
CHUNK = 40_000


@dataclass
class Decisions:
    """One row per scored decision; move columns are padded to the largest number of legal moves."""
    logm: dict            # rating offset (0, 200, 400) -> (N, K) log of the Maia probability; 0 where illegal
    W: np.ndarray         # (N, K) win probability of each legal move; 0 where illegal
    legal: np.ndarray     # (N, K) bool
    J: np.ndarray         # (N,) column of the played move
    game: np.ndarray      # (N,) index into Games
    clock: np.ndarray     # (N,) ln((clock before the move + 1) / (starting clock + 1))


@dataclass
class Games:
    """One row per player-game."""
    player: np.ndarray    # player index, 0..P-1
    day: np.ndarray       # player-day index, 0..D-1 (unique across players)
    order: np.ndarray     # sortable time of the game
    rating: np.ndarray
    c: np.ndarray         # ln((starting clock + 40 inc) / 600)
    flagged: np.ndarray   # bool
    classical: np.ndarray  # bool
    rating_diff: np.ndarray


def covariates(d: Decisions, g: Games, offset: int = 0, clock: bool = False) -> np.ndarray:
    r = (g.rating[d.game] + offset - 1800.0) / 400.0
    cols = [np.ones(len(d.J)), r, g.c[d.game]]
    if clock:
        cols.append(d.clock)
    return np.column_stack(cols)


def probs(d: Decisions, X: np.ndarray, theta: np.ndarray, rows: np.ndarray, offset: int = 0) -> np.ndarray:
    """Calibrated move distribution for the given rows: Maia^beta * exp(kappa * w), normalised over legal moves."""
    k = X.shape[1]
    beta, kappa = np.exp(X[rows] @ theta[:k]), X[rows] @ theta[k:]
    s = beta[:, None] * d.logm[offset][rows] + kappa[:, None] * d.W[rows]
    s = np.where(d.legal[rows], s, -np.inf)
    s -= s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


def fit_calibration(d: Decisions, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    k = X.shape[1]

    def nll(theta):
        total, grad = 0.0, np.zeros(2 * k)
        for s in range(0, len(rows), CHUNK):
            i = rows[s:s + CHUNK]
            p = probs(d, X, theta, i)
            n = np.arange(len(i))
            logm, W = d.logm[0][i], d.W[i]
            total -= np.log(np.clip(p[n, d.J[i]], 1e-300, None)).sum()
            gb = (p * logm).sum(1) - logm[n, d.J[i]]
            gk = (p * W).sum(1) - W[n, d.J[i]]
            grad[:k] += X[i].T @ (gb * np.exp(X[i] @ theta[:k]))
            grad[k:] += X[i].T @ gk
        return total / len(rows), grad / len(rows)

    res = minimize(nll, np.zeros(2 * k), jac=True, method="L-BFGS-B",
                   bounds=[(-3, 3)] * k + [(-30, 30)] * k, options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9})
    return res.x


@dataclass
class Fit:
    """Per-decision results of one human model."""
    p: np.ndarray         # (N, K) calibrated probabilities
    E: np.ndarray         # expected value
    v: np.ndarray         # variance of the value
    d: np.ndarray         # played value minus expected, honest mean removed
    theta: list
    centre: float
    stronger: dict        # rating offset -> (N, K) calibrated distribution of a player rated that much higher


def cross_fit(dec: Decisions, games: Games, fold_of_player: np.ndarray, clock: bool = False,
              calibrate: bool = True) -> Fit:
    """Calibration fitted on honest players of the other folds; flagged players use the fit on all honest ones."""
    X = covariates(dec, games, clock=clock)
    honest = ~games.flagged[dec.game]
    fold = fold_of_player[games.player[dec.game]]
    offsets = [o for o in dec.logm if o]
    P = np.zeros_like(dec.W)
    stronger = {o: np.zeros_like(dec.W) for o in offsets}
    Xo = {o: covariates(dec, games, offset=o, clock=clock) for o in offsets}
    thetas = []
    parts = [(honest & (fold != f), honest & (fold == f)) for f in np.unique(fold_of_player)]
    parts.append((honest, ~honest))
    for train, test in parts:
        test = np.flatnonzero(test)
        if not len(test):
            continue
        theta = fit_calibration(dec, X, np.flatnonzero(train)) if calibrate else np.zeros(2 * X.shape[1])
        thetas.append(theta.tolist())
        for s in range(0, len(test), CHUNK):
            rows = test[s:s + CHUNK]
            P[rows] = probs(dec, X, theta, rows)
            for o in offsets:
                stronger[o][rows] = probs(dec, Xo[o], theta, rows, offset=o)
    E = (P * dec.W).sum(1)
    v = (P * (dec.W - E[:, None]) ** 2).sum(1)
    raw = dec.W[np.arange(len(dec.J)), dec.J] - E
    centre = float(raw[honest].mean())
    return Fit(P, E, v, raw - centre, thetas, centre, stronger)


def per_game(x: np.ndarray, game: np.ndarray, n_games: int) -> np.ndarray:
    return np.bincount(game, weights=x, minlength=n_games)


# ---------------------------------------------------------------------------------------------------- components
def player_sums(T, V, n, player, day, n_players) -> np.ndarray:
    """(P, 6): numerators and denominators of the three estimators, one row per player."""
    n_days = int(day.max()) + 1
    Td, nd = np.bincount(day, T, n_days), np.bincount(day, n, n_days)
    T2d, n2d = np.bincount(day, T * T, n_days), np.bincount(day, n * n, n_days)
    owner = np.full(n_days, -1)
    owner[day] = player
    used = owner >= 0
    by = lambda x: np.bincount(owner[used], x[used], n_players)  # noqa: E731
    Tp, np_ = np.bincount(player, T, n_players), np.bincount(player, n, n_players)
    return np.column_stack([
        Tp ** 2 - by(Td ** 2), np_ ** 2 - by(nd ** 2),                        # different days
        by(Td ** 2 - T2d), by(nd ** 2 - n2d),                                 # same day, different game
        np.bincount(player, T * T - V, n_players), np.bincount(player, n * n, n_players)])


def components(sums: np.ndarray) -> dict:
    """Variance components from summed rows of player_sums (last axis has the six sums)."""
    diff = sums[..., 0] / sums[..., 1]
    same = sums[..., 2] / sums[..., 3]
    total = sums[..., 4] / sums[..., 5]
    return {"persistent": diff, "day": same - diff, "game": total - same, "total": total}


def bootstrap_weights(n_players: int, draws: int, rng) -> np.ndarray:
    return rng.multinomial(n_players, np.full(n_players, 1.0 / n_players), size=draws).astype(float)


def permutation_test(T, n, player, day, stratum, rng, draws: int = 10_000) -> float:
    """One-sided p-value for persistent variance > 0: player-games are shuffled among players within strata."""
    n_players, n_days = int(player.max()) + 1, int(day.max()) + 1
    owner = np.zeros(n_days, int)
    owner[day] = player

    def stat(t, m):
        Td, nd = np.bincount(day, t, n_days), np.bincount(day, m, n_days)
        num = (np.bincount(player, t, n_players) ** 2).sum() - (Td ** 2).sum()
        den = (np.bincount(player, m, n_players) ** 2).sum() - (nd ** 2).sum()
        return num / den

    observed = stat(T, n)
    slots = np.argsort(stratum, kind="stable")
    hits = 0
    for _ in range(draws):
        source = np.lexsort((rng.random(len(T)), stratum))
        perm = np.empty(len(T), int)
        perm[slots] = source
        hits += stat(T[perm], n[perm]) >= observed
    return (1 + hits) / (1 + draws)


def games_needed(delta, z, comp, v, n):
    """Games (two per day) for median detection of a gain of delta per move; inf at or below the floor."""
    u, day, game = (np.maximum(comp[k], 0.0) for k in ("persistent", "day", "game"))
    margin = delta ** 2 - z ** 2 * u
    return np.where(margin > 0, z ** 2 * (v / n + 2 * day + game) / np.where(margin > 0, margin, 1.0), np.inf)


# ------------------------------------------------------------------------------------------------------ cheaters
def tilted(p, W, legal, lam):
    wmax = np.where(legal, W, -np.inf).max(1, keepdims=True)
    q = p * np.exp(lam * (W - wmax))
    return q / q.sum(1, keepdims=True)


def best_moves(p, W, legal):
    """One-hot (shared over exact ties) of the engine's best move(s)."""
    best = legal & (W >= np.where(legal, W, -np.inf).max(1, keepdims=True))
    return best / best.sum(1, keepdims=True), best


def gain(q, W, E):
    return float(((q * W).sum(1) - E).mean())


def cheater(kind: str, target: float, p, W, legal, E):
    """Move distribution of a cheater whose model-expected gain per scored move is `target`."""
    onehot, _ = best_moves(p, W, legal)
    if kind == "tilt":
        lam = brentq(lambda x: gain(tilted(p, W, legal, x), W, E) - target, 0.0, 500.0, xtol=1e-4)
        return tilted(p, W, legal, lam)
    if kind == "random engine":
        s = target / gain(onehot, W, E)
        return (1 - s) * p + s * onehot
    if kind == "critical moments":
        stake = (onehot * W).sum(1) - E                      # what a human of this rating is expected to lose here
        order = np.argsort(-stake, kind="stable")
        cum = np.cumsum(stake[order]) / len(stake)
        cut = np.searchsorted(cum, target)
        share = np.zeros(len(stake))
        share[order[:cut]] = 1.0
        if cut < len(order):
            prev = cum[cut - 1] if cut else 0.0
            share[order[cut]] = (target - prev) / (cum[cut] - prev)
        return (1 - share[:, None]) * p + share[:, None] * onehot
    raise ValueError(kind)


class Coupling:
    """Turn real moves into a cheater's moves: keep the played move with probability min(1, q/p), else draw from
    the moves the cheater favours. If the real move follows p, the result follows q exactly."""

    def __init__(self, p, q, J):
        n = np.arange(len(J))
        self.J = J
        self.keep = np.minimum(1.0, q[n, J].astype(float) / np.maximum(p[n, J].astype(float), 1e-30))
        excess = np.clip(q - p, 0, None)
        self.cum = np.cumsum(excess, axis=1)
        self.has = self.cum[:, -1] > 1e-12

    def sample(self, rng) -> np.ndarray:
        out = self.J.copy()
        move = np.flatnonzero((rng.random(len(out)) >= self.keep) & self.has)
        u = rng.random(len(move)) * self.cum[move, -1]
        out[move] = (self.cum[move] <= u[:, None]).sum(1)
        return out


# ------------------------------------------------------------------------------------------------ tests compared
def day_subsets(n_days: int, take: int, count: int, rng) -> np.ndarray:
    """(count, n_days) 0/1 matrix, each row choosing `take` days; a single row when all days are taken."""
    if take >= n_days:
        return np.ones((1, n_days))
    out = np.zeros((count, n_days))
    for row in out:
        row[rng.choice(n_days, take, replace=False)] = 1
    return out


def day_table(x_game, games_player, games_day, n_players, days_per_player) -> np.ndarray:
    """(P, days_per_player) sums of a per-game quantity by the player's days. Day indices must be contiguous
    within a player and increase with time."""
    n_days = int(games_day.max()) + 1
    total = np.bincount(games_day, x_game, n_days)
    owner = np.zeros(n_days, int)
    owner[games_day] = games_player
    first = np.full(n_players, n_days)
    np.minimum.at(first, owner, np.arange(n_days))
    out = np.zeros((n_players, days_per_player))
    out[owner, np.arange(n_days) - first[owner]] = total
    return out
