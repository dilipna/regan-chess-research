"""Measures of PLAN.md as pure functions on a (writers, texts) array of detector scores, higher = more machine-like."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def normal_scores(calibration: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Each score's rank among the calibration writers' single texts, as a standard normal value. Any detector then
    has the same scale, and a threshold of norm.ppf(1 - alpha) flags a share alpha of single honest texts."""
    c = np.sort(calibration, axis=None)
    low, high = np.searchsorted(c, x, "left"), np.searchsorted(c, x, "right")
    return norm.ppf(((low + high) / 2 + 0.5) / (len(c) + 1))


def writer_share(z: np.ndarray) -> float:
    """Share of the variance of one text's score that belongs to its writer (pairs of different texts)."""
    c, k = z - z.mean(), z.shape[1]
    return float(((c.sum(1) ** 2 - (c ** 2).sum(1)) / (k * (k - 1))).mean() / (c ** 2).mean())


def inflation(rho: float, k: int) -> float:
    return float(np.sqrt(1 + (k - 1) * max(rho, 0.0)))


def rules(cal: np.ndarray, test: np.ndarray, k: int, alpha: float) -> dict:
    """Which test writers each rule flags after k texts. cal and test hold raw scores of different writers."""
    zc, zt, bar = normal_scores(cal, cal), normal_scores(cal, test), norm.ppf(1 - alpha)
    rho = writer_share(zc)
    sc, st = zc[:, :k].sum(1) / np.sqrt(k), zt[:, :k].sum(1) / np.sqrt(k)
    top = int(np.ceil((len(sc) + 1) * (1 - alpha)))              # conformal rank among calibration writers
    writer_bar = np.sort(sc)[top - 1] if top <= len(sc) else np.inf
    return {"single text": zt[:, 0] > bar, "any text": (zt[:, :k] > bar).any(1), "combined": st > bar,
            "corrected by share": st / inflation(rho, k) > bar, "corrected by writers": st > writer_bar,
            "predicted": float(norm.sf(bar / inflation(rho, k))), "rho": rho}


def split_rates(x: np.ndarray, k: int, alpha: float, rng, splits: int) -> dict:
    """Mean share of honest writers flagged over random halves; the texts of a writer are put in random order."""
    total, n = {}, len(x)
    for _ in range(splits):
        o = rng.permutation(n)
        y = rng.permuted(x, axis=1)
        for name, v in rules(y[o[:n // 2]], y[o[n // 2:]], k, alpha).items():
            total[name] = total.get(name, 0.0) + float(np.mean(v)) / splits
    return total


def permutation_p(x: np.ndarray, k: int, alpha: float, rng, draws: int, splits: int) -> float:
    """Is the combined rule's false-flag share larger than when texts are dealt to writers at random?"""
    seen = split_rates(x, k, alpha, rng, splits)["combined"]
    null = [split_rates(rng.permutation(x.ravel()).reshape(x.shape), k, alpha, rng, splits)["combined"]
            for _ in range(draws)]
    return (1 + sum(v >= seen for v in null)) / (draws + 1)


def sequential(z: np.ndarray, rho: float, shifts=(0.5, 1.0, 2.0)) -> np.ndarray:
    """(writers, texts) log likelihood ratio of "scores raised by a shift" (equal mixture) against honest, after every
    text. rho = 0 is the usual test; rho > 0 gives every writer an unknown offset on both sides."""
    k = np.arange(1, z.shape[1] + 1)
    spread, s = 1 + (k - 1) * rho, np.cumsum(z, axis=1)
    each = np.stack([d * s / spread - d * d * k / (2 * spread) for d in shifts])
    top = each.max(0)
    return top + np.log(np.exp(each - top).mean(0))
