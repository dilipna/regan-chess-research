"""Regan's model of human decisions applied to next-token choice: a frequentist test for machine-written text.

Chess (Regan)                         Text (this module)
  position                              the text so far
  engine's best move                    the scoring language model's most likely next token
  value loss delta_i of move i          log-probability gap  g_i = log q(best) - log q(i)
  engine-match rate (MM)                share of tokens that are the model's top token
  average scaled difference (ASD)       average gap of the tokens actually written
  model of a player with rating R       model of human writers, p_i = f(g_i; s, c), fitted on human text
  z-score of a game set                 z-score of a document

Human model ("link"), over the K most likely tokens plus a pooled tail:
  softmax  p_i ~ exp(-(g_i / s) ** c)
  loglog   p_i = p_1 ** exp((g_i / s) ** c)              (Regan's form; p_1 fixed by normalisation)
The tail (tokens ranked K+1 and below) is pooled: its m = r / q_K tokens are each given the K-th token's gap, where r is
its total probability, so with s = c = 1 the softmax link reproduces the scoring model's own distribution exactly.

Fast-DetectGPT's analytic criterion (Bao et al., ICLR 2024) is the ASD z-score of the untempered softmax link (s = c = 1,
no pooling), i.e. the test that treats the scoring model itself as the model of human choice; see fdg_score.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

LINKS = ("softmax", "loglog")
_XMAX = 50.0  # cap on (g/s)^c before exponentiation (keeps the loglog link finite)


def options(gaps: np.ndarray, logtail: np.ndarray, l1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gaps of the K best tokens (float64, first column 0) and the tail multiplicity m = r / q_K."""
    G = np.asarray(gaps, dtype=np.float64)
    m = np.exp(np.asarray(logtail, np.float64) - (np.asarray(l1, np.float64) - G[:, -1]))
    return G, m


def observed_option(rank: np.ndarray, K: int) -> np.ndarray:
    """Option index of the written token: its rank if inside the K best, else K (the pooled tail)."""
    return np.minimum(np.asarray(rank, np.int64), K)


def _x(G: np.ndarray, s: float, c: float) -> np.ndarray:
    return np.minimum((G / s) ** c, _XMAX)


def probs(G: np.ndarray, m: np.ndarray, s: float, c: float, link: str) -> np.ndarray:
    """Probabilities of the K best tokens and of the pooled tail (last column); rows sum to 1."""
    x = _x(G, s, c)
    if link == "softmax":
        w = np.exp(-x)
        tail = m * w[:, -1]
        Z = w.sum(1) + tail
        return np.column_stack([w, tail]) / Z[:, None]
    if link != "loglog":
        raise ValueError(link)
    a = np.exp(x)  # >= 1, a[:, 0] == 1
    q = _loglog_q(a, m)
    e = np.exp(q[:, None] * a)
    return np.column_stack([e, m * e[:, -1]])


def _loglog_q(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Solve sum_i exp(q a_i) + m exp(q a_K) = 1 for q = ln p_1 < 0, row-wise.

    Safeguarded Newton in u = ln(-q), with a bracket: robust when p_1 is within 1e-12 of 1 (a sharp top token),
    where Newton in q itself crawls. f is decreasing in u; f(u = -60) > 1 because a <= e^50, f(ln ln(K + m)) <= 1.
    """
    u_lo = np.full(len(a), -60.0)
    u_hi = np.log(np.log(a.shape[1] + m))
    u = u_hi.copy()
    act = np.arange(len(a))  # rows not yet converged
    for _ in range(200):
        aa, mm, uu = a[act], m[act], u[act]
        eu = np.exp(uu)
        e = np.exp(-eu[:, None] * aa)
        g = e.sum(1) + mm * e[:, -1] - 1.0
        pos = g > 0
        lo, hi = np.where(pos, uu, u_lo[act]), np.where(pos, u_hi[act], uu)
        u_lo[act], u_hi[act] = lo, hi
        dg = -eu * ((aa * e).sum(1) + mm * aa[:, -1] * e[:, -1])
        with np.errstate(divide="ignore", invalid="ignore"):
            un = uu - g / dg
        bad = ~np.isfinite(un) | (un <= lo) | (un >= hi)
        un = np.where(bad, 0.5 * (lo + hi), un)
        u[act] = un
        act = act[np.abs(un - uu) >= 1e-13]
        if not len(act):
            break
    return -np.exp(u)


def nll(G, m, o, s, c, link) -> float:
    P = probs(G, m, s, c, link)
    return float(-np.mean(np.log(np.maximum(P[np.arange(len(o)), o], 1e-300))))


def fit(G, m, o, link: str, two_param: bool = True) -> dict:
    """Maximum-likelihood (s, c) of a link on human tokens."""
    def f(th):
        return nll(G, m, o, float(np.exp(th[0])), float(np.exp(th[1])) if two_param else 1.0, link)
    x0 = np.array([0.0, 0.0]) if two_param else np.array([0.0])
    b = [(np.log(0.05), np.log(50.0))] + ([(np.log(0.2), np.log(5.0))] if two_param else [])
    r = minimize(f, x0, method="L-BFGS-B", bounds=b)
    return {"link": link, "s": float(np.exp(r.x[0])), "c": float(np.exp(r.x[1])) if two_param else 1.0,
            "nll": float(r.fun), "converged": bool(r.success)}


def token_moments(G, m, o, s, c, link) -> dict:
    """Per-token observed and expected MM and gap statistics under a fitted link."""
    P = probs(G, m, s, c, link)
    gfull = np.column_stack([G, G[:, -1]])
    mu = (P * gfull).sum(1)
    return {"match": (o == 0).astype(np.float64), "pi": P[:, 0],
            "gap": gfull[np.arange(len(o)), o], "mu": mu, "v": np.maximum((P * gfull ** 2).sum(1) - mu ** 2, 0.0)}


def doc_sums(x: np.ndarray, n_tok: np.ndarray) -> np.ndarray:
    """Sum a token-level array within consecutive documents of n_tok tokens each."""
    starts = np.concatenate([[0], np.cumsum(n_tok)[:-1]])
    return np.add.reduceat(x, starts)


def doc_z(tm: dict, n_tok: np.ndarray) -> dict:
    """Document z-scores; positive = closer to the scoring model's choices than the human model predicts."""
    S = {k: doc_sums(v, n_tok) for k, v in tm.items()}
    z_mm = (S["match"] - S["pi"]) / np.sqrt(np.maximum(doc_sums(tm["pi"] * (1 - tm["pi"]), n_tok), 1e-12))
    z_asd = (S["mu"] - S["gap"]) / np.sqrt(np.maximum(S["v"], 1e-12))
    return {"z_mm": z_mm, "z_asd": z_asd}


def fdg_score(lp, H, E2, n_tok) -> np.ndarray:
    """Fast-DetectGPT analytic criterion with one model: (sum log q(x) - sum E_q log q) / sqrt(sum Var_q log q)."""
    return (doc_sums(lp + H, n_tok)) / np.sqrt(np.maximum(doc_sums(E2 - H * H, n_tok), 1e-12))


def fdg_cross(lp, mux, E2x, n_tok) -> np.ndarray:
    """Fast-DetectGPT analytic criterion with sampling model p and scoring model q."""
    return doc_sums(lp - mux, n_tok) / np.sqrt(np.maximum(doc_sums(E2x - mux * mux, n_tok), 1e-12))
