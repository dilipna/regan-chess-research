"""Every analysis of PLAN.md. Only totals are written; no writer code or text leaves the data folder.

    python analyze.py --fake       made-up scores on the real sample's layout, to test the whole path
    python analyze.py              the study (after `score.py study --start-study`)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm

import measure as M
from score import PASSES

DATA = Path.home() / "chess-limits-data" / "writers"
OUT = Path(__file__).resolve().parent / "results"
SOURCES, DETECTORS = ("abstracts", "answers", "blogs"), tuple(d for p in PASSES.values() for d in p)
ALPHAS, K = (0.01, 0.05), 10
RULES = ("single text", "any text", "combined", "corrected by share", "corrected by writers")
SETS = ("hat gpt-5.4", "hat gemini-2.5-flash", "hat qwen3-8b", "raid")
FULL = {"splits": 200, "boot": 2000, "deals": 2000, "deal_splits": 10}
FAKE_SHARE = {"fast_detectgpt": 0.13, "binoculars": 0.05, "desklib": 0.0, "radar": 0.3}


def rng_for(*name):
    return np.random.default_rng([ord(c) for c in "/".join(map(str, ("writers", *name)))])


def interval(x) -> list[float]:
    return np.percentile(x, [2.5, 97.5], axis=0).tolist()


# ------------------------------------------------------------------------------------------------------- loading
def rows_of(source: str) -> list[dict]:
    return [json.loads(x) for x in open(DATA / "texts" / f"{source}.jsonl", encoding="utf-8")]


def layout(source: str) -> dict:
    """Subjects and dates as (writers, texts); a writer's texts are neighbours in the file, oldest first."""
    r = rows_of(source)
    who = np.array([x["writer"] for x in r])
    k = int((who == who[0]).sum())
    assert (who.reshape(-1, k) == who.reshape(-1, k)[:, :1]).all() and len(set(who)) == len(who) // k
    day = [dt.date.fromisoformat(x["date"]).toordinal() if "-" in x["date"] else 0 for x in r]
    return {"subject": np.array([x["subject"] for x in r]).reshape(-1, k), "day": np.array(day).reshape(-1, k)}


def scores_of(source: str, tokens: int, detector: str) -> np.ndarray:
    name = next(p for p, d in PASSES.items() if detector in d)
    parts = [np.load(f) for f in sorted((DATA / "scores" / f"{source}_{tokens}" / name).glob("part_*.npz"))]
    return np.concatenate([p["scores"] for p in parts])[:, PASSES[name].index(detector)]


def load(fake: bool) -> dict:
    data = {"layout": {s: layout(s) for s in (*SOURCES, "reviews")}, "x": {}, "shift": {}}
    pairs = rows_of("pairs")
    which, ai = np.array([p["set"] for p in pairs]), np.array([p["ai"] for p in pairs]) == 1
    for d in DETECTORS:
        for s, l in data["layout"].items():
            shape = l["day"].shape
            if fake:
                rng, rho = rng_for("fake", d, s), FAKE_SHARE[d]
                x = rng.normal(0, rho ** 0.5, (shape[0], 1)) + rng.normal(0, (1 - rho) ** 0.5, shape)
                data["x"][d, s] = np.exp(x) if d == "radar" else x
            else:
                x = scores_of(s, 128, d)
                assert len(x) == shape[0] * shape[1], f"{s}: {len(x)} scores for {shape} texts"
                data["x"][d, s] = x.reshape(shape)
        p = rng_for("fake pairs", d).normal(0, 1, len(pairs)) + 2.0 * ai if fake else scores_of("pairs", 128, d)
        assert len(p) == len(pairs) and (ai[1::2]).all() and not ai[::2].any()
        data["shift"][d] = {t: (p[1::2] - p[::2])[which[::2] == t] for t in SETS}
    blogs = data["x"]["fast_detectgpt", "blogs"]
    data["blogs 256"] = (blogs + rng_for("fake 256").normal(0, 0.3, blogs.shape) if fake
                         else scores_of("blogs", 256, "fast_detectgpt").reshape(blogs.shape))
    return data


# ----------------------------------------------------------------------------------------------- one detector, one source
def rates(cal: np.ndarray, test: np.ndarray, ks) -> dict:
    """{(rule, k, alpha): share flagged}, the rules of measure.rules with the ranking done once."""
    zc, zt, out = M.normal_scores(cal, cal), M.normal_scores(cal, test), {}
    rho = M.writer_share(zc)
    for k in ks:
        sc, st = np.sort(zc[:, :k].sum(1)) / np.sqrt(k), zt[:, :k].sum(1) / np.sqrt(k)
        for a in ALPHAS:
            bar, top = norm.ppf(1 - a), int(np.ceil((len(sc) + 1) * (1 - a)))
            flags = (zt[:, 0] > bar, (zt[:, :k] > bar).any(1), st > bar, st / M.inflation(rho, k) > bar,
                     st > (sc[top - 1] if top <= len(sc) else np.inf))
            out.update({(r, k, a): float(f.mean()) for r, f in zip(RULES, flags)})
            out["predicted", k, a] = float(norm.sf(bar / M.inflation(rho, k)))
    return out


def halves(x: np.ndarray, rng, resample: bool = False):
    """Two random halves of the writers, each writer's texts in random order; optionally writers redrawn in each."""
    o, y, h = rng.permutation(len(x)), rng.permuted(x, axis=1), len(x) // 2
    a, b = o[:h], o[h:]
    if resample:
        a, b = rng.choice(a, len(a)), rng.choice(b, len(b))
    return y[a], y[b]


def redrawn_halves(x: np.ndarray, rng, splits: int):
    """One bootstrap sample of the writers, halved `splits` times; copies of a writer always share a half. Averaging
    over the halvings leaves the uncertainty from the choice of writers, not the luck of a single halving."""
    n = len(x)
    drawn = rng.integers(0, n, n)
    for _ in range(splits):
        first = np.zeros(n, bool)
        first[rng.permutation(n)[:n // 2]] = True
        y = rng.permuted(x[drawn], axis=1)
        yield y[first[drawn]], y[~first[drawn]]


def average(dicts) -> dict:
    dicts = list(dicts)
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def deal_p(x: np.ndarray, rng, size: dict) -> tuple[float, float]:
    """The primary test: p-value, and the mean share flagged when texts are dealt to writers at random."""
    def share(y):
        got = []
        for _ in range(size["deal_splits"]):
            cal, test = halves(y, rng)
            zt = M.normal_scores(cal, test)[:, :K]
            got.append((zt.sum(1) / np.sqrt(K) > norm.ppf(1 - ALPHAS[0])).mean())
        return np.mean(got)
    seen = share(x)
    null = np.array([share(rng.permutation(x.ravel()).reshape(x.shape)) for _ in range(size["deals"])])
    return float((1 + (null >= seen).sum()) / (len(null) + 1)), float(null.mean())


def share_boot(x: np.ndarray, rng, draws: int) -> np.ndarray:
    z = M.normal_scores(x, x)
    return np.array([M.writer_share(z[rng.integers(0, len(z), len(z))]) for _ in range(draws)])


def ever_crossed(cal, test, rho=None) -> dict:
    """{(test, alpha): share of writers whose likelihood ratio ever reached 1 / alpha}"""
    zt, rho = M.normal_scores(cal, test), max(M.writer_share(M.normal_scores(cal, cal)) if rho is None else rho, 0.0)
    return {(n, a): float((M.sequential(zt, r).max(1) >= np.log(1 / a)).mean())
            for n, r in (("plain", 0.0), ("with writer offset", rho)) for a in ALPHAS}


def in_order(x: np.ndarray, rng, resample=False):
    """Halves with each writer's texts left in the order they were written."""
    o, h = rng.permutation(len(x)), len(x) // 2
    a, b = o[:h], o[h:]
    if resample:
        a, b = rng.choice(a, len(a)), rng.choice(b, len(b))
    return x[a], x[b]


def cell(job) -> dict:
    """Questions 1-4 and 6 for one detector and source."""
    detector, source, x, size = job
    rng, ks = rng_for("cell", detector, source), [k for k in (2, 5, 10, 20) if k <= x.shape[1]]
    mean = average(rates(*halves(x, rng), ks) for _ in range(size["splits"]))
    boot = [average(rates(*h, ks) for h in redrawn_halves(x, rng, size["deal_splits"])) for _ in range(size["boot"])]
    keys = list(mean)
    draws = np.array([[b[k] for k in keys] for b in boot])
    p, dealt = deal_p(x, rng, size)
    z, rho = M.normal_scores(x, x), share_boot(x, rng, size["boot"])
    seq = average(ever_crossed(*in_order(x, rng)) for _ in range(size["splits"]))
    seq_boot = [ever_crossed(*in_order(x, rng, True)) for _ in range(size["boot"] // 2)]
    dealt_seq = average(ever_crossed(*in_order(rng.permutation(x.ravel()).reshape(x.shape), rng))
                        for _ in range(size["splits"]))
    return {"detector": detector, "source": source, "p": p, "flagged if dealt at random": dealt,
            "writer share": {"value": M.writer_share(z), "ci": interval(rho)},
            "rates": {str(k): {str(a): {r: {"value": mean[r, k, a], "ci": interval(draws[:, keys.index((r, k, a))])}
                                        for r in (*RULES, "predicted")} for a in ALPHAS} for k in ks},
            "worth": {str(k): worth(z, k, rng) for k in ks},
            "sequential": {f"{n} {a}": {"value": seq[n, a], "ci": interval([b[n, a] for b in seq_boot]),
                                        "dealt at random": dealt_seq[n, a]} for n, a in seq},
            "_draws": {r: draws[:, keys.index((r, K, ALPHAS[0]))].tolist() for r in RULES}}


def worth(z: np.ndarray, k: int, rng) -> dict:
    """Question 6: how many independent texts k texts by one writer are worth, seen and implied by the share."""
    seen = [k / (rng.permuted(z, axis=1)[:, :k].sum(1) / np.sqrt(k)).var() * z.var() for _ in range(50)]
    return {"seen": float(np.mean(seen)), "implied": k / M.inflation(M.writer_share(z), k) ** 2}


# ----------------------------------------------------------------------------------------------------- decisions
def holm(p: list[float]) -> list[float]:
    order, out, worst = np.argsort(p), [0.0] * len(p), 0.0
    for i, j in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - i) * p[j]))
        out[j] = worst
    return out


def decide(cells: list[dict]) -> dict:
    for c, p in zip(cells, holm([c["p"] for c in cells])):
        r = c["rates"][str(K)][str(ALPHAS[0])]
        c["p after Holm"], c["rejects"] = p, p <= 0.05
        c["small"] = r["combined"]["value"] < 2 * ALPHAS[0]
        c["prediction inside"] = r["combined"]["ci"][0] <= r["predicted"]["value"] <= r["combined"]["ci"][1]
    n = sum(c["rejects"] for c in cells)
    spread = (all(sum(c["rejects"] for c in cells if c["source"] == s) >= 2 for s in SOURCES)
              and all(sum(c["rejects"] for c in cells if c["detector"] == d) >= 2 for d in DETECTORS))
    restored = {}
    for d in DETECTORS:
        mine = [c for c in cells if c["detector"] == d]
        restored[d] = {}
        for rule in RULES:
            value = float(np.mean([c["rates"][str(K)][str(ALPHAS[0])][rule]["value"] for c in mine]))
            lo, hi = interval(np.mean([c["_draws"][rule] for c in mine], axis=0))
            restored[d][rule] = {"value": value, "ci": [lo, hi], "restored": lo <= ALPHAS[0] <= hi and hi < 0.02}
    inside = sum(c["prediction inside"] for c in cells)
    return {"cells that reject": n, "cells small": sum(c["small"] for c in cells),
            "1": "general" if n >= 9 and spread else "depends on detector or source" if n else "not found",
            "2": {"inside": inside, "supported": inside >= 10}, "3": restored}


# -------------------------------------------------------------------------------------------- the other questions
def reviews(x: np.ndarray, rng) -> dict:
    """Question 4 on 61 long records, each writer judged against the other 60."""
    n, out = len(x), {}
    hit = {(t, a): np.zeros((n, x.shape[1]), bool) for t in ("plain", "with writer offset") for a in ALPHAS}
    for i in range(n):
        cal = np.delete(x, i, 0)
        rho, z = max(M.writer_share(M.normal_scores(cal, cal)), 0.0), M.normal_scores(cal, x[i:i + 1])
        for t, r in (("plain", 0.0), ("with writer offset", rho)):
            top = np.maximum.accumulate(M.sequential(z, r)[0])
            for a in ALPHAS:
                hit[t, a][i] = top >= np.log(1 / a)
    for (t, a), h in hit.items():
        m = int(h[:, -1].sum())
        out[f"{t} {a}"] = {"writers flagged": m, "of": n, "ci": [
            float(beta.ppf(0.025, m, n - m + 1)) if m else 0.0, float(beta.ppf(0.975, m + 1, n - m)) if m < n else 1.0],
            "by texts": {str(k): float(h[:, k - 1].mean()) for k in (5, 10, 20, 50, 100, 200)}}
    z = M.normal_scores(x, x)
    return {"sequential": out, "writer share": {"value": M.writer_share(z), "ci": interval(share_boot(x, rng, 2000))},
            "worth": {str(k): worth(z, k, rng) for k in (2, 5, 10, 20, 50, 100, 200)}}


def own_history(z: np.ndarray, rho: float, known: int = 5, judged: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Question 5: the judged texts' combined score, without and with the writer's shrunken offset from known texts."""
    rho = max(rho, 0.0)
    offset = known * rho / (1 + (known - 1) * rho) * z[:, :known].mean(1)
    left = rho * (1 - rho) / (1 + (known - 1) * rho)                          # offset variance still unknown
    s = z[:, known:known + judged].sum(1)
    return s / np.sqrt(judged) / M.inflation(rho, judged), (s - judged * offset) / np.sqrt(
        judged * (1 - rho) + judged ** 2 * left)


def power(x: np.ndarray, shifts: dict, rng, size: dict) -> dict:
    """Missed cheaters on the abstracts: raw scores raised by a real human-to-AI change on all or half of the texts."""
    out = {}
    for name, shift in shifts.items():
        for share in (1.0, 0.5):
            got = []
            for i in range(size["boot"] // 2):
                cal, test = halves(x, rng, resample=True)
                ai = np.zeros(test.shape, bool)
                ai[:, :round(K * share)] = True
                ai = rng.permuted(ai, axis=1)
                cheat = test + np.where(ai, rng.choice(shift, test.shape), 0.0)
                r = {f"{rule}, own bar": v for (rule, k, a), v in rates(cal, cheat, [K]).items()
                     if a == ALPHAS[0] and rule != "predicted"}
                zc, zt = M.normal_scores(cal, cal), M.normal_scores(cal, cheat)
                rho = M.writer_share(zc)
                top = int(np.ceil((len(zc) + 1) * (1 - ALPHAS[0]))) - 1       # bar set on honest writers: equal rates
                equal = lambda c, t: float((t > np.sort(c)[top]).mean())      # noqa: E731
                r["first text, equal rate"] = equal(zc[:, 0], zt[:, 0])
                r["highest text, equal rate"] = equal(zc.max(1), zt.max(1))
                r["combined, equal rate"] = equal(zc.sum(1), zt.sum(1))
                r["sequential with writer offset, equal rate"] = equal(*(M.sequential(v, max(rho, 0)).max(1)
                                                                         for v in (zc, zt)))
                known = np.where(np.arange(K) < 5, test, test + rng.choice(shift, test.shape) *
                                 (rng.random(test.shape) < share))           # known texts are the writer's own
                a, b = own_history(zc, rho), own_history(M.normal_scores(cal, known), rho)
                r["5 judged texts, equal rate"] = equal(a[0], b[0])
                r["5 judged texts and 5 known, equal rate"] = equal(a[1], b[1])
                got.append(r)
            out[f"{name}, {share:.0%} AI"] = {k: {"value": float(np.mean([g[k] for g in got])),
                                                  "ci": interval([g[k] for g in got])} for k in got[0]}
    return out


def history_false_flags(x: np.ndarray, rng, size: dict) -> dict:
    got = []
    for i in range(size["boot"] // 2):
        cal, test = halves(x, rng, resample=True)
        zc = M.normal_scores(cal, cal)
        a = own_history(M.normal_scores(cal, test), M.writer_share(zc))
        got.append([(v > norm.ppf(1 - ALPHAS[0])).mean() for v in a])
    return {n: {"value": float(np.mean(v)), "ci": interval(v)}
            for n, v in zip(("without history", "with history"), np.array(got).T)}


def pair_share(z: np.ndarray, allowed: np.ndarray) -> float:
    """Writer share from the allowed pairs of texts only. allowed: (writers, texts, texts)."""
    c = z - z.mean()
    return float((c[:, :, None] * c[:, None, :] * allowed).sum() / allowed.sum() / (c ** 2).mean())


def explanations(x: np.ndarray, l: dict, source: str, rng, draws: int) -> dict:
    z, n = M.normal_scores(x, x), len(x)

    def report(value, stat):
        return {"value": value, "ci": interval([stat(rng.integers(0, n, n)) for _ in range(draws)])}

    names, code = np.unique(l["subject"], return_inverse=True)
    code = code.reshape(z.shape)
    people = np.array([(code == i).any(1).sum() for i in range(len(names))])
    code = np.where(people[code] >= 20, code, len(names))                     # rare subjects are pooled
    total, count = (np.bincount(code.ravel(), w, len(names) + 1) for w in (z.ravel(), None))
    flat = z - (total / np.maximum(count, 1))[code]
    far = np.abs(l["day"][:, :, None] - l["day"][:, None, :]) >= 365
    order = np.argsort(z.mean(1))
    inner = slice(round(0.02 * n), n - round(0.02 * n))
    trimmed, raw = z[order[inner]], (x - x.mean()) / x.std()
    rho, k, normal = max(M.writer_share(z), 0.0), z.shape[1], []              # trimming lowers any share; by how much
    for _ in range(100):                                                      # if no writer were odd?
        y = rng.normal(0, rho ** 0.5, (n, 1)) + rng.normal(0, (1 - rho) ** 0.5, (n, k))
        normal.append(M.writer_share(y[np.argsort(y.mean(1))[inner]]))
    out = {"plan": report(M.writer_share(z), lambda i: M.writer_share(z[i])),
           "R1 subject means removed": report(M.writer_share(flat), lambda i: M.writer_share(flat[i])),
           "R1 false flags": average(rates(*halves(flat, rng), [K]) for _ in range(50))["combined", K, ALPHAS[0]],
           "R3 without the top and bottom 2% of writers": {
               "value": M.writer_share(trimmed), "if no writer were odd": interval(normal)},
           "R4 raw scores": report(M.writer_share(raw), lambda i: M.writer_share(raw[i]))}
    if source != "blogs":
        out["R2 texts a year or more apart"] = report(pair_share(z, far), lambda i: pair_share(z[i], far[i]))
        out["R2 pairs"] = int(far.sum() // 2)
    return out


def other_questions(job) -> dict:
    """Everything that is not a cell of questions 1-4, for one detector."""
    d, x, layouts, shifts, longer, size = job
    rng = rng_for("other", d)
    out = {"reviews": reviews(x["reviews"], rng), "power": power(x["abstracts"], shifts, rng, size),
           "history": {s: history_false_flags(x[s], rng, size) for s in SOURCES},
           "explanations": {s: explanations(x[s], layouts[s], s, rng, size["boot"] // 4) for s in SOURCES},
           "transfer": {f"{a} to {b}": {r: v for (r, k, q), v in rates(x[a], x[b], [K]).items() if q == ALPHAS[0]}
                        for a in SOURCES for b in SOURCES if a != b}}
    if longer is not None:
        z, w, n = M.normal_scores(x["blogs"], x["blogs"]), M.normal_scores(longer, longer), len(longer)
        draw = [M.writer_share(w[i]) - M.writer_share(z[i]) for i in (rng.integers(0, n, n) for _ in range(size["boot"]))]
        out["R5 share at 256 minus 128 tokens"] = {"value": M.writer_share(w) - M.writer_share(z), "ci": interval(draw)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--quick", action="store_true", help="few draws; only together with --fake")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.quick and not a.fake:
        raise SystemExit("--quick is for made-up scores only")
    size = {"splits": 20, "boot": 100, "deals": 99, "deal_splits": 3} if a.quick else FULL
    began, data = time.time(), load(a.fake)
    print(f"loaded after {time.time() - began:.0f} s", flush=True)
    jobs = [(d, s, data["x"][d, s], size) for d in DETECTORS for s in SOURCES]
    other = [(d, {s: data["x"][d, s] for s in data["layout"]}, data["layout"], data["shift"][d],
              data["blogs 256"] if d == "fast_detectgpt" else None, size) for d in DETECTORS]
    with ProcessPoolExecutor(a.workers) as pool:
        rest = [pool.submit(other_questions, j) for j in other]
        cells = list(pool.map(cell, jobs))
        print(f"questions 1 to 4 after {(time.time() - began) / 60:.1f} min", flush=True)
        rest = {d: r.result() for d, r in zip(DETECTORS, rest)}
    decisions = decide(cells)
    for c in cells:
        del c["_draws"]
    OUT.mkdir(exist_ok=True)
    f = OUT / ("fake.json" if a.fake else "results.json")
    f.write_text(json.dumps({"made up": a.fake, "size": size, "decisions": decisions, "cells": cells, "other": rest},
                            indent=1), encoding="utf-8")
    print(f"wrote {f.name} after {(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    main()
