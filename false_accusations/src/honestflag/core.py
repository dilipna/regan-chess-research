"""The measures. Scores are higher = more suspicious. Every person counts equally, however many items they have."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm

RULES = ("one item", "any item", "combined", "corrected by share", "corrected by people")


# --------------------------------------------------------------------------------------------- people of unequal size
class Groups:
    """Scores sorted by person: person i owns values[start[i] : start[i] + count[i]]."""

    def __init__(self, values: np.ndarray, count: np.ndarray):
        self.values, self.count = values, count
        self.start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(int)

    @classmethod
    def of(cls, scores, people) -> "Groups":
        scores, people = np.asarray(scores, float).ravel(), np.asarray(people).ravel()
        if len(scores) != len(people):
            raise ValueError(f"{len(scores)} scores but {len(people)} person labels")
        if not np.isfinite(scores).all():
            raise ValueError("scores contain missing or infinite values")
        _, who, count = np.unique(people, return_inverse=True, return_counts=True)
        return cls(scores[np.argsort(who, kind="stable")], count)

    def __len__(self) -> int:
        return len(self.count)

    @property
    def owner(self) -> np.ndarray:
        return np.repeat(np.arange(len(self)), self.count)

    def take(self, which: np.ndarray) -> "Groups":
        """The chosen people, repeats allowed."""
        count = self.count[which]
        first = np.repeat(self.start[which], count)
        inside = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        return Groups(self.values[first + inside], count)

    def shuffled(self, rng) -> "Groups":
        """Each person's items in random order."""
        return Groups(self.values[np.argsort(self.owner + rng.random(len(self.values)))], self.count)

    def dealt(self, rng) -> "Groups":
        """The same items handed to people at random: what the data would be if no person were unusual."""
        return Groups(rng.permutation(self.values), self.count)

    def mapped(self, f) -> "Groups":
        return Groups(f(self.values), self.count)

    def first(self, k: int) -> np.ndarray:
        """(people with at least k items, k)"""
        return self.values[self.start[self.count >= k][:, None] + np.arange(k)]


class Scale:
    """Turns a score into a standard normal value by its rank among honest items, each person weighing the same."""

    def __init__(self, honest: Groups):
        weight = np.repeat(1 / honest.count, honest.count)
        order = np.argsort(honest.values, kind="stable")
        self.sorted = honest.values[order]
        self.below = np.concatenate([[0], np.cumsum(weight[order])]) * len(order) / len(honest)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        low, high = (self.below[np.searchsorted(self.sorted, x, side)] for side in ("left", "right"))
        return norm.ppf(((low + high) / 2 + 0.5) / (len(self.sorted) + 1))


def _table(honest: Groups, size: int) -> np.ndarray:
    """Scale for scores already replaced by their ranks 0 .. size-1: the normal value of every rank, without sorting."""
    at = np.cumsum(np.bincount(honest.values, np.repeat(1 / honest.count, honest.count), size))
    n = len(honest.values)
    at = at * n / len(honest)
    return norm.ppf(((np.concatenate([[0], at[:-1]]) + at) / 2 + 0.5) / (n + 1))


def _share(z: Groups) -> float:
    many = z.count >= 2
    if not many.any():
        raise ValueError("no person has two or more items, so nothing can be said about people")
    z = z.take(np.flatnonzero(many))
    n = z.count
    c = z.values - (np.add.reduceat(z.values, z.start) / n).mean()
    total, squares = np.add.reduceat(c, z.start), np.add.reduceat(c * c, z.start)
    return float(((total ** 2 - squares) / (n * (n - 1))).mean() / (squares / n).mean())


def person_share(scores, people) -> float:
    """Share of the variance of one honest item's score that belongs to the person (0 = none, 1 = all)."""
    g = Groups.of(scores, people)
    return _share(g.mapped(Scale(g)))


def worth(share: float, k: int) -> float:
    """How many independent items k items by one person are worth. Never more than 1 / share."""
    return k / (1 + (k - 1) * max(share, 0.0))


# --------------------------------------------------------------------------------------------------------- the audit
def _rates(cal: Groups, test: Groups, ks, alpha: float, size: int, guilty: Groups | None = None) -> dict:
    """{(rule, k): share of test people flagged}; ("caught", rule, k) for guilty people. Scores are given as ranks."""
    scale = _table(cal, size).__getitem__
    zc, bar, out = cal.mapped(scale), norm.ppf(1 - alpha), {}
    rho = _share(zc)
    sets = [((), test.mapped(scale))] + ([(("caught",), guilty.mapped(scale))] if guilty is not None else [])
    for k in ks:
        reference = np.sort(zc.first(k).sum(1)) / np.sqrt(k)
        top = int(np.ceil((len(reference) + 1) * (1 - alpha)))
        people_bar = reference[top - 1] if top <= len(reference) else np.inf
        spread = np.sqrt(k / worth(rho, k))
        for tag, z in sets:
            each = z.first(k)
            s = each.sum(1) / np.sqrt(k)
            flags = (each[:, 0] > bar, (each > bar).any(1), s > bar, s / spread > bar, s > people_bar)
            out.update({(*tag, r, k): float(f.mean()) if len(f) else np.nan for r, f in zip(RULES, flags)})
    return out


def _halves(g: Groups, rng):
    o, h = rng.permutation(len(g)), len(g) // 2
    return g.take(o[:h]).shuffled(rng), g.take(o[h:]).shuffled(rng)


def _redrawn(g: Groups, rng, times: int):
    """One resample of the people, halved several times; copies of a person always share a half."""
    n = len(g)
    drawn = rng.integers(0, n, n)
    for _ in range(times):
        side = np.zeros(n, bool)
        side[rng.permutation(n)[:n // 2]] = True
        yield g.take(drawn[side[drawn]]).shuffled(rng), g.take(drawn[~side[drawn]]).shuffled(rng)


def _mean(dicts) -> dict:
    dicts = list(dicts)
    return {k: float(np.nanmean([d[k] for d in dicts])) for k in dicts[0]}


@dataclass
class Audit:
    alpha: float
    people: int
    items: int
    share: float
    share_ci: tuple[float, float]
    p: float                                     # are people really different? (items dealt to people at random)
    checks: list[int]
    people_at: dict[int, int]
    flagged: dict[int, dict[str, float]]         # honest people flagged after k checks, by rule
    flagged_ci: dict[int, dict[str, tuple[float, float]]]
    worth: dict[int, float]
    caught: dict[int, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ceiling(self) -> float:
        """The most independent items any amount of evidence on one person can be worth."""
        return 1 / self.share if self.share > 0 else float("inf")

    def to_dict(self) -> dict:
        ceiling = self.ceiling
        return {**asdict(self), "ceiling": ceiling if np.isfinite(ceiling) else None}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1)


def audit(scores, people, guilty=None, alpha: float = 0.01, checks=(1, 2, 5, 10, 20), splits: int = 100,
          boot: int = 300, deals: int = 499, seed: int = 0) -> Audit:
    """Audit a detector on honest items.

    scores, people   one entry per honest item; higher scores are more suspicious
    guilty           optional (scores, people) of items that should be flagged, to see what each correction costs
    alpha            the false-alarm rate the detector promises for a single item
    checks           numbers of items per person to look at
    """
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must lie between 0 and 0.5")
    g, rng = Groups.of(scores, people), np.random.default_rng(seed)
    if len(g) < 20:
        raise ValueError(f"only {len(g)} people; an audit of people needs at least 20, and hundreds to be useful")
    share, notes = _share(g.mapped(Scale(g))), []
    ks = [k for k in sorted(set(checks)) if (g.count >= k).sum() >= 20]
    left = [k for k in sorted(set(checks)) if k not in ks]
    if left:
        notes.append(f"fewer than 20 people have {left[0]} or more items, so those numbers of checks are left out")
    # each half must hold at least 1/alpha - 1 people for the people-based bar to exist
    short = [k for k in ks if (g.count >= k).sum() / 2 < 1 / alpha]
    if short:
        notes.append(f"too few people with {short[0]} or more items to set a {alpha:.1%} bar from people; "
                     f"'corrected by people' flags hardly anyone there")
    if len({int((g.count >= k).sum()) for k in ks}) > 1:
        notes.append("people have different numbers of items, so rows with more checks describe fewer people")
    bad = Groups.of(*guilty) if guilty is not None else None
    # only the order of the scores matters, so ranks can stand in for them
    values, rank = np.unique(np.concatenate([g.values, bad.values if bad else []]), return_inverse=True)
    size, ranked = len(values), Groups(rank[:len(g.values)], g.count)
    bad = Groups(rank[len(g.values):], bad.count) if bad else None

    mean = _mean(_rates(*_halves(ranked, rng), ks, alpha, size, bad and bad.shuffled(rng)) for _ in range(splits))
    draws = [_mean(_rates(*h, ks, alpha, size) for h in _redrawn(ranked, rng, 5)) for _ in range(boot)]
    z = g.mapped(Scale(g))
    shares = [_share(z.take(rng.integers(0, len(z), len(z)))) for _ in range(boot)]
    dealt = [_share(z.dealt(rng)) for _ in range(deals)]

    def ci(x):
        return tuple(np.nanpercentile(x, [2.5, 97.5]).tolist())
    return Audit(alpha, len(g), len(g.values), share, ci(shares), (1 + sum(d >= share for d in dealt)) / (deals + 1),
                 ks, {k: int((g.count >= k).sum()) for k in ks},
                 {k: {r: mean[r, k] for r in RULES} for k in ks},
                 {k: {r: ci([d[r, k] for d in draws]) for r in RULES} for k in ks},
                 {k: worth(share, k) for k in ks},
                 {k: {r: mean["caught", r, k] for r in RULES} for k in ks} if bad else {}, notes)


# ------------------------------------------------------------------------------------------------- judging one person
@dataclass
class Verdict:
    flagged: bool
    p: float                    # chance that an honest person looks at least this suspicious
    p_naive: float              # the same if people were all alike, as most detectors assume
    items: int
    worth: float                # independent items this evidence is worth
    basis: str                  # "people" (compared with honest people) or "share" (the variance formula)


class Guard:
    """Judges a person on all of their items, allowing for honest people who always look a little suspicious.

    Decide how many items to look at before looking. Checking again after every new item is a different procedure
    and raises the false-alarm rate."""

    def __init__(self, scores, people):
        self.honest = Groups.of(scores, people)
        self.scale = Scale(self.honest)
        self.z = self.honest.mapped(self.scale)
        self.share = _share(self.z)

    def check(self, scores, alpha: float = 0.01) -> Verdict:
        z = self.scale(np.asarray(scores, float).ravel())
        k = len(z)
        if not k or not np.isfinite(z).all():
            raise ValueError("need at least one score, none missing")
        s, w = z.sum() / np.sqrt(k), worth(self.share, k)
        reference = self.z.first(k).sum(1) / np.sqrt(k)
        by_people = len(reference) + 1 >= 1 / alpha
        p = ((1 + (reference >= s).sum()) / (len(reference) + 1) if by_people else norm.sf(s / np.sqrt(k / w)))
        return Verdict(bool(p <= alpha), float(p), float(norm.sf(s)), k, w, "people" if by_people else "share")
