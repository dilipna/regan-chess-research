"""Run every analysis of PREREGISTRATION.md on the collected data and write results/results.json.

Only aggregates are written; no username, player identifier or game identifier leaves the data folder."""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

import stats as S
import validity as V
from common import DATA, ELIGIBLE_CP, ELO_OFFSETS, player_files, seed_for

OUT = Path(__file__).resolve().parent / "results"
GAINS = (50, 100, 200, 400)
TEST_GAINS = (100, 200, 400)
TEST_GAMES = (4, 10, 20)
ALPHAS = (0.01, 0.05)
KINDS = ("tilt", "random engine", "critical moments")


def rng_for(*name):
    return np.random.default_rng(seed_for("analysis", *name))


# ------------------------------------------------------------------------------------------------------- loading
def win(cp):
    return 1.0 / (1.0 + np.exp(-0.00368208 * cp))


def load_values(path: Path) -> dict:
    """position id -> (moves, centipawns), eligible positions only."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["cp"] and abs(max(r["cp"].values())) <= ELIGIBLE_CP:
                out[r["id"]] = (" ".join(r["cp"]), np.fromiter(r["cp"].values(), np.int32))
    return out


def seconds(game) -> tuple[float, int, int]:
    base, inc = (int(x) for x in game["time_control"].split("+"))
    first = game["clocks"][0 if game["color"] == "white" else 1]
    return (first if first else base), base, inc


def load():
    players = player_files()
    values = load_values(DATA / "sf.jsonl")
    maia = {}
    with open(DATA / "maia.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            maia[r["key"]] = r["positions"]

    meta, rows, white_games = [], [], []                 # one per player-game; one per scored decision
    day_count = 0
    for i, p in enumerate(players):
        last_day = None
        for g in sorted(p["games"], key=lambda g: (g["date"], g["time"])):
            if g["date"] != last_day:
                day_count, last_day = day_count + 1, g["date"]
            start, base, inc = seconds(g)
            white = g["color"] == "white"
            white_games.append(white)
            meta.append((i, day_count - 1,
                         dt.datetime.strptime(f"{g['date']} {g['time']}", "%Y.%m.%d %H:%M:%S").timestamp(),
                         g["white_elo"] if white else g["black_elo"], np.log((start + 40 * inc) / 600.0),
                         p["group"] == "flagged", base + 40 * inc >= 1500, g["rating_diff"] or 0))
            key = f"{p['pid']}|{g['gid']}"
            if key not in maia:
                raise SystemExit(f"no model probabilities for {key}; the collection is not finished")
            for pos in maia[key]:
                ply = pos["ply"]
                hit = values.get(f"{g['gid']}|{ply}")
                if hit is None:
                    continue
                before = g["clocks"][ply - 2] if ply >= 2 and g["clocks"][ply - 2] is not None else start
                rows.append((len(meta) - 1, pos, hit, g["moves_uci"][ply], np.log((before + 1) / (start + 1)),
                             f"{g['gid']}|{ply}"))

    N = len(rows)
    K = max(len(r[2][1]) for r in rows)
    logm = {o: np.zeros((N, K), np.float32) for o in ELO_OFFSETS}
    W, legal = np.zeros((N, K), np.float32), np.zeros((N, K), bool)
    J = np.zeros(N, np.int32)
    for n, (_, pos, (names, cp), played, _, _) in enumerate(rows):
        moves = pos["moves"].split()
        value = dict(zip(names.split(), cp))
        if set(moves) != set(value):
            raise SystemExit(f"move lists differ at {rows[n][5]}")
        m = len(moves)
        legal[n, :m] = True
        W[n, :m] = win(np.array([value[x] for x in moves], float))
        J[n] = moves.index(played)
        for o in ELO_OFFSETS:
            probs = np.frombuffer(base64.b64decode(pos[f"p{o}"]), "<f4")
            logm[o][n, :m] = np.log(np.clip(probs, 1e-9, None))
    dec = S.Decisions(logm, W, legal, J, np.array([r[0] for r in rows]), np.array([r[4] for r in rows]))
    cols = [np.array(c) for c in zip(*meta)]
    games = S.Games(*cols)
    games.white = np.array(white_games)
    return dec, games, [p["pid"] for p in players], [r[5] for r in rows]


# ------------------------------------------------------------------------------------------------------ helpers
def reindex(x):
    return np.unique(x, return_inverse=True)[1]


def interval(x):
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]


class Sample:
    """Per-game sums of one fit, restricted to a set of player-games."""

    def __init__(self, dec, games, fit, mask):
        G = len(games.player)
        ones = np.ones(len(dec.J))
        self.idx = np.flatnonzero(mask)
        self.T = S.per_game(fit.d, dec.game, G)[self.idx]
        self.V = S.per_game(fit.v, dec.game, G)[self.idx]
        self.n = S.per_game(ones, dec.game, G)[self.idx]
        self.player = reindex(games.player[self.idx])
        self.day = reindex(games.day[self.idx])
        self.P = int(self.player.max()) + 1
        self.sums = S.player_sums(self.T, self.V, self.n, self.player, self.day, self.P)

    def components(self, draws=10_000, name="boot"):
        point = S.components(self.sums.sum(0))
        boot = S.components(S.bootstrap_weights(self.P, draws, rng_for(name)) @ self.sums)
        return {k: {"variance": float(point[k]), "sd": float(np.sqrt(max(point[k], 0))),
                    "variance_ci": interval(boot[k]),
                    "sd_ci": [float(np.sqrt(max(x, 0))) for x in interval(boot[k])]} for k in point}


def adjusted_variance(V, n, n_day_sq, n_game_sq, comp):
    u, d, g = (max(comp[k]["variance"], 0.0) for k in ("persistent", "day", "game"))
    return V + u * n ** 2 + d * n_day_sq + g * n_game_sq


# --------------------------------------------------------------------------------------------------- analyses
def primary(dec, games, fit, sample, results):
    comp = sample.components()
    stratum = (games.rating[sample.idx] // 200).astype(int) * 2 + games.classical[sample.idx]
    p_value = S.permutation_test(sample.T, sample.n, sample.player, sample.day, stratum, rng_for("perm"))

    honest_rows = ~games.flagged[dec.game]
    loss = np.where(dec.legal, dec.W, -np.inf).max(1) - dec.W[np.arange(len(dec.J)), dec.J]
    index = np.zeros(int(games.player.max()) + 1, int)
    index[games.player[sample.idx]] = sample.player
    pl = index[games.player[dec.game][honest_rows]]       # same player numbering as the components
    n_p = np.bincount(pl, minlength=sample.P).astype(float)
    safe = np.maximum(n_p, 1.0)
    loss_p = np.bincount(pl, loss[honest_rows], sample.P) / safe
    rating_p = np.bincount(pl, games.rating[dec.game][honest_rows], sample.P) / safe
    v_p = np.bincount(pl, fit.v[honest_rows], sample.P)
    games_p = np.bincount(sample.player, sample.n > 0, sample.P)

    def slope(w):
        x = rating_p - (w * n_p) @ rating_p / (w @ n_p)
        return (w * n_p * x) @ loss_p / ((w * n_p) @ (x * x))

    weights = S.bootstrap_weights(sample.P, 10_000, rng_for("joint"))
    boot_comp = S.components(weights @ sample.sums)
    boot_slope = np.array([slope(w) for w in weights])
    boot_v = (weights @ v_p) / (weights @ n_p)
    boot_n = (weights @ n_p) / (weights @ games_p)
    slope0 = slope(np.ones(sample.P))
    v0, n0 = v_p.sum() / n_p.sum(), n_p.sum() / games_p.sum()
    point = {k: comp[k]["variance"] for k in comp}

    floor, needed = {}, {}
    for label, z in S.Z_LEVELS.items():
        sd = z * np.sqrt(max(point["persistent"], 0))
        boot_sd = z * np.sqrt(np.maximum(boot_comp["persistent"], 0))
        floor[label] = {"win_probability_per_move": float(sd), "rating_points": float(sd / -slope0),
                        "rating_points_ci": interval(boot_sd / -boot_slope)}
        for points in (*GAINS, 800):
            G = S.games_needed(points * -slope0, z, point, v0, n0)
            Gb = S.games_needed(points * -boot_slope, z, boot_comp, boot_v, boot_n)
            lo, hi = (float(np.quantile(Gb, q, method="nearest")) for q in (0.025, 0.975))
            naive = z ** 2 * v0 / n0 / (points * -slope0) ** 2
            needed.setdefault(label, {})[points] = {
                "games": float(G), "games_ci": [lo, hi], "moves": float(G * n0),
                "share_of_draws_impossible": float(np.mean(np.isinf(Gb))),
                "games_if_moves_were_independent_and_players_alike": float(naive)}

    results["primary"] = {
        "components_per_move": comp, "permutation_p_persistent": p_value,
        "persistent_detected": comp["persistent"]["variance_ci"][0] > 0,
        "slope_loss_per_rating_point": float(slope0), "slope_ci": interval(boot_slope),
        "persistent_sd_in_rating_points": float(comp["persistent"]["sd"] / -slope0),
        "mean_move_variance_under_model": float(v0), "scored_moves_per_game": float(n0),
        "floor": floor, "games_needed": needed}
    return comp, slope0


def false_flags(sample, comp, days, results):
    """Share of honest players above textbook thresholds as more of their games are pooled."""
    T = S.day_table(sample.T, sample.player, sample.day, sample.P, days)
    V = S.day_table(sample.V, sample.player, sample.day, sample.P, days)
    n = S.day_table(sample.n, sample.player, sample.day, sample.P, days)
    nd2 = n ** 2
    ng2 = S.day_table(sample.n ** 2, sample.player, sample.day, sample.P, days)
    out = {}
    for G in (2, 4, 10, 20):
        sub = S.day_subsets(days, G // 2, 200, rng_for("flags", G)).T
        t, v, m = T @ sub, V @ sub, n @ sub
        naive = t / np.sqrt(np.maximum(v, 1e-12))
        adj = t / np.sqrt(np.maximum(adjusted_variance(v, m, nd2 @ sub, ng2 @ sub, comp), 1e-12))
        out[G] = {label: {"naive": float(np.mean(naive > z)), "adjusted": float(np.mean(adj > z))}
                  for label, z in (("z>2.326 (1%)", 2.326), ("z>3.090 (0.1%)", 3.09))}
        out[G]["naive_sd"], out[G]["adjusted_sd"] = float(naive.std()), float(adj.std())
    results["false_flags_by_games"] = out


def cheaters(dec, fit, honest_rows, slope):
    """Move distributions of the simulated cheaters on the honest players' positions."""
    p, W, legal, E = (x[honest_rows] for x in (fit.p, dec.W, dec.legal, fit.E))
    out = {}
    for kind in KINDS:
        for points in GAINS:
            out[f"{kind} +{points}"] = (kind, points, S.cheater(kind, points * -slope, p, W, legal, E))
    for o in ELO_OFFSETS[1:]:
        q = fit.stronger[o][honest_rows]
        out[f"human-like engine +{o}"] = ("human-like engine", S.gain(q, W, E) / -slope, q)
    return p, W, legal, E, out


def describe_cheaters(dec, p, W, legal, E, J, table, slope, results):
    n = np.arange(len(J))
    onehot, best = S.best_moves(p, W, legal)
    honest_match = float(best[n, J].mean())
    rows = {}
    for name, (kind, points, q) in table.items():
        kl = np.where(q > 0, q * np.log(np.where(q > 0, q, 1.0) / np.clip(p, 1e-30, None).astype(float)), 0.0).sum(1)
        out = S.Coupling(p, q, J).sample(rng_for("describe", name))
        rows[name] = {"kind": kind, "gain_rating_points_model": float(points),
                      "gain_rating_points_on_real_moves": float((W[n, out] - W[n, J]).mean() / -slope),
                      "share_of_moves_changed": float(0.5 * np.abs(q - p).sum(1).mean()),
                      "engine_match_model": float((q * best).sum(1).mean()),
                      "engine_match_on_real_moves": float(best[n, out].mean()),
                      "kl_nats_per_move": float(kl.mean())}
    results["cheaters"] = {"honest_engine_match": honest_match, "strategies": rows}


def power_with_interval(honest, cheat, alpha, weights):
    """honest (P, S), cheat (P, S*R): power at the honest (1-alpha) quantile, with a player bootstrap."""
    P, S_ = honest.shape
    order = np.argsort(honest, axis=None)
    values, owner = honest.ravel()[order], np.repeat(np.arange(P), S_)[order]
    cum = np.cumsum(weights[:, owner], axis=1)
    thresholds = values[np.minimum((cum < (1 - alpha) * cum[:, -1:]).sum(1), len(values) - 1)]
    ordered = np.sort(cheat, axis=1)
    above = np.stack([1 - np.searchsorted(row, thresholds, side="right") / len(row) for row in ordered])
    boot = (weights * above.T).sum(1) / weights.sum(1)
    point = float(np.mean(cheat > np.quantile(honest, 1 - alpha)))
    return {"power": point, "ci": interval(boot)}


def compare_tests(dec, games, sample, p, W, legal, E, J, table, honest_rows, days, results, reps):
    row_game = reindex(dec.game[honest_rows])
    keep = np.isin(sample.idx, np.unique(dec.game[honest_rows]))
    game_slot = np.flatnonzero(keep)                      # honest games that have scored moves
    player, day = sample.player, sample.day
    n_games = len(sample.idx)

    def table_of(row_values):
        full = np.zeros(n_games)
        full[game_slot] = np.bincount(row_game, row_values)
        return S.day_table(full, player, day, sample.P, days)

    n = np.arange(len(J))
    _, best = S.best_moves(p, W, legal)
    pbest = (p * best).sum(1)
    wmax = np.where(legal, W, -np.inf).max(1)
    rating = games.rating[dec.game][honest_rows]
    band = np.clip((rating // 200).astype(int), 5, 13)
    loss = wmax - W[n, J]
    mu = np.array([loss[band == b].mean() if (band == b).any() else loss.mean() for b in range(14)])[band]
    var = np.array([loss[band == b].var() if (band == b).any() else loss.var() for b in range(14)])[band]
    centre = float((W[n, J] - E).mean())

    scale = {"value": table_of((p * (W - E[:, None]) ** 2).sum(1)),
             "engine match": table_of(pbest * (1 - pbest)),
             "average loss, no position model": table_of(var)}

    def numerators(moves, q):
        out = {"value": table_of(W[n, moves] - E - centre),
               "engine match": table_of(best[n, moves] - pbest),
               "average loss, no position model": table_of(mu - (wmax - W[n, moves]))}
        if q is not None:
            out["likelihood ratio (cheater known)"] = table_of(
                np.log(np.clip(q[n, moves], 1e-12, None) / np.clip(p[n, moves], 1e-12, None)))
        return out

    weights = S.bootstrap_weights(sample.P, 1000, rng_for("power"))
    out = {}
    names = [k for k, (kind, points, _) in table.items() if kind == "human-like engine" or points in TEST_GAINS]
    for name in names:
        kind, _, q = table[name]
        lr_q = 0.95 * q + 0.05 * p                        # a cheater never follows a rule perfectly
        coupling = S.Coupling(p, q, J)
        rng = rng_for("power", name)
        honest_num = numerators(J, lr_q)
        cheat_num = [numerators(coupling.sample(rng), lr_q) for _ in range(reps)]
        out[name] = {}
        for G in TEST_GAMES:
            sub = S.day_subsets(days, G // 2, 30, rng_for("subsets", G)).T
            entry = {}
            for test, num in honest_num.items():
                if test in scale:
                    root = np.sqrt(np.maximum(scale[test] @ sub, 1e-12))
                else:
                    root = 1.0
                h = (num @ sub) / root
                c = np.concatenate([(x[test] @ sub) / root for x in cheat_num], axis=1)
                entry[test] = {f"{int(a * 100)}%": power_with_interval(h, c, a, weights) for a in ALPHAS}
            out[name][G] = entry
        print(f"  tests compared: {name}", flush=True)
    results["tests_compared"] = out


def history(sample, comp, table, p, W, E, J, honest_rows, dec, days, results, reps):
    half = days // 2
    u, d, g = (max(comp[k]["variance"], 0.0) for k in ("persistent", "day", "game"))

    def halves(x):
        t = S.day_table(x, sample.player, sample.day, sample.P, days)
        return t[:, :half].sum(1), t[:, half:].sum(1)

    Th, Tt = halves(sample.T)
    Vh, Vt = halves(sample.V)
    nh, nt = halves(sample.n)
    nd2 = S.day_table(sample.n, sample.player, sample.day, sample.P, days) ** 2
    ngh, ngt = halves(sample.n ** 2)
    ndh, ndt = nd2[:, :half].sum(1), nd2[:, half:].sum(1)
    nh_, nt_ = np.maximum(nh, 1.0), np.maximum(nt, 1.0)
    noise = (Vh + d * ndh + g * ngh) / nh_ ** 2
    shrink = u / (u + noise) if u > 0 else np.zeros_like(noise)
    offset = shrink * Th / nh_

    def with_history(t):
        return (t - nt * offset) / np.sqrt(np.maximum(Vt + nt_ ** 2 * u * (1 - shrink) + d * ndt + g * ngt, 1e-12))

    def without(t):
        return t / np.sqrt(np.maximum(Vt + u * nt ** 2 + d * ndt + g * ngt, 1e-12))

    row_game = reindex(dec.game[honest_rows])
    game_slot = np.flatnonzero(np.isin(sample.idx, np.unique(dec.game[honest_rows])))
    n = np.arange(len(J))
    centre = float((W[n, J] - E).mean())
    out = {"test_games_per_player": 2 * half, "mean_shrinkage": float(np.mean(shrink)),
           "honest_sd": {"with history": float(with_history(Tt).std()), "rating only": float(without(Tt).std())},
           "power": {}}
    weights = S.bootstrap_weights(sample.P, 1000, rng_for("history"))
    for name, (kind, points, q) in table.items():
        if kind != "tilt" or points not in (100, 200, 400):
            continue
        coupling, rng = S.Coupling(p, q, J), rng_for("history", name)
        cheat_t = []
        for _ in range(reps):
            full = np.zeros(len(sample.idx))
            full[game_slot] = np.bincount(row_game, W[n, coupling.sample(rng)] - E - centre)
            cheat_t.append(halves(full)[1])
        cheat_t = np.stack(cheat_t, axis=1)
        out["power"][name] = {}
        for label, stat in (("with history", with_history), ("rating only", without)):
            h = stat(Tt)[:, None]
            c = np.stack([stat(cheat_t[:, r]) for r in range(reps)], axis=1)
            out["power"][name][label] = {f"{int(a * 100)}%": power_with_interval(h, c, a, weights) for a in ALPHAS}
    results["player_history"] = out


def sensitivity(dec, games, fit, fold, ids, results):
    honest = ~games.flagged
    out = {}
    clock_fit = S.cross_fit(dec, games, fold, clock=True)
    out["clock-aware model"] = Sample(dec, games, clock_fit, honest).components(name="clock")
    raw_fit = S.cross_fit(dec, games, fold, calibrate=False)
    out["uncalibrated Maia"] = Sample(dec, games, raw_fit, honest).components(name="raw")
    P = int(games.player.max()) + 1
    lo, hi = np.full(P, np.inf), np.full(P, -np.inf)
    np.minimum.at(lo, games.player, games.rating)
    np.maximum.at(hi, games.player, games.rating)
    drift = np.bincount(games.player, np.abs(games.rating_diff)) / np.bincount(games.player)
    stable = ((hi - lo <= 150) & (drift <= 12))[games.player]
    out["stable ratings only"] = Sample(dec, games, fit, honest & stable).components(name="stable")
    out["stable ratings only"]["players"] = int(len(np.unique(games.player[honest & stable])))
    out["flagged players included"] = Sample(dec, games, fit, np.ones(len(games.player), bool)).components(name="all")
    for label, mask in (("rapid games only", ~games.classical), ("classical games only", games.classical)):
        if mask[honest].mean() > 0.1:
            out[label] = Sample(dec, games, fit, honest & mask).components(name=label)

    path = DATA / "sf_check.jsonl"
    if path.exists():
        deep = load_values(path)
        where = {key: i for i, key in enumerate(ids)}
        a, b = [], []
        out["depth 12 check"] = {"positions_in_subset": len(deep)}
        for key, (names, cp) in deep.items():
            i = where.get(key)
            if i is None:
                continue
            a.append(i)
            b.append(dict(zip(names.split(), cp)))
        results["_depth_rows"] = (a, b)
    results["sensitivity"] = out


def depth_check(dec, fit, ids, results):
    """Same model distribution, move values from depth 10 and from depth 12."""
    pending = results.pop("_depth_rows", None)
    if not pending:
        return
    rows, values = pending
    moves_of = {}
    with open(DATA / "maia.jsonl", encoding="utf-8") as fh:
        wanted = {ids[i] for i in rows}
        for line in fh:
            r = json.loads(line)
            gid = r["key"].split("|")[1]
            for pos in r["positions"]:
                key = f"{gid}|{pos['ply']}"
                if key in wanted:
                    moves_of[key] = pos["moves"].split()
    d10, d12 = [], []
    for i, value in zip(rows, values):
        moves = moves_of[ids[i]]
        m, j = len(moves), dec.J[i]
        w = win(np.array([value[x] for x in moves], float))
        d10.append(dec.W[i, j] - fit.p[i, :m] @ dec.W[i, :m])
        d12.append(w[j] - fit.p[i, :m] @ w)
    d10, d12 = np.array(d10), np.array(d12)
    results["sensitivity"]["depth 12 check"].update(
        compared=len(d10), correlation_of_move_scores=float(np.corrcoef(d10, d12)[0, 1]),
        mean_depth10=float(d10.mean()), mean_depth12=float(d12.mean()),
        rms_difference=float(np.sqrt(np.mean((d10 - d12) ** 2))))


def flagged(dec, games, fit, comp, results):
    everyone = Sample(dec, games, fit, np.ones(len(games.player), bool))
    who = games.player[everyone.idx]
    is_flagged = np.bincount(who, games.flagged[everyone.idx]) > 0
    P = len(is_flagged)
    total = lambda x: np.bincount(who, x, P)  # noqa: E731
    day_n = np.bincount(everyone.day, everyone.n)
    owner = np.zeros(len(day_n), int)
    owner[everyone.day] = who
    T, V, n = total(everyone.T), total(everyone.V), total(everyone.n)
    nd2, ng2 = np.bincount(owner, day_n ** 2, P), total(everyone.n ** 2)
    scores = {"raw": T / np.sqrt(np.maximum(V, 1e-12)),
              "adjusted": T / np.sqrt(np.maximum(adjusted_variance(V, n, nd2, ng2, comp), 1e-12))}
    rng = rng_for("flagged")
    out = {"flagged_players": int(is_flagged.sum()), "other_players": int((~is_flagged).sum())}
    if is_flagged.sum() >= 5:
        for name, z in scores.items():
            a, b = z[is_flagged], z[~is_flagged]
            auc = lambda a, b: float(np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :]))  # noqa
            boot = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(2000)]
            out[name] = {"auc": auc(a, b), "auc_ci": interval(boot),
                         "median_flagged": float(np.median(a)), "median_other": float(np.median(b)),
                         **{f"share_above_{t}": {"flagged": float(np.mean(a > t)), "other": float(np.mean(b > t))}
                            for t in (2.326, 3.09, 4.265)}}
    results["flagged_accounts"] = out


def anytime_valid(dec, games, p, W, legal, E, J, table, honest_rows, slope, fold_of_player, results, reps):
    """Amendment 1, S7 and S8: false alarms of the plain and the hierarchical sequential test on honest players and
    on players simulated from the model itself, and power against the least detectable cheater."""
    rows_game = dec.game[honest_rows]
    who = games.player[rows_game]
    ids, player = np.unique(who, return_inverse=True)
    assert (np.diff(rows_game) >= 0).all(), "rows must be in player and time order"
    order = rows_game - np.unique(games.player, return_index=True)[1][who]     # the player's 1st, 2nd, ... game
    P, first_rows = len(ids), V.starts(rows_game)

    shifts = {0: 0.0, **{g: V.tilt_for_gain(p, W, legal, E, g * -slope) for g in TEST_GAINS}}
    grids = {k: V.GRID + s for k, s in shifts.items()}
    logZ = {k: V.log_normaliser(p, W, legal, grids[k]) for k in shifts}
    ll = lambda moves, k: V.loglik(p, W, moves, logZ[k], grids[k])  # noqa: E731

    per_game = np.add.reduceat(ll(J, 0).astype(float), first_rows, axis=0)
    game_player = player[first_rows]
    fold = np.asarray(fold_of_player)[ids]
    spreads, fitted = np.zeros((P, 2)), {}
    for f in np.unique(fold):
        train = fold[game_player] != f
        fitted[int(f)] = V.fit_spreads(per_game[train], game_player[train])
        spreads[fold == f] = fitted[int(f)]

    def running(moves, gains):
        """{(test, gain): log likelihood ratio after every decision}"""
        base = ll(moves, 0)
        base_h = V.log_marginals(base, rows_game, player, spreads)
        out = {}
        for g in gains:
            alt = ll(moves, g)
            out["plain", g] = V.per_player_cumsum(alt[:, V.ZERO].astype(float) - base[:, V.ZERO], player)
            out["hierarchical", g] = V.log_marginals(alt, rows_game, player, spreads) - base_h
        if len(gains) > 1:                                      # equal-weight mixture, itself a valid test
            for test in ("plain", "hierarchical"):
                stack = np.stack([out[test, g] for g in gains])
                top = stack.max(0)
                out[test, "any"] = top + np.log(np.exp(stack - top).mean(0))
        return out

    honest = running(J, TEST_GAINS)
    maxima = {k: V.player_max(x, player) for k, x in honest.items()}

    rng, total = rng_for("model is true"), np.cumsum(p.astype(float), axis=1)
    simulated = {k: [] for k in honest}
    for _ in range(max(reps // 2, 1)):
        moves = (total < rng.random(len(J))[:, None] * total[:, -1:]).sum(1)
        moves = np.minimum(moves, legal.sum(1) - 1)
        for k, x in running(moves, TEST_GAINS).items():
            simulated[k].append(V.player_max(x, player))

    false_alarms = {}
    for (test, g), x in honest.items():
        for alpha in (0.01, 0.05):
            bar = np.log(1 / alpha)
            hits = int((maxima[test, g] >= bar).sum())
            by_games = {G: float(np.mean(V.player_max(np.where(order < G, x, -np.inf), player) >= bar))
                        for G in (2, 4, 8, 12, 16, 20)}
            false_alarms.setdefault(test, {}).setdefault(str(g), {})[str(alpha)] = {
                "share": hits / P, "ci": V.exact_interval(hits, P),
                "share_if_model_true": float(np.mean(np.stack(simulated[test, g]) >= bar)), "by_games": by_games}

    weights = S.bootstrap_weights(P, 1000, rng_for("sequential power"))
    power = {}
    for g in TEST_GAINS:
        coupling, rng = S.Coupling(p, table[f"tilt +{g}"][2], J), rng_for("sequential", g)
        cheat = {"plain": [], "hierarchical": []}
        for _ in range(reps):
            stats_ = running(coupling.sample(rng), [g])
            for test in cheat:
                cheat[test].append(V.player_max(stats_[test, g], player))
        for test, values in cheat.items():
            values = np.stack(values, axis=1)
            for alpha in (0.01, 0.05):
                power.setdefault(str(g), {}).setdefault(test, {})[str(alpha)] = {
                    "at_promised_threshold": float(np.mean(values >= np.log(1 / alpha))),
                    "at_threshold_set_on_honest_players": power_with_interval(
                        maxima[test, g][:, None], values, alpha, weights)}
        print(f"  sequential tests: gain {g}", flush=True)

    results["anytime_valid"] = {"honest_players": P, "tilts": {str(k): v for k, v in shifts.items()},
                                "spreads_by_fold_player_game": fitted,
                                "false_alarms": false_alarms, "power": power}


def alternative_explanations(games, sample, results):
    """Amendment 1, R1-R3: what else could produce a persistent variance."""
    def persistent(numerator, denominator, name):
        w = S.bootstrap_weights(len(numerator), 10_000, rng_for(name))
        return {"persistent_variance": float(numerator.sum() / denominator.sum()),
                "ci": interval((w @ numerator) / (w @ denominator)), "players": int(len(numerator))}

    stratum = reindex((games.rating[sample.idx] // 200).astype(int) * 2 + games.classical[sample.idx])
    mean = np.bincount(stratum, sample.T) / np.maximum(np.bincount(stratum, sample.n), 1)
    centred = S.player_sums(sample.T - sample.n * mean[stratum], sample.V, sample.n, sample.player, sample.day, sample.P)
    score = np.bincount(sample.player, sample.T, sample.P) / np.maximum(np.bincount(sample.player, sample.n, sample.P), 1)
    ranked = np.argsort(score, kind="stable")
    drop = int(round(0.02 * sample.P))
    colours = V.cross_colour_sums(sample.T, sample.n, sample.player, sample.day, games.white[sample.idx], sample.P)
    subsets = {"R1 rating-band and time-class means removed": centred,
               "R2 top 2% of players dropped": sample.sums[ranked[:sample.P - drop]],
               "R2 bottom 2% of players dropped": sample.sums[ranked[drop:]],
               "R3 different days and different colours": colours}
    results["alternative_explanations"] = {name: persistent(x[:, 0], x[:, 1], name) for name, x in subsets.items()}


def describe(dec, games, results):
    honest = ~games.flagged
    n = np.bincount(dec.game, minlength=len(games.player))
    days = np.array([np.ptp(games.order[games.player == p]) / 86400 for p in np.unique(games.player[honest])])
    log = [json.loads(line) for line in open(DATA / "fetch_log.jsonl", encoding="utf-8")]
    status = json.loads((DATA / "status.json").read_text(encoding="utf-8"))
    results["data"] = {
        "honest_players": int(len(np.unique(games.player[honest]))),
        "flagged_players": int(len(np.unique(games.player[~honest]))),
        "player_games": int(len(games.player)), "scored_moves": int(len(dec.J)),
        "scored_moves_honest": int(honest[dec.game].sum()),
        "games_without_scored_moves": int((n == 0).sum()),
        "rating_quantiles_honest": [float(x) for x in np.quantile(games.rating[honest], [0.05, 0.25, 0.5, 0.75, 0.95])],
        "classical_share": float(games.classical[honest].mean()),
        "days_spanned_median": float(np.median(days)),
        "candidates_downloaded": {g: sum(r["group"] == g for r in log) for g in ("honest", "flagged")},
        "candidates_qualified": {g: sum(r["group"] == g and r["qualified"] for r in log) for g in ("honest", "flagged")},
        "accounts_looked_up": len(status),
        "account_status_shares": {s: float(np.mean([v == s for v in status.values()])) for s in ("ok", "flagged", "closed")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40, help="simulated cheaters per setting")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--out", default=str(OUT / "results.json"))
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)  # noqa: E731

    dec, games, pids, ids = load()
    log(f"loaded {len(dec.J):,} scored moves from {len(pids)} players")
    fold = np.array([seed_for("fold", p) % 5 for p in pids])
    fit = S.cross_fit(dec, games, fold)
    log("human model calibrated")
    results = {"calibration_theta": fit.theta, "centre_removed": fit.centre}
    describe(dec, games, results)
    sample = Sample(dec, games, fit, ~games.flagged)
    comp, slope = primary(dec, games, fit, sample, results)
    log("primary analysis done")
    alternative_explanations(games, sample, results)
    false_flags(sample, comp, args.days, results)
    if not slope < 0:
        raise SystemExit("move quality does not rise with rating here, so gains cannot be put in rating points")
    honest_rows = ~games.flagged[dec.game]
    p, W, legal, E, table = cheaters(dec, fit, honest_rows, slope)
    J = dec.J[honest_rows]
    describe_cheaters(dec, p, W, legal, E, J, table, slope, results)
    log("cheaters built")
    history(sample, comp, table, p, W, E, J, honest_rows, dec, args.days, results, args.reps)
    flagged(dec, games, fit, comp, results)
    log("history and flagged accounts done")
    compare_tests(dec, games, sample, p, W, legal, E, J, table, honest_rows, args.days, results, args.reps)
    log("tests compared")
    anytime_valid(dec, games, p, W, legal, E, J, table, honest_rows, slope, fold, results, args.reps)
    log("sequential tests done")
    del table, p, W, legal, E
    sensitivity(dec, games, fit, fold, ids, results)
    depth_check(dec, fit, ids, results)
    log("sensitivity done")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
