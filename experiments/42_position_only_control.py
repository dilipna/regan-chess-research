"""Does Qwen3-8B follow the engine lines in its prompt? The position-only control on held-out games.

The main prompt shows Qwen Stockfish's evaluations. A second prompt, `position_only`, is the same text without any engine
information. Its wording has been fixed by hash since October 2026, but the frozen analysis plan (three_model_plan.py) does
not include this comparison. Both prompts are compared on the same positions.

Written and committed before any held-out position-only score existed. Fixed here in advance:

Sample   : the first 40 held-out test games in file order (Lichess-id order; the ids are random), whole games only.
Main     : how often Qwen's top move is Stockfish's first choice, with engine lines minus without.
           If Qwen follows the lines, removing them lowers this rate.
Also     : how often Qwen names the human's move; and the two-choice test of experiments/40 (human's move or engine's?).
Interval : 95% percentile bootstrap over source games (2,000 resamples), paired: both prompts share every resample.
Ties     : a top-probability tie counts as 1/k for each of the k tied moves; a two-choice tie counts one half.
Status   : exploratory, outside the frozen plan. A sample of the test split, so it does not replace the full-split results.

Score first (GPU, about an hour):
    .venv-qwen/Scripts/python experiments/25_qwen_streamed_score.py --condition position_only --chunk 64 \\
        --keep-on-device --limit <printed by --plan> --out data/interim/qwen_position_only_sample/test.jsonl
Then:
    python experiments/42_position_only_control.py        # writes data/artifacts/position_only_control.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services"))
from analyzer import config  # noqa: E402

N_GAMES, SEED, N_BOOT = 40, 20261226, 2000
SCORES = {"with_lines": config.INTERIM / "qwen" / "regan_aligned" / "test.jsonl",
          "position_only": config.INTERIM / "qwen_position_only_sample" / "test.jsonl"}
OUT = config.ARTIFACTS / "position_only_control.json"


def sample_ids() -> list[str]:
    """Position ids of the first N_GAMES games, in file order."""
    ids = [json.loads(l)["position_id"] for l in
           (config.INTERIM / "three_model" / "positions_test.jsonl").read_text(encoding="utf-8").splitlines()]
    games = list(dict.fromkeys(i.split(":")[0] for i in ids))[:N_GAMES]
    keep = [i for i in ids if i.split(":")[0] in set(games)]
    assert keep == ids[:len(keep)], "the sample must be a prefix of the file"
    return keep


def top_share(logprob: dict[str, float], move: str) -> float:
    """1 if `move` alone has the highest score, 1/k if it ties with k-1 others, else 0."""
    best = max(logprob.values())
    tied = [m for m, v in logprob.items() if v == best]
    return 1 / len(tied) if move in tied else 0.0


def two_choice(logprob: dict[str, float], human: str, engine: str) -> float:
    return 0.5 if logprob[human] == logprob[engine] else float(logprob[human] > logprob[engine])


def paired_bootstrap(games: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Means of a and b, their difference, and 95% intervals that resample whole games."""
    s = pd.DataFrame({"g": games, "a": a, "b": b, "n": 1.0}).groupby("g")[["a", "b", "n"]].sum().to_numpy(float)
    r = s[np.random.default_rng(SEED).integers(0, len(s), (N_BOOT, len(s)))].sum(axis=1)
    ra, rb = r[:, 0] / r[:, 2], r[:, 1] / r[:, 2]

    def ci(x):
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]

    return {"n": int(len(a)), "games": int(len(s)), "with_lines": {"value": float(a.mean()), "ci95": ci(ra)},
            "position_only": {"value": float(b.mean()), "ci95": ci(rb)},
            "with_minus_without": {"value": float(a.mean() - b.mean()), "ci95": ci(ra - rb)}}


def load(path: Path, condition: str, ids: list[str]) -> dict[str, dict[str, float]]:
    want, out = set(ids), {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["position_id"] in want:
            assert r["condition"] == condition
            assert all(math.isfinite(v) for v in r["logprob"].values())
            out[r["position_id"]] = r["logprob"]
    missing = want - set(out)
    if missing:
        raise SystemExit(f"{path}: {len(missing)} of {len(want)} sample positions are not scored yet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="print the sample size and stop")
    args = ap.parse_args()
    ids = sample_ids()
    if args.plan:
        print(len(ids))
        return
    t = pd.read_parquet(config.INTERIM / "three_model" / "targets_test.parquet").set_index("position_id").loc[ids]
    engine = [list(s)[0] for s in t["sf_moves"]]
    human = t["played_move_uci"].tolist()
    games = t["source_game_id"].to_numpy()
    lp = {"with_lines": load(SCORES["with_lines"], "regan_aligned", ids),
          "position_only": load(SCORES["position_only"], "position_only", ids)}
    for i in ids:
        assert set(lp["with_lines"][i]) == set(lp["position_only"][i]), f"different candidate moves at {i}"

    def col(fn):
        return [np.array([fn(lp[c][i], h, e) for i, h, e in zip(ids, human, engine)]) for c in lp]

    differ = np.array([h != e for h, e in zip(human, engine)])
    pick = [x[differ] for x in col(two_choice)]
    out = {
        "generator": "experiments/42_position_only_control.py",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "exploratory; analysis fixed before scoring",
        "sample": {"games": N_GAMES, "positions": len(ids), "rule": "first test games in Lichess-id order, whole games"},
        "bootstrap": {"n": N_BOOT, "seed": SEED, "cluster": "source game", "paired": True},
        "top_move_is_engine_first": paired_bootstrap(games, *col(lambda p, h, e: top_share(p, e))),
        "top_move_is_human": paired_bootstrap(games, *col(lambda p, h, e: top_share(p, h))),
        "two_choice_picks_human": paired_bootstrap(games[differ], *pick),
        "reference_random_top": float(np.mean([1 / len(lp["with_lines"][i]) for i in ids])),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
