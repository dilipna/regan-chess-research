"""The position-only control (experiments/42): scoring rules, pairing and the committed result, if there is one."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("position_only_control", ROOT / "experiments" / "42_position_only_control.py")
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


def test_top_share_splits_ties_and_two_choice_counts_half():
    lp = {"a": -1.0, "b": -1.0, "c": -2.0}
    assert [control.top_share(lp, m) for m in "abc"] == [0.5, 0.5, 0.0]
    assert control.two_choice(lp, "a", "b") == 0.5
    assert control.two_choice(lp, "a", "c") == 1.0
    assert control.two_choice(lp, "c", "a") == 0.0


def test_bootstrap_is_paired_and_weights_positions_not_games():
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(30), rng.integers(5, 60, 30))
    b = rng.integers(0, 2, len(games)).astype(float)
    r = control.paired_bootstrap(games, b, b)
    assert r["with_minus_without"] == {"value": 0.0, "ci95": [0.0, 0.0]}      # identical columns: no noise survives pairing
    assert r["with_lines"]["value"] == pytest.approx(b.mean())
    shifted = control.paired_bootstrap(games, b + 0.25, b)["with_minus_without"]
    assert shifted["value"] == pytest.approx(0.25)
    assert shifted["ci95"] == pytest.approx([0.25, 0.25])


def test_committed_result_covers_the_planned_sample():
    if not control.OUT.exists():
        pytest.skip("not scored yet")
    d = json.loads(control.OUT.read_text(encoding="utf-8"))
    assert d["sample"]["games"] == control.N_GAMES == d["top_move_is_human"]["games"]
    assert d["sample"]["positions"] == d["top_move_is_human"]["n"] == d["top_move_is_engine_first"]["n"]
    for k in ("top_move_is_engine_first", "top_move_is_human", "two_choice_picks_human"):
        for c in ("with_lines", "position_only", "with_minus_without"):
            lo, hi = d[k][c]["ci95"]
            assert lo <= d[k][c]["value"] <= hi
