"""The website's home page numbers and the spot-the-human helpers."""

import importlib.util
import json
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_home_json_matches_the_result_files():
    mod = _load("41_export_home")
    assert json.loads(mod.OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(mod.build()))


def test_memory_sizes_match_the_result_file():
    mod = _load("41_export_home")
    saved = json.loads(mod.SIZES.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(mod.build_sizes()))
    for m in saved["models"]:  # the last depth reading is the model's own output
        assert m["famous_by_depth"][-1] == pytest.approx(m["famous"]["recall"])


def test_spot_the_human_copies_are_identical():
    a = json.loads((ROOT / "data/artifacts/spot_the_human.json").read_text(encoding="utf-8"))
    b = json.loads((ROOT / "apps/web/public/data/spot_the_human.json").read_text(encoding="utf-8"))
    assert a == b


def test_choice_score_and_cluster_interval():
    mod = _load("40_spot_the_human")
    assert [mod.choice_score(*p) for p in ((0.3, 0.1), (0.1, 0.3), (0.2, 0.2))] == [1.0, 0.0, 0.5]
    games = np.repeat(np.arange(50), 4)
    x = np.tile([1.0, 0.0, 1.0, 0.0], 50)          # every game has the same mean, so resampling games changes nothing
    assert mod.cluster_ci(games, x) == [0.5, 0.5]
    lo, hi = mod.cluster_ci(games, (games % 2).astype(float))
    assert lo < 0.5 < hi


@pytest.mark.parametrize("fen,uci,words", [
    (chess.STARTING_FEN, "g1f3", "knight to f3"),
    ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", "castles kingside"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6", "pawn takes pawn on d6"),
    ("3rk3/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7d8q", "pawn takes rook on d8, promotes to queen"),
])
def test_moves_in_words(fen, uci, words):
    assert _load("40_spot_the_human").in_words(chess.Board(fen), uci) == words


def test_control_on_the_home_page_matches_its_result_file():
    home = json.loads((ROOT / "apps" / "web" / "public" / "data" / "home.json").read_text(encoding="utf-8"))["control"]
    src = json.loads((ROOT / "data" / "artifacts" / "position_only_control.json").read_text(encoding="utf-8"))
    assert home["human_without"] == src["top_move_is_human"]["position_only"]["value"]
    assert home["random"] == src["reference_random_top"]
    assert home["games"] == src["sample"]["games"] == 40
