"""The parts of score.py that need no detector: cutting, resuming, the lock. Run with .venv-latent."""
import json

import numpy as np
import pytest

import score as S


class Length:
    """A stand-in detector: the score is the number of characters it was given."""
    batch, calls = 7, 0

    def __call__(self, ids, cut):
        Length.calls += len(cut)
        return np.array([[float(len(c))] for c in cut])


@pytest.fixture(scope="module")
def cutter():
    return S.Cutter()


def test_cut_text_is_the_first_tokens_of_the_text(cutter):
    text = "Café naïveté — 東京 is far 🙂 away. " * 30
    ids, cut = cutter([text, "Short text."], 50)
    assert len(ids[0]) == 50 and text.startswith(cut[0]) and cut[1] == "Short text."
    # characters shared by two tokens may add a token or two at the cut, never lose text
    assert 50 <= len(cutter.tok(cut[0], add_special_tokens=False)["input_ids"]) <= 53


def test_a_stopped_run_continues_and_gives_the_same_result(cutter, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DATA", tmp_path)
    monkeypatch.setattr(S, "PART", 10)
    (tmp_path / "texts").mkdir()
    with open(tmp_path / "texts" / "x.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"text": "word " * (5 + i)}) + "\n" for i in range(35))
    read = lambda: np.concatenate([np.load(f)["scores"][:, 0] for f in sorted((tmp_path / "scores/x_128/radar").glob("*.npz"))])  # noqa: E731
    S.run_job(Length(), cutter, "x", 128, "radar")
    first = read()
    assert len(first) == 35 and (np.diff(first) > 0).all()                  # every text once, in file order
    folder = tmp_path / "scores/x_128/radar"
    (folder / "part_002.npz").unlink()
    (folder / "part_002.tmp").write_bytes(b"half a file")
    Length.calls = 0
    S.run_job(Length(), cutter, "x", 128, "radar")
    assert Length.calls == 10 and (read() == first).all()                    # only the missing part was scored


def test_the_study_is_locked(monkeypatch):
    monkeypatch.setattr("sys.argv", ["score.py", "study"])
    monkeypatch.setattr(S, "Cutter", lambda: pytest.fail("scoring started"))
    with pytest.raises(SystemExit, match="Not scoring"):
        S.main()


def test_the_lock_holds_even_with_the_switch_until_the_analysis_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "HERE", tmp_path)
    monkeypatch.setattr("sys.argv", ["score.py", "study", "--start-study"])
    monkeypatch.setattr(S, "Cutter", lambda: pytest.fail("scoring started"))
    with pytest.raises(SystemExit, match="analysis code"):
        S.main()


def test_a_broken_score_stops_the_run(cutter):
    class Broken:
        batch = 4

        def __call__(self, ids, cut):
            return np.full((len(cut), 1), np.nan)
    with pytest.raises(AssertionError, match="finite"):
        S.run(Broken(), cutter, ["some text"] * 3)
