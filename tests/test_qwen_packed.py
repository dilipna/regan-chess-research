"""Packed, layer-streamed scoring (services/analyzer/qwen/packed.py) must reproduce the reference scorer.

The mask/packing tests are pure torch. The model test compares the packed path with QwenScorer.score_naive (one
independent forward pass per full prompt+candidate sequence) on Qwen3-0.6B-Base in float32; it needs transformers
and the cached checkpoint, so run it with .venv-qwen:
    .venv-qwen/Scripts/python -m pytest tests/test_qwen_packed.py
"""

import pytest

torch = pytest.importorskip("torch")

from analyzer.qwen.packed import PAD_SEG, PROMPT_SEG, Packed, block_mask, make_microbatches  # noqa: E402
from analyzer.qwen.prompt import PositionInput, build_prompt, candidate_text  # noqa: E402

FEN = "r1bq1rk1/1pp2ppp/p1np1n2/4p3/1P1bP3/P1NP1N1P/2P1BPP1/R1BQK2R w KQ - 1 9"
LINES = (("f3d4", 6.0), ("c1d2", -28.0), ("d1d2", -29.0), ("c1b2", -36.0), ("e1d2", -333.0))
FEN2 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"


def _toy() -> Packed:
    # prompt of 3 tokens, candidate 0 of 2 tokens, candidate 1 of 1 token
    return Packed("toy", [10, 11, 12, 20, 21, 30], [0, 1, 2, 3, 4, 3], [-1, -1, -1, 0, 0, 1], 3, ["a", "b"],
                  [(3, 5), (5, 6)])


def test_block_mask_isolates_candidates():
    m = block_mask(torch.tensor([_toy().seg]))[0, 0]
    # prompt rows are causal over the prompt
    assert m[0].tolist() == [True, False, False, False, False, False]
    assert m[2].tolist() == [True, True, True, False, False, False]
    # candidate 0 sees the prompt and its own earlier tokens
    assert m[4].tolist() == [True, True, True, True, True, False]
    # candidate 1 sees the prompt and itself, never candidate 0
    assert m[5].tolist() == [True, True, True, False, False, True]


def test_padding_is_invisible_and_rows_are_never_empty():
    seg = torch.tensor([[PROMPT_SEG, PROMPT_SEG, 0, PAD_SEG, PAD_SEG]])
    m = block_mask(seg)[0, 0]
    assert not m[:3, 3:].any()                      # real tokens never attend to padding
    assert m.any(dim=1).all()                       # every row attends somewhere (no NaN softmax rows)


def test_score_sites_use_last_prompt_token_for_first_candidate_token():
    src, tgt = _toy().score_sites()
    assert src == [2, 3, 2]
    assert tgt == [20, 21, 30]


def test_microbatches_respect_token_budget_and_keep_every_item():
    items = [Packed(str(i), list(range(n)), list(range(n)), [-1] * n, n, [], []) for i, n in enumerate([5, 9, 3, 7, 8])]
    mbs = make_microbatches(items, max_tokens=18, pad_id=0)
    assert sorted(it.key for mb in mbs for it in mb.items) == ["0", "1", "2", "3", "4"]
    for mb in mbs:
        assert mb.ids.shape[0] == 1 or mb.ids.numel() <= 18


# ------------------------------------------------------------------ real model (Qwen3-0.6B-Base, float32)
@pytest.fixture(scope="module")
def models():
    pytest.importorskip("transformers")
    from analyzer.qwen.packed import StreamedPackedScorer
    from analyzer.qwen.scorer import PINNED_REVISIONS, QwenScorer
    mid = "Qwen/Qwen3-0.6B-Base"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        ref = QwenScorer(mid, dtype="float32", candidate_batch=16, device=dev)
        packed = StreamedPackedScorer(mid, PINNED_REVISIONS[mid], device=dev, dtype="float32", max_tokens=4096)
    except Exception as e:  # checkpoint not cached / no network
        pytest.skip(f"small Qwen checkpoint unavailable: {e}")
    return ref, packed


def test_packed_streamed_scores_equal_full_sequence_scores(models):
    ref, packed = models
    positions = [PositionInput(FEN, 1570, 1586, LINES), PositionInput(FEN2, 1800, 1750, ())]
    items, conts = [], {}
    for k, pos in enumerate(positions):
        prompt, legal = build_prompt(pos)
        conts[str(k)] = (prompt, {m: candidate_text(m) for m in legal})
        items.append(packed.pack(str(k), prompt, conts[str(k)][1]))
    got = packed.score(items)
    worst = 0.0
    for k, (prompt, c) in conts.items():
        want = ref.score_naive(prompt, c)
        assert set(got[k]) == set(want)
        for m in want:
            assert got[k][m]["n_tokens"] == want[m]["n_tokens"]
            worst = max(worst, abs(got[k][m]["logprob"] - want[m]["logprob"]))
    assert worst < 2e-3, f"packed vs full-sequence max |diff| = {worst:.2e} nats"
