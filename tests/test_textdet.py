"""Frequentist text detector (services/analyzer/textdet.py): the identities the paper relies on.

1. Both links give proper distributions over the K best tokens plus the pooled tail.
2. With s = c = 1 the softmax link reproduces the scoring model's distribution (pooling included).
3. With no pooling and s = c = 1, the ASD z-score IS Fast-DetectGPT's analytic criterion.
4. Under the null (tokens drawn from the human model, independently), document z-scores are standard normal,
   and maximum likelihood recovers the human model's parameters.
"""

import numpy as np
import pytest

from analyzer import textdet as td


def random_dists(n, V, rng, conc=0.3):
    """n next-token distributions over V tokens, as sorted log-probabilities (descending)."""
    logits = rng.standard_normal((n, V)) / conc
    lq = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    return -np.sort(-lq, axis=1)


def truncate(lq_sorted, K):
    l1 = lq_sorted[:, 0]
    gaps = l1[:, None] - lq_sorted[:, :K]
    logtail = np.log1p(-np.exp(lq_sorted[:, :K]).sum(1).clip(max=1 - 1e-15))
    return td.options(gaps, logtail, l1)


@pytest.mark.parametrize("link", td.LINKS)
@pytest.mark.parametrize("s,c", [(1.0, 1.0), (0.6, 1.4), (2.5, 0.7)])
def test_probs_normalise(link, s, c):
    rng = np.random.default_rng(0)
    G, m = truncate(random_dists(200, 500, rng), K=16)
    P = td.probs(G, m, s, c, link)
    assert np.all(P >= 0)
    np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-9)


def test_untempered_softmax_is_the_scoring_model():
    rng = np.random.default_rng(1)
    lq = random_dists(300, 400, rng)
    K = 16
    G, m = truncate(lq, K)
    P = td.probs(G, m, 1.0, 1.0, "softmax")
    q = np.exp(lq)
    np.testing.assert_allclose(P[:, :K], q[:, :K], rtol=1e-9)
    np.testing.assert_allclose(P[:, K], q[:, K:].sum(1), rtol=1e-9)


def test_loglog_defining_identity():
    """log(1/p_i) / log(1/p_1) = exp((g_i/s)^c) for every token among the K best."""
    rng = np.random.default_rng(2)
    G, m = truncate(random_dists(100, 300, rng, conc=1.5), K=12)  # moderate gaps: p_1 well below 1
    s, c = 0.8, 1.3
    P = td.probs(G, m, s, c, "loglog")
    ratio = np.log(1 / P[:, :12]) / np.log(1 / P[:, :1])
    np.testing.assert_allclose(ratio, np.exp((G / s) ** c), rtol=1e-8)


def test_asd_z_equals_fast_detectgpt_without_pooling():
    rng = np.random.default_rng(3)
    V, n_tok = 60, np.array([40, 75, 120])
    lq = random_dists(int(n_tok.sum()), V, rng)
    q = np.exp(lq)
    written = np.array([rng.choice(V, p=row / row.sum()) for row in q])  # column index = rank (sorted)
    G, m = td.options(lq[:, :1] - lq, np.full(len(lq), -np.inf), lq[:, 0])  # K = V: nothing pooled
    o = td.observed_option(written, V)
    tm = td.token_moments(G, m, o, 1.0, 1.0, "softmax")
    z = td.doc_z(tm, n_tok)["z_asd"]
    lp = lq[np.arange(len(lq)), written]
    H = -(q * lq).sum(1)
    E2 = (q * lq * lq).sum(1)
    np.testing.assert_allclose(z, td.fdg_score(lp, H, E2, n_tok), rtol=1e-9)


@pytest.mark.parametrize("link", td.LINKS)
def test_null_z_is_standard_normal_and_fit_recovers(link):
    rng = np.random.default_rng(4)
    n_docs, L, K = 400, 150, 16
    G, m = truncate(random_dists(n_docs * L, 300, rng, conc=0.5), K)
    s0, c0 = 1.6, 0.8
    P = td.probs(G, m, s0, c0, link)
    o = (P.cumsum(1) < rng.random((len(P), 1))).sum(1).clip(max=K)
    f = td.fit(G, m, o, link)
    assert abs(f["s"] - s0) / s0 < 0.08 and abs(f["c"] - c0) / c0 < 0.08, f
    z = td.doc_z(td.token_moments(G, m, o, s0, c0, link), np.full(n_docs, L))
    for k in ("z_mm", "z_asd"):
        assert abs(z[k].mean()) < 0.15 and abs(z[k].std() - 1) < 0.1, (k, z[k].mean(), z[k].std())


def test_eval_pipeline_end_to_end(tmp_path, monkeypatch):
    """experiments/34 on synthetic documents: machine text drawn from a sharpened model must be detected, and the
    calibrated z must hold its false-positive rate on human text drawn from the scoring model itself."""
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("e34", root / "experiments" / "34_textdet_eval.py")
    e34 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e34)
    rng = np.random.default_rng(7)
    V, K, rows, tok = 200, 16, [], {k: [] for k in ("lp", "rank", "l1", "gaps", "logtail", "H", "E2",
                                                     "lp_perf", "xent", "mux", "E2x")}
    n_tok = []
    for dom in ("a", "b", "c", "d"):
        for i in range(60):
            split = "calib" if i < 30 else "test"
            rows.append({"doc_id": f"{dom}h{i}", "source_id": f"{dom}{i}", "domain": dom, "split": split, "label": 0,
                         "model": "human", "decoding": None, "repetition_penalty": None})
            if split == "test":
                for j in range(2):
                    rows.append({"doc_id": f"{dom}m{i}{j}", "source_id": f"{dom}{i}", "domain": dom, "split": "test",
                                 "label": 1, "model": ["g1", "g2"][j], "decoding": "sampling",
                                 "repetition_penalty": "no"})
    for r in rows:
        L = int(rng.integers(60, 120))
        lq = random_dists(L, V, rng, conc=0.6)
        q = np.exp(lq)
        w = q ** (1 / 0.6 if r["label"] else 1.0)
        w /= w.sum(1, keepdims=True)
        rank = (w.cumsum(1) < rng.random((L, 1))).sum(1).clip(max=V - 1)
        lp = lq[np.arange(L), rank]
        H, E2 = -(q * lq).sum(1), (q * lq * lq).sum(1)
        vals = dict(lp=lp, rank=rank, l1=lq[:, 0], gaps=(lq[:, :1] - lq[:, :K]).astype(np.float16),
                    logtail=np.log1p(-q[:, :K].sum(1)), H=H, E2=E2, lp_perf=lp, xent=H, mux=-H, E2x=E2)
        for k, v in vals.items():
            tok[k].append(v)
        n_tok.append(L)
    docs = pd.DataFrame(rows)
    docs["n_tok"] = n_tok
    tok = {k: np.concatenate(v) for k, v in tok.items()}
    monkeypatch.setattr(e34, "load", lambda tag: (docs, tok, {"tag": tag}))
    monkeypatch.setattr(e34, "ART", tmp_path)
    monkeypatch.setattr(e34, "TD", tmp_path)
    monkeypatch.setattr(e34, "N_BOOT", 40)
    monkeypatch.setattr(e34, "LENGTHS", [40])
    monkeypatch.setattr(sys, "argv", ["e34", "--tag", "syn"])
    e34.main()
    import json
    out = json.loads((tmp_path / "textdet_syn.json").read_text())
    det = out["detectors"]
    assert det["regan_primary_nominal"]["auroc"] > 0.9
    assert det["fdg_conformal"]["auroc"] > 0.9
    assert det["regan_primary_nominal"]["fpr"] <= 0.05
    p = out["human_model"]["params"]["SM2"]
    assert abs(p["s"] - 1) < 0.15 and abs(p["c"] - 1) < 0.15  # human text here IS the scoring model
    assert set(out["leave_one_domain_out"]) == {"a", "b", "c", "d"} and "40" in out["by_length"]
