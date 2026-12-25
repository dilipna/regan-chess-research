"""Score one text with the frequentist detector: Regan's z-score, a one-sided p-value and a verdict at 1%.

The human model (link, s, c), the MM/ASD correlation and the standardisation are read from the results of
experiments/34 (data/artifacts/textdet_<tag>.json); nothing is fitted here. The p-value assumes the standardised z is
standard normal on human text, which experiments/34 checks on held-out human texts (in-domain and for held-out
domains); treat it as approximate outside the RAID domains (abstracts, books, news, poetry).

Run:  .venv-latent/Scripts/python scripts/textdet/detect.py "text to test ..."
      .venv-latent/Scripts/python scripts/textdet/detect.py --file essay.txt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services"))
from analyzer import textdet as td  # noqa: E402

spec = importlib.util.spec_from_file_location("e33", ROOT / "experiments" / "33_textdet_score.py")
e33 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e33)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--file")
    ap.add_argument("--tag", default="q06")
    a = ap.parse_args()
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    if not text:
        raise SystemExit("give a text or --file")
    r = json.loads((ROOT / "data" / "artifacts" / f"textdet_{a.tag}.json").read_text(encoding="utf-8"))
    hm = r["human_model"]
    link = hm["primary_link"]
    p, rho, aff = hm["params"][link], hm["mm_asd_corr"][link], hm["affine"][f"{link}_comb"]
    sid, srev = r["scoring"]["scorer"], r["scoring"]["scorer_revision"]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sid, revision=srev)
    model, _ = e33.load(sid, srev)
    ids = [tok.convert_tokens_to_ids("<|endoftext|>")] + tok(" ".join(text.split()),
                                                              add_special_tokens=False)["input_ids"][:e33.MAX_TOK]
    t = e33.score_doc(torch.tensor(ids, device="cuda"), model, None)
    n = np.array([len(ids) - 1])
    G, m = td.options(t["gaps"], t["logtail"], t["l1"])
    tm = td.token_moments(G, m, td.observed_option(t["rank"], G.shape[1]), p["s"], p["c"], p["link"])
    z = td.doc_z(tm, n)
    comb = (z["z_mm"][0] + z["z_asd"][0]) / np.sqrt(2 + 2 * rho)
    zc = (comb - aff["mean"]) / aff["sd"]
    pval = norm.sf(zc)
    print(f"tokens scored        {n[0]}" + ("  (short: z-scores are noisy below ~100 tokens)" if n[0] < 100 else ""))
    print(f"top-1 match rate     {tm['match'].mean():.3f}   (human model expects {tm['pi'].mean():.3f})")
    print(f"average gap (nats)   {tm['gap'].mean():.3f}   (human model expects {tm['mu'].mean():.3f})")
    print(f"Regan z              {zc:+.2f}   one-sided p = {pval:.2g}")
    print(f"verdict at 1%        {'MACHINE-LIKE (z > 2.326)' if zc > norm.isf(0.01) else 'consistent with human text'}")


if __name__ == "__main__":
    main()
