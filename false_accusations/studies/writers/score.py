"""Run the four detectors of PLAN.md. Higher always means more machine-like.

    python score.py check                    reference checks on RAID and the detectors' own examples (check.py)
    python score.py study --start-study      the study's texts; refuses while the plan's code is not committed

The language models give two detectors in one pass; each trained classifier is a pass of its own. Every text is cut to
its first `tokens` Qwen3 tokens, and the classifiers read the same cut text. Finished parts are kept, so a stopped run
goes on where it was. Output: ~/chess-limits-data/writers/scores/<source>_<tokens>/<pass>/part_###.npz, in file order.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

HERE, DATA = Path(__file__).resolve().parent, Path.home() / "chess-limits-data" / "writers"
BASE = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
CHAT = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
DESKLIB = ("desklib/ai-text-detector-v1.01", "5fdea974cd4287c61674951ec78803aa274e2fb7")
RADAR = ("TrustSafeAI/RADAR-Vicuna-7B", "4ff1f23a69a36aa1df47b0933be6279f1b896c9b")
PASSES = {"lm": ("fast_detectgpt", "binoculars"), "desklib": ("desklib",), "radar": ("radar",)}
TOKENS, PART = 128, 1000
JOBS = [(s, TOKENS, p) for p in PASSES for s in ("abstracts", "answers", "blogs", "reviews", "pairs")] + [
    ("blogs", 256, "lm")]                                                    # R5 of the plan


class Cutter:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BASE[0], revision=BASE[1])
        self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")

    def __call__(self, texts: list[str], tokens: int) -> tuple[list[list[int]], list[str]]:
        """Token ids of the first `tokens` tokens, and the characters they cover."""
        e = self.tok(texts, add_special_tokens=False, return_offsets_mapping=True)
        ids = [x[:tokens] for x in e["input_ids"]]
        return ids, [t[:o[len(i) - 1][1]] for t, o, i in zip(texts, e["offset_mapping"], ids)]


class LanguageModels:
    """Fast-DetectGPT (analytic, one model) and Binoculars (observer = base model, performer = chat model)."""
    batch, positions, vocabulary = 8, 128, 32768                            # sized for a 4 GB GPU

    def __init__(self, cutter: Cutter, dtype=torch.float16):                # bfloat16 is 20 times less exact here,
        from transformers import AutoModelForCausalLM                       # see precision.py
        self.cutter = cutter
        self.models = [AutoModelForCausalLM.from_pretrained(m, revision=r, dtype=dtype, device_map="cuda").eval()
                       for m, r in (BASE, CHAT)]

    def log_probs(self, model, h):
        w = model.lm_head.weight
        logits = [h @ w[v:v + self.vocabulary].float().T for v in range(0, len(w), self.vocabulary)]
        return torch.log_softmax(torch.cat(logits, 1), 1)

    @torch.no_grad()
    def __call__(self, ids: list[list[int]], cut: list[str]) -> np.ndarray:
        n = torch.tensor([len(i) for i in ids], device="cuda")
        width = int(n.max())
        x = torch.tensor([[self.cutter.start] + i + [self.cutter.start] * (width - len(i)) for i in ids], device="cuda")
        real = torch.arange(width, device="cuda")[None] < n[:, None]        # padding is on the right: causal models
        owner, target = real.nonzero()[:, 0], x[:, 1:][real]                # never see it from an earlier position
        h = [m.model(input_ids=x[:, :-1]).last_hidden_state[real].float() for m in self.models]
        sums = torch.zeros(len(ids), 5, dtype=torch.float64, device="cuda")
        for a in range(0, len(target), self.positions):
            s, t = slice(a, a + self.positions), target[a:a + self.positions, None]
            lq, lp = self.log_probs(self.models[0], h[0][s]), self.log_probs(self.models[1], h[1][s])
            q = lq.exp()
            entropy = -(q * lq).sum(1)
            row = torch.stack([lq.gather(1, t)[:, 0], entropy, (q * lq * lq).sum(1) - entropy ** 2,
                               lp.gather(1, t)[:, 0], -(q * lp).sum(1)], 1)
            sums.index_add_(0, owner[s], row.double())
        ll, entropy, variance, ll_chat, cross = sums.cpu().numpy().T
        return np.stack([(ll + entropy) / np.sqrt(variance), ll_chat / cross], 1)


class Desklib:
    """Mean-pooled DeBERTa with one output, as on the model card. The logit is used."""
    batch = 16

    def __init__(self, cutter: Cutter | None = None, device: str = "cuda"):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.tok, self.device = AutoTokenizer.from_pretrained(DESKLIB[0], revision=DESKLIB[1]), device
        config = AutoConfig.from_pretrained(DESKLIB[0], revision=DESKLIB[1])
        weights = load_file(hf_hub_download(DESKLIB[0], "model.safetensors", revision=DESKLIB[1]))
        self.net = torch.nn.ModuleDict({"model": AutoModel.from_config(config),
                                        "classifier": torch.nn.Linear(config.hidden_size, 1)}).float()
        self.net.load_state_dict(weights, strict=True)   # no silent random layer
        self.net.to(device).eval()

    @torch.no_grad()
    def __call__(self, ids, cut: list[str]) -> np.ndarray:
        e = self.tok(cut, padding=True, truncation=True, max_length=768, return_tensors="pt").to(self.device)
        h, mask = self.net["model"](e["input_ids"], attention_mask=e["attention_mask"])[0], e["attention_mask"][..., None]
        return self.net["classifier"]((h * mask).sum(1) / mask.sum(1)).double().cpu().numpy()


class Radar:
    """RoBERTa with two outputs; the authors' demo reads output 0 as "AI-generated". The logit difference is used."""
    batch = 16

    def __init__(self, cutter: Cutter | None = None, device: str = "cuda"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok, self.device = AutoTokenizer.from_pretrained(RADAR[0], revision=RADAR[1]), device
        self.net, info = AutoModelForSequenceClassification.from_pretrained(
            RADAR[0], revision=RADAR[1], dtype=torch.float32, output_loading_info=True)
        assert not info["missing_keys"], info["missing_keys"]
        self.net.to(device).eval()

    @torch.no_grad()
    def __call__(self, ids, cut: list[str]) -> np.ndarray:
        e = self.tok(cut, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        out = self.net(**e).logits.double().cpu().numpy()
        return out[:, :1] - out[:, 1:]


MAKERS = {"lm": LanguageModels, "desklib": Desklib, "radar": Radar}


def run(detector, cutter: Cutter, texts: list[str], tokens: int = TOKENS) -> tuple[np.ndarray, np.ndarray]:
    """(texts, detectors) scores and the number of tokens read."""
    ids, cut = cutter(texts, tokens)
    size = max(1, detector.batch * TOKENS // max(tokens, TOKENS))           # longer texts, smaller batches: 4 GB GPU
    out = [detector(ids[a:a + size], cut[a:a + size]) for a in range(0, len(ids), size)]
    out = np.concatenate(out)
    assert np.isfinite(out).all(), "a score is not a finite number"
    return out, np.array([len(i) for i in ids])


class Power(ctypes.Structure):
    _fields_ = [("plugged", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def wait_for_power(lowest: int = 40) -> None:
    """Pause while the laptop runs on a battery below `lowest` percent (Windows only)."""
    told = False
    while hasattr(ctypes, "windll"):
        p = Power()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))
        if p.plugged != 0 or p.percent >= lowest:
            return
        if not told:
            print(f"paused: on battery at {p.percent}%. Plug the laptop in to go on.", flush=True)
            told = True
        time.sleep(30)


def run_job(detector, cutter: Cutter, source: str, tokens: int, name: str) -> None:
    texts = [json.loads(x)["text"] for x in open(DATA / "texts" / f"{source}.jsonl", encoding="utf-8")]
    folder = DATA / "scores" / f"{source}_{tokens}" / name
    folder.mkdir(parents=True, exist_ok=True)
    began, done = time.time(), 0
    for p, a in enumerate(range(0, len(texts), PART)):
        f = folder / f"part_{p:03d}.npz"
        if f.exists():
            continue
        wait_for_power()
        s, n = run(detector, cutter, texts[a:a + PART], tokens)
        with open(f.with_suffix(".tmp"), "wb") as fh:                        # a half-written part never counts
            np.savez(fh, scores=s, tokens=n, detectors=np.array(PASSES[name]))
        os.replace(f.with_suffix(".tmp"), f)
        done += len(s)
        print(f"{name} {source} {tokens}: {a + len(s):,}/{len(texts):,} texts, "
              f"{done / (time.time() - began):.0f} a second", flush=True)


def ready() -> str | None:
    """Why the study's texts may not be scored yet, or None."""
    if not (HERE / "analyze.py").exists():
        return "the analysis code (step 2 of the plan) is not written yet"
    if subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE, capture_output=True, text=True).stdout:
        return "the plan or its code has changes that are not committed"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("check", "study"))
    ap.add_argument("--start-study", action="store_true", help="really score the study's texts")
    a = ap.parse_args()
    if a.what == "check":
        import check
        return check.main()
    if not a.start_study or ready():
        raise SystemExit(f"Not scoring the study's texts: {ready() or 'add --start-study'}.")
    cutter = Cutter()
    for name in PASSES:
        detector = MAKERS[name](cutter)
        for source, tokens, p in JOBS:
            if p == name:
                run_job(detector, cutter, source, tokens, name)
                torch.cuda.empty_cache()
        del detector
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
