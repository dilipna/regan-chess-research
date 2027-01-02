"""Do the detectors of score.py give the numbers they should? Uses RAID texts of the earlier study and the detectors'
own published examples, never the texts of this study. Pass marks were written before the first run.

    python check.py lm | desklib | radar      one detector (they do not fit the GPU together)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import score as S

ROOT = Path(__file__).resolve().parents[3]
RAID = ROOT / "data" / "interim" / "textdet"
sys.path.insert(0, str(ROOT / "services"))


def auc(human, machine) -> float:
    return float((np.asarray(machine)[:, None] > np.asarray(human)[None]).mean())


def passed(what: str, ok: bool, detail: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {detail}", flush=True)
    return ok


def raid(per_group: int):
    """Test-split abstracts and news, human and machine, at least 100 words."""
    docs = [json.loads(x) for x in open(RAID / "docs.jsonl", encoding="utf-8")]
    out = []
    for domain in ("abstracts", "news"):
        for label in (0, 1):
            out += [(i, d) for i, d in enumerate(docs) if d["split"] == "test" and d["domain"] == domain
                    and d["label"] == label and len(d["text"].split()) >= 100][:per_group]
    return out


def saved_reference(rows):
    """Detectors 1 and 2 from the per-token numbers of experiments/33, first 128 tokens, one text at a time there."""
    from analyzer import textdet as td
    parts, out = {}, []
    for i, d in rows:
        p, j = divmod(i, 400)
        if p not in parts:
            z = np.load(RAID / "scores" / "q06" / f"part_{p:03d}.npz")
            parts[p] = {k: z[k] for k in ("doc_id", "n_tok", "lp", "H", "E2", "lp_perf", "xent")}
        z = parts[p]
        assert z["doc_id"][j] == d["doc_id"]
        a = int(z["n_tok"][:j].sum())
        s = slice(a, a + min(int(z["n_tok"][j]), S.TOKENS))
        t = {k: z[k][s].astype(float) for k in ("lp", "H", "E2", "lp_perf", "xent")}
        n = np.array([s.stop - s.start])
        out.append([td.fdg_score(t["lp"], t["H"], t["E2"], n)[0], t["lp_perf"].mean() / t["xent"].mean()])
    return np.array(out)


def separation(detector, cutter, rows) -> tuple[np.ndarray, list[bool]]:
    began = time.time()
    s, n = S.run(detector, cutter, [d["text"] for _, d in rows])
    print(f"      {len(s) / (time.time() - began):.1f} texts a second, "
          f"{torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB of GPU memory", flush=True)
    label, domain = np.array([d["label"] for _, d in rows]), np.array([d["domain"] for _, d in rows])
    ok = []
    for j in range(s.shape[1]):
        a = {d: auc(s[(domain == d) & (label == 0), j], s[(domain == d) & (label == 1), j]) for d in ("abstracts", "news")}
        ok.append(passed("machine text scores higher than human text (AUC above 0.6 in both domains)",
                         min(a.values()) > 0.6, ", ".join(f"{k} {v:.3f}" for k, v in a.items())))
    return s, ok


def batching(detector, cutter, rows, mark: float) -> bool:
    """A text's score must not depend on its neighbours or on padding: cut some texts short, then score one by one."""
    texts = [" ".join(d["text"].split()[:40 + 17 * (k % 6)]) for k, (_, d) in enumerate(rows[:24])]
    together, _ = S.run(detector, cutter, texts)
    alone = np.concatenate([S.run(detector, cutter, [t])[0] for t in texts])
    gap = np.abs(together - alone).max(0) / together.std(0)
    return passed(f"same score alone and in a padded batch (within {mark} sd)", bool((gap < mark).all()), str(gap.round(4)))


class Stored:
    """A language model reduced to the hidden states it gave for known batches, so that two fit in float32."""
    def __init__(self, name, batches):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(name[0], revision=name[1], dtype=torch.float32, device_map="cuda").eval()
        with torch.no_grad():
            self.states = [m.model(input_ids=b).last_hidden_state.cpu() for b in batches]
        self.lm_head, self.turn = SimpleNamespace(weight=m.lm_head.weight.detach().clone()), 0

    def model(self, input_ids):
        h, self.turn = self.states[self.turn], self.turn + 1
        assert h.shape[:2] == input_ids.shape
        return SimpleNamespace(last_hidden_state=h.cuda())


def full_precision(cutter, texts) -> np.ndarray:
    ids, _ = cutter(texts, S.TOKENS)
    assert all(len(i) == S.TOKENS for i in ids)
    size = S.LanguageModels.batch
    batches = [torch.tensor([[cutter.start] + i[:-1] for i in ids[a:a + size]], device="cuda")
               for a in range(0, len(ids), size)]
    d = S.LanguageModels.__new__(S.LanguageModels)
    d.cutter, d.models = cutter, []
    for name in (S.BASE, S.CHAT):
        d.models.append(Stored(name, batches))
        torch.cuda.empty_cache()
    return S.run(d, cutter, texts)[0]


def check_lm(cutter) -> list[bool]:
    rows = raid(100)
    detector = S.LanguageModels(cutter, torch.bfloat16)                      # the earlier scorer's number format
    s, ok, ref = S.run(detector, cutter, [d["text"] for _, d in rows])[0], [], saved_reference(rows)
    del detector
    torch.cuda.empty_cache()
    for j, name in enumerate(S.PASSES["lm"]):
        r, gap = np.corrcoef(s[:, j], ref[:, j])[0, 1], np.abs(s[:, j] - ref[:, j]) / ref[:, j].std()
        ok.append(passed(f"{name} equals the earlier, separately written scorer (r > 0.999, median gap < 0.02 sd)",
                         r > 0.999 and np.median(gap) < 0.02,
                         f"r {r:.6f}, gap median {np.median(gap):.4f}, largest {gap.max():.4f} sd"))
    detector = S.LanguageModels(cutter)
    s, more = separation(detector, cutter, rows)
    ok += more + [batching(detector, cutter, rows, 0.02)]
    del detector
    torch.cuda.empty_cache()
    long = [k for k, (_, d) in enumerate(rows) if len(d["text"].split()) >= 140][::3][:64]
    gap = np.abs(s[long] - full_precision(cutter, [rows[k][1]["text"] for k in long])) / s.std(0)
    return ok + [passed("equals full precision (largest gap below 0.05 sd)", bool((gap.max(0) < 0.05).all()),
                        f"median {np.median(gap, 0).round(4)}, largest {gap.max(0).round(4)}, {len(long)} texts")]


def official_desklib(texts: list[str]) -> np.ndarray:
    """The model card's own steps: padded to 768 tokens, one text at a time, probability."""
    d, out = S.Desklib(), []
    with torch.no_grad():
        for t in texts:
            e = d.tok(t, padding="max_length", truncation=True, max_length=768, return_tensors="pt").to("cuda")
            h = d.net["model"](e["input_ids"], attention_mask=e["attention_mask"])[0]
            m = e["attention_mask"].unsqueeze(-1).expand(h.size()).float()
            pooled = torch.sum(h * m, 1) / torch.clamp(m.sum(1), min=1e-9)
            out.append(torch.sigmoid(d.net["classifier"](pooled)).item())
    return np.array(out)


def check_classifier(name: str, cutter) -> list[bool]:
    detector, rows = S.MAKERS[name](cutter), raid(100)
    s, ok = separation(detector, cutter, rows)
    ok.append(batching(detector, cutter, rows, 0.01))
    ex = json.loads((Path(__file__).parent / "published_examples.json").read_text(encoding="utf-8"))[name]
    texts = ex["ai"] + ex["human"]
    ours = 1 / (1 + np.exp(-detector(None, texts)[:, 0]))
    if name == "desklib":
        del detector
        torch.cuda.empty_cache()
        theirs = official_desklib(texts)
    else:                                                                    # the demo's own steps, on the CPU
        d = S.Radar(device="cpu")
        with torch.no_grad():
            theirs = np.array([torch.log_softmax(d.net(**d.tok(t, padding=True, truncation=True, max_length=512,
                               return_tensors="pt")).logits, -1)[0, 0].exp().item() for t in texts])
    ok.append(passed("same probability as the authors' own steps (within 0.001)", np.abs(ours - theirs).max() < 1e-3,
                     f"largest gap {np.abs(ours - theirs).max():.1e}"))
    k = len(ex["ai"])
    ok.append(passed("the authors' AI examples score above their human examples on average",
                     ours[:k].mean() > ours[k:].mean(), f"AI {ours[:k].round(3)}, human {ours[k:].round(3)}"))
    return ok


def main(names=None) -> None:
    cutter, ok = S.Cutter(), []
    for name in names or list(S.PASSES):
        print(f"--- {name}", flush=True)
        ok += check_lm(cutter) if name == "lm" else check_classifier(name, cutter)
        torch.cuda.empty_cache()
    print(f"{sum(ok)} of {len(ok)} checks passed")
    raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
