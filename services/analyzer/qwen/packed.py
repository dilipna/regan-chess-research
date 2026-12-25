"""Packed, layer-streamed legal-move scoring: the QwenScorer quantity on a 4 GB GPU.

What is computed is exactly the quantity of scorer.QwenScorer.score_position: for a frozen prompt x and legal
moves m_1..m_K with continuations c_i = " <uci>\\n",

    L_i = sum_t log P(c_i[t] | x, c_i[:t])                        (every candidate token, no length normalization)

Only the schedule differs, in two independent ways:

1. Packing (tree attention). One sequence holds the prompt followed by every candidate:
       S = x  c_1  c_2 ... c_K
   Position ids restart at len(x) for every candidate, and a block mask lets a candidate token attend to the
   whole prompt and to the earlier tokens of its own candidate only. Each candidate therefore sees exactly the
   context it sees in the KV-cache path (prompt cache replicated once per candidate), with the same rotary
   positions, so L_i is unchanged; the prompt is still computed once.

2. Layer streaming. Qwen3-8B-Base is ~16 GB in bf16 and the laptop GPU has 4 GB. Each real
   `Qwen3DecoderLayer` is built from the checkpoint config, loaded from the safetensors shards, applied to every
   packed sequence of a chunk, and freed. The residual stream between layers is kept in the model dtype, as in
   an ordinary forward pass.

Padding positions (to batch sequences of different lengths) may attend only to themselves, and no real token
attends to them, so they never influence a real token.

tests/test_qwen_packed.py checks the packed path against QwenScorer.score_naive (independent full-sequence
forward passes) on Qwen3-0.6B-Base.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

PAD_SEG = -2
PROMPT_SEG = -1


@dataclass
class Packed:
    key: str                        # caller's identifier (position id)
    ids: list[int]                  # packed token ids
    pos: list[int]                  # rotary position ids
    seg: list[int]                  # PROMPT_SEG for prompt tokens, i for tokens of candidate i
    n_prompt: int
    moves: list[str]
    spans: list[tuple[int, int]]    # [start, end) of each candidate inside `ids`

    def __len__(self) -> int:
        return len(self.ids)

    def score_sites(self) -> tuple[list[int], list[int]]:
        """(positions whose output distribution is needed, the token each one must predict), in candidate order.
        The first token of every candidate is predicted by the last prompt position."""
        src, tgt = [], []
        for s, e in self.spans:
            for t in range(s, e):
                src.append(self.n_prompt - 1 if t == s else t - 1)
                tgt.append(self.ids[t])
        return src, tgt


def candidate_ids(tokenizer, prompt: str, prompt_ids: list[int], continuation: str) -> list[int]:
    """Same rule as QwenScorer.candidate_tokens: the continuation's tokens as they occur when prompt + continuation is
    tokenized together, provided the prompt tokens stay an exact prefix."""
    full = tokenizer(prompt + continuation, add_special_tokens=False)["input_ids"]
    n = len(prompt_ids)
    if full[:n] != prompt_ids:
        raise ValueError("prompt tokens are not a prefix of prompt+candidate tokens")
    ids = full[n:]
    if not ids or tokenizer.decode(ids) != continuation:
        raise ValueError(f"candidate tokens do not decode to {continuation!r}")
    return ids


def pack(tokenizer, key: str, prompt: str, continuations: dict[str, str]) -> Packed:
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    n = len(p)
    ids, pos, seg, spans, moves = list(p), list(range(n)), [PROMPT_SEG] * n, [], []
    for i, (m, c) in enumerate(continuations.items()):
        cid = candidate_ids(tokenizer, prompt, p, c)
        s = len(ids)
        ids += cid
        pos += list(range(n, n + len(cid)))
        seg += [i] * len(cid)
        spans.append((s, len(ids)))
        moves.append(m)
    return Packed(key, ids, pos, seg, n, moves, spans)


def block_mask(seg: torch.Tensor) -> torch.Tensor:
    """seg [B, N] -> bool [B, 1, N, N]; True = query row may attend to key column."""
    N = seg.shape[1]
    q, k = seg[:, :, None], seg[:, None, :]
    causal = torch.ones(N, N, dtype=torch.bool, device=seg.device).tril()[None]
    allowed = causal & ((k == PROMPT_SEG) | (k == q)) & (k != PAD_SEG)
    eye = torch.eye(N, dtype=torch.bool, device=seg.device)[None]
    allowed = allowed | (eye & (q == PAD_SEG))           # pad rows attend to themselves only (no all-masked rows)
    return allowed[:, None]


@dataclass
class MicroBatch:
    items: list[Packed]
    ids: torch.Tensor               # [B, N]
    pos: torch.Tensor               # [B, N]
    mask: torch.Tensor              # [B, 1, N, N] bool


def make_microbatches(items: list[Packed], max_tokens: int, pad_id: int) -> list[MicroBatch]:
    """Sort by length and group so that B * N_max <= max_tokens (at least one sequence per batch)."""
    order = sorted(items, key=len)
    out, cur = [], []
    for it in order:
        if cur and (len(cur) + 1) * max(len(it), max(len(c) for c in cur)) > max_tokens:
            out.append(cur)
            cur = []
        cur.append(it)
    if cur:
        out.append(cur)
    mbs = []
    for group in out:
        N = max(len(g) for g in group)
        ids = torch.full((len(group), N), pad_id, dtype=torch.long)
        pos = torch.zeros((len(group), N), dtype=torch.long)
        seg = torch.full((len(group), N), PAD_SEG, dtype=torch.long)
        for b, g in enumerate(group):
            T = len(g)
            ids[b, :T] = torch.tensor(g.ids)
            pos[b, :T] = torch.tensor(g.pos)
            seg[b, :T] = torch.tensor(g.seg)
            if T < N:                                        # pad positions: any valid rotary index
                pos[b, T:] = torch.arange(N - T) + (g.pos[-1] + 1)
        mbs.append(MicroBatch(group, ids, pos, block_mask(seg)))
    return mbs


class StreamedPackedScorer:
    """Loads one decoder layer at a time from the pinned local snapshot; scores chunks of packed positions."""

    def __init__(self, model_id: str, revision: str, device: str = "cuda", dtype: str = "bfloat16",
                 local_files_only: bool = True, max_tokens: int = 6144, fp32_residual: bool = False):
        """fp32_residual (bf16 only): standard mixed precision -- weights stay bf16 and matmuls/attention run in bf16
        under torch.autocast, while the residual stream between and inside layers, the norms and the rotary tables
        are float32. A pure-bf16 forward pass (fp32_residual=False) also rounds the residual stream to bf16 after
        every addition, which is the main source of its deviation from float32."""
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        self.model_id, self.revision, self.dtype_name = model_id, revision, dtype
        self.device = torch.device(device)
        self.dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
        if fp32_residual and self.dtype == torch.float32:
            fp32_residual = False
        self.fp32_residual = fp32_residual
        self.act_dtype = torch.float32 if fp32_residual else self.dtype
        self.max_tokens = max_tokens
        self.root = Path(snapshot_download(model_id, revision=revision, local_files_only=local_files_only,
                                           allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
        self.tokenizer = AutoTokenizer.from_pretrained(self.root)
        self.config = AutoConfig.from_pretrained(self.root)
        self.config._attn_implementation = "sdpa"
        idx = self.root / "model.safetensors.index.json"
        if idx.exists():
            self.weight_map = {k: self.root / v for k, v in json.loads(idx.read_text())["weight_map"].items()}
        else:
            from safetensors import safe_open
            f = self.root / "model.safetensors"
            with safe_open(str(f), framework="pt") as fh:
                self.weight_map = {k: f for k in fh.keys()}
        self.tied = "lm_head.weight" not in self.weight_map
        self.embed_weight = self._tensors("model.embed_tokens.", torch.device("cpu"))["weight"]
        self.rotary = Qwen3RotaryEmbedding(self.config).to(self.device)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.io_seconds = 0.0
        self.compute_seconds = 0.0

    # ------------------------------------------------------------------ weights
    def _tensors(self, prefix: str, device: torch.device) -> dict[str, torch.Tensor]:
        from safetensors import safe_open
        by_file: dict[Path, list[str]] = {}
        for k, f in self.weight_map.items():
            if k.startswith(prefix):
                by_file.setdefault(f, []).append(k)
        out = {}
        for f, keys in by_file.items():
            with safe_open(str(f), framework="pt", device="cpu") as fh:
                for k in keys:
                    out[k[len(prefix):]] = fh.get_tensor(k).to(device=device, dtype=self.dtype)
        return out

    def _layer(self, i: int) -> torch.nn.Module:
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
        t = time.time()
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(self.config, i)
        missing, unexpected = layer.load_state_dict(self._tensors(f"model.layers.{i}.", self.device), strict=True,
                                                    assign=True)
        assert not missing and not unexpected, (missing, unexpected)
        self.io_seconds += time.time() - t
        return layer.to(self.device).eval()

    def _head(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
        norm = Qwen3RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        norm.weight = torch.nn.Parameter(self._tensors("model.norm.", self.device)["weight"], requires_grad=False)
        w = self.embed_weight.to(self.device) if self.tied else self._tensors("lm_head.", self.device)["weight"]
        return norm.to(self.device).eval(), w

    def _target_logprobs(self, x: torch.Tensor, w: torch.Tensor, tgt: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        """log P(tgt) for rows x [M, D] (already final-normed). Pure-dtype mode reproduces an ordinary forward pass
        (logits in the model dtype, then log-softmax in float32). fp32_residual mode computes float32 logits, one vocab
        chunk at a time, with a running log-sum-exp, so no [M, V] float32 matrix of the whole vocabulary is needed."""
        if not self.fp32_residual:
            logits = torch.nn.functional.linear(x.to(self.dtype), w).float()
            return torch.log_softmax(logits, dim=-1).gather(1, tgt[:, None])[:, 0]
        x = x.float()
        lse = torch.full((x.shape[0],), float("-inf"), device=x.device)
        tl = torch.empty(x.shape[0], device=x.device)
        for s in range(0, w.shape[0], chunk):
            lg = x @ w[s:s + chunk].float().T
            lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=1))
            m = (tgt >= s) & (tgt < s + chunk)
            if m.any():
                tl[m] = lg[m, tgt[m] - s]
        return tl - lse

    # ------------------------------------------------------------------ scoring
    def pack(self, key: str, prompt: str, continuations: dict[str, str]) -> Packed:
        return pack(self.tokenizer, key, prompt, continuations)

    @torch.inference_mode()
    def score(self, items: list[Packed], keep_on_device: bool = False) -> dict[str, dict]:
        """Score a chunk. Returns {key: {move: {"logprob", "n_tokens", "token_logprobs"}}}."""
        mbs = make_microbatches(items, self.max_tokens, self.pad_id)
        dev = self.device
        hidden = [torch.nn.functional.embedding(mb.ids, self.embed_weight).to(self.act_dtype) for mb in mbs]
        if keep_on_device:
            hidden = [h.to(dev) for h in hidden]
        masks = [mb.mask.to(dev) for mb in mbs]
        pids = [mb.pos.to(dev) for mb in mbs]
        pes = [self.rotary(torch.empty(1, device=dev, dtype=self.act_dtype), p) for p in pids]
        autocast = (torch.autocast(device_type=dev.type, dtype=self.dtype) if self.fp32_residual
                    else torch.autocast(device_type=dev.type, enabled=False))
        for i in range(self.config.num_hidden_layers):
            layer = self._layer(i)
            t = time.time()
            for k in range(len(mbs)):
                with autocast:
                    out = layer(hidden[k].to(dev, non_blocking=True), attention_mask=masks[k], position_ids=pids[k],
                                position_embeddings=pes[k], use_cache=False)
                out = out[0] if isinstance(out, tuple) else out
                out = out.to(self.act_dtype)
                hidden[k] = out if keep_on_device else out.to("cpu")
            if dev.type == "cuda":
                torch.cuda.synchronize()
            self.compute_seconds += time.time() - t
            del layer
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del masks
        norm, w = self._head()
        results: dict[str, dict] = {}
        t = time.time()
        for k, mb in enumerate(mbs):
            h = hidden[k]
            sites = [it.score_sites() for it in mb.items]
            rows = torch.cat([h[b, torch.tensor(src)] for b, (src, _) in enumerate(sites)]).to(dev)
            tgt_all = torch.tensor([x for _, tgt in sites for x in tgt], device=dev)
            lp_all = self._target_logprobs(norm(rows), w, tgt_all).cpu().tolist()
            off = 0
            for b, it in enumerate(mb.items):
                n = len(sites[b][1])
                lp = lp_all[off:off + n]
                off += n
                res, j = {}, 0
                for m, (s, e) in zip(it.moves, it.spans):
                    toks = lp[j:j + (e - s)]
                    j += e - s
                    res[m] = {"logprob": float(sum(toks)), "n_tokens": e - s, "token_logprobs": toks}
                results[it.key] = res
        self.compute_seconds += time.time() - t
        del norm, w, hidden
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return results

    def runtime_info(self) -> dict:
        import transformers
        gpu = torch.cuda.get_device_name(0) if self.device.type == "cuda" else None
        return {"model_id": self.model_id, "revision": self.revision, "tokenizer_revision": self.revision,
                "dtype": self.dtype_name, "quantization": None, "device": str(self.device), "gpu": gpu,
                "torch": torch.__version__, "transformers": transformers.__version__, "attn_implementation": "sdpa",
                "runner": "services/analyzer/qwen/packed.py (layer streaming + packed tree attention)",
                "precision": ("bf16 weights; bf16 matmuls and attention under torch.autocast; float32 residual stream, "
                              "norms, rotary tables and logits" if self.fp32_residual else
                              f"{self.dtype_name} throughout (logits in {self.dtype_name}, log-softmax in float32)"),
                "max_tokens_per_microbatch": self.max_tokens,
                "scoring": "sum of log-probabilities of every candidate token; softmax over legal moves",
                "sampling": None}
