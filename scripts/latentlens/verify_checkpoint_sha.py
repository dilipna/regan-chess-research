"""Verify a cached Hugging Face checkpoint byte-for-byte against the Hub's published SHA-256 of every weight shard.

Used to rule out file corruption as the cause of the Qwen3-8B-Base memorization result (recall below the 4B model).
Reads only public file metadata from the Hub; hashes the local snapshot files.

    .venv-latent/Scripts/python scripts/latentlens/verify_checkpoint_sha.py \
        --model Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--from-json", help="record an earlier run's printed result instead of re-hashing")
    args = ap.parse_args()

    if args.from_json:
        shards = json.loads(Path(args.from_json).read_text())
    else:
        info = HfApi().model_info(args.model, revision=args.revision, files_metadata=True)
        snap = Path(snapshot_download(args.model, revision=args.revision, local_files_only=True))
        shards = {}
        for s in sorted(info.siblings, key=lambda s: s.rfilename):
            if not s.rfilename.endswith(".safetensors"):
                continue
            local = sha256(snap / s.rfilename)
            shards[s.rfilename] = {"expected": s.lfs.sha256 if s.lfs else None, "local": local,
                                   "match": local == (s.lfs.sha256 if s.lfs else None),
                                   "size_expected": s.size, "size_local": os.path.getsize(snap / s.rfilename)}
            print(s.rfilename, shards[s.rfilename]["match"], flush=True)

    out = {"generator": "scripts/latentlens/verify_checkpoint_sha.py", "model_id": args.model, "revision": args.revision,
           "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "all_match": all(v["match"] and v["size_expected"] == v["size_local"] for v in shards.values()),
           "shards": shards}
    dest = ROOT / "results/latentlens/memorization" / f"checkpoint_sha_{args.model.split('/')[-1].lower()}.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print("all_match", out["all_match"], "->", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
