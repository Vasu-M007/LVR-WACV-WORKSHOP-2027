"""Download a Hugging Face checkpoint at a pinned revision and store its weights in bf16, one shard at a time.

Original-precision shards are downloaded into a staging directory owned by this run (<out_dir>/.staging), never into
the shared Hugging Face cache, and each is deleted after its conversion: nothing outside <out_dir> is modified, so other
cached snapshots cannot be broken (the 11 Oct review found that an earlier version deleted the shared cache blob).
Each converted shard records the revision and the sha256 of the original shard in its safetensors metadata; an existing
output shard is reused only if both match (the original's sha256 comes from the Hub's LFS metadata).
Non-weight files (config, processor, custom code) are copied unchanged.
Peak disk use is the bf16 copy plus one original shard. Usage: fetch_bf16.py <repo_id> <revision> <out_dir>
"""
import hashlib
import json
import os
import shutil
import sys

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
stage = os.path.join(out, ".staging")
os.makedirs(stage, exist_ok=True)
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
assert info.sha == rev or rev == info.sha[:len(rev)], f"revision mismatch: asked {rev}, Hub returned {info.sha}"
sha = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


for f in sorted(sha):
    if f.endswith(".safetensors") or f.startswith(".git"):
        continue
    p = hf_hub_download(repo, f, revision=rev, local_dir=stage)
    os.makedirs(os.path.dirname(os.path.join(out, f)) or out, exist_ok=True)
    shutil.copy(p, os.path.join(out, f))
for f in sorted(x for x in sha if x.endswith(".safetensors")):
    dst = os.path.join(out, f)
    if os.path.exists(dst):
        with safe_open(dst, "pt") as fh:
            md = fh.metadata() or {}
        if md.get("source_revision") == rev and md.get("source_sha256") == sha[f]:
            print("kept", f, "(revision and source hash match)", flush=True)
            continue
        print("re-converting", f, "(existing shard lacks a matching revision/hash record)", flush=True)
    p = hf_hub_download(repo, f, revision=rev, local_dir=stage)
    got = sha256(p)
    if sha[f] is not None and got != sha[f]:
        raise SystemExit(f"{f}: sha256 {got} != Hub LFS sha256 {sha[f]}")
    sd = load_file(p)
    sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, dst + ".tmp", metadata={"format": "pt", "source_revision": rev, "source_sha256": got})
    os.replace(dst + ".tmp", dst)
    os.remove(p)   # the staged original-precision shard (owned by this run)
    print("converted", f, flush=True)
shutil.rmtree(stage, ignore_errors=True)
json.dump({"repo": repo, "revision": rev, "dtype": "bfloat16 (converted from the repository's weights)",
           "source_sha256": {f: sha[f] for f in sha if f.endswith(".safetensors")}},
          open(os.path.join(out, "SOURCE.json"), "w"), indent=1)
print("done", flush=True)
