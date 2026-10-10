"""Download a Hugging Face checkpoint at a pinned revision and store its weights in bf16, one shard at a time.

Peak disk use is the bf16 copy plus one original shard. Non-weight files (config, processor, custom code) are copied
unchanged. Usage: fetch_bf16.py <repo_id> <revision> <out_dir>
"""
import json, os, shutil, sys
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors.torch import load_file, save_file

repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
files = list_repo_files(repo, revision=rev)
for f in files:
    if f.endswith(".safetensors") or f.startswith(".git"):
        continue
    p = hf_hub_download(repo, f, revision=rev)
    os.makedirs(os.path.dirname(os.path.join(out, f)) or out, exist_ok=True)
    shutil.copy(p, os.path.join(out, f))
for f in sorted(x for x in files if x.endswith(".safetensors")):
    dst = os.path.join(out, f)
    if os.path.exists(dst):
        continue
    p = hf_hub_download(repo, f, revision=rev)
    sd = load_file(p)
    sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, dst + ".tmp", metadata={"format": "pt"})
    os.replace(dst + ".tmp", dst)
    os.remove(os.path.realpath(p))   # the original-precision blob
    print("converted", f, flush=True)
json.dump({"repo": repo, "revision": rev, "dtype": "bfloat16 (converted from the repository's weights)"},
          open(os.path.join(out, "SOURCE.json"), "w"), indent=1)
print("done", flush=True)
