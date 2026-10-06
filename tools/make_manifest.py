"""Provenance manifest: one uniform record of what produced the committed results.

Writes results/MANIFEST.json with
  environment  Python and library versions of the project venv, GPU name
  models       Hugging Face repository and the snapshot revision in the local cache (the only snapshot of each of the
               four models, downloaded on 2 Oct 2026 before any confirmatory run), as pinned in gridsim/harness.py
  data         Imagenette (not in git): file count per split and a SHA-256 over the sorted (path, file SHA-256) list
  results      every committed results/**/*.jsonl: rows, SHA-256, category (study, pilot, smoke, unused), and the
               first and last commit that touched it (hash and time)
  jobs         every job script in jobs/done (and jobs/failed): SHA-256 and the START/END times in logs/runner.log.
               Runner END lines before 7 Oct 2026 always say "exit 0" (see jobs/runner.sh): they are not evidence of
               success; the study validators are.
explog.jsonl covers only the 15 phase-0/phase-1 runs it lists; this manifest covers everything committed.
Usage (repository root): .venv/bin/python tools/make_manifest.py"""
import hashlib
import json
import os
import platform
import re
import subprocess
from collections import Counter
from importlib import metadata

from gridsim.harness import MODEL_IDS, MODEL_REVISIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def sha(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*a):
    return subprocess.check_output(["git", *a], text=True).strip()


def category(path):
    if "smoke" in path:
        return "smoke"
    if "badprefix" in path:
        return "unused (P14 prefill accident; see the registration log)"
    if re.search(r"pilot|practice|/E0|/E0p|/E0b", path):
        return "pilot"
    return "study"


env = dict(python=platform.python_version(), platform=platform.platform())
for pkg in ("torch", "transformers", "accelerate", "bitsandbytes", "numpy", "pandas", "scipy", "Pillow"):
    try:
        env[pkg] = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        env[pkg] = None
try:
    env["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
except Exception:
    env["gpu"] = "NVIDIA A100-SXM4-40GB (as recorded in explog.jsonl; nvidia-smi unavailable when this ran)"

models = {}
for key, rev in MODEL_REVISIONS.items():
    repo = MODEL_IDS[key]
    snap = f"hf_cache/hub/models--{repo.replace('/', '--')}/snapshots"
    cached = sorted(os.listdir(snap)) if os.path.isdir(snap) else []
    models[key] = dict(repo=repo, revision=rev, cached_snapshots=cached, cached_matches_pin=cached == [rev])

data = {}
img_root = "data/objects/imagenette2-320"
if os.path.isdir(img_root):
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(img_root) for f in fs)
    tree = hashlib.sha256("\n".join(f"{os.path.relpath(p, img_root)} {sha(p)}" for p in files).encode()).hexdigest()
    data["imagenette2-320"] = dict(source="https://github.com/fastai/imagenette (imagenette2-320)", files=len(files),
                                   per_split=dict(Counter(os.path.relpath(p, img_root).split(os.sep)[0] for p in files)),
                                   tree_sha256=tree)

results = []
for path in sorted(f for f in git("ls-files", "results").split("\n") if f.endswith(".jsonl")):
    log = git("log", "--format=%h %cI", "--", path).split("\n")
    results.append(dict(path=path, rows=sum(1 for _ in open(path)), sha256=sha(path), category=category(path),
                        first_commit=log[-1], last_commit=log[0]))

times = {}
for line in open("logs/runner.log"):
    m = re.match(r"(\S+ \S+) (START|END) (\S+)", line)
    if m:
        times.setdefault(m.group(3), {})[m.group(2).lower()] = m.group(1) + " UTC"
jobs = []
for d in ("jobs/done", "jobs/failed"):
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".sh"):
                name = f[:-3]
                jobs.append(dict(job=f"{d}/{f}", sha256=sha(f"{d}/{f}"), **times.get(name, {})))

out = dict(environment=env, models=models, data=data, results=results, jobs=jobs,
           totals=dict(result_files=len(results), rows=sum(r["rows"] for r in results),
                       rows_by_category={c: sum(r["rows"] for r in results if r["category"] == c)
                                         for c in sorted({r["category"] for r in results})}))
json.dump(out, open("results/MANIFEST.json", "w"), indent=1)
print(json.dumps(dict(environment=env, models=models, data=data, totals=out["totals"], jobs=len(jobs)), indent=1))
