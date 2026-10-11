"""Anonymous reproducibility package for the submission (code, derived metadata, committed results, registration log).

Builds package/lvr_repro/ and package/lvr_repro.tar.gz from the git-tracked files only (never caches, weights,
credentials, logs or git history), then:
  * replaces commit hashes in the registration log with "[hash withheld]" (they identify the repository);
  * replaces absolute paths of the machine with "<repo>";
  * refuses to finish if any file still contains an identifying string (user name, e-mail, repository owner, host name,
    assistant/tool names) or a 7-40 hex commit-like token next to the word commit;
  * writes PACKAGE_MANIFEST.json (path, bytes, sha256 of every file).
Excluded: docs other than the registration log and README, job scripts in jobs/done|failed|hold (machine paths), the
paper's build products, hf_cache, models_local, data_ext, logs.
Usage (repository root): python tools/make_package.py"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = "package/lvr_repro"
INCLUDE_PREFIX = ("gridsim/", "experiments/", "analysis/", "figures/", "tools/", "tests/", "data/clevr/", "results/",
                  "paper/")
INCLUDE_FILES = {"pyproject.toml", "requirements-lock.txt", "jobs/runner.sh", "jobs/make_p22_p23_jobs.py",
                 "docs/PREREG.md"}
EXCLUDE = re.compile(r"(^paper/.*\.(pdf|aux|log|out|bbl|blg|synctex\.gz)$|^paper/draft_|^jobs/(done|failed|hold|queue)/|"
                     r"^docs/(?!PREREG\.md$)|^paper/check_submission\.py$|^tools/make_package\.py$|token|\.npy$|\.pt$)")
FORBIDDEN = [r"vasu", r"mahajan", r"Vasu-M007", r"instance-2026", r"/home/", r"claude", r"anthropic", r"@gmail",
             r"github\.com/[A-Za-z0-9-]+/LVR"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


files = [f for f in subprocess.check_output(["git", "ls-files"], text=True).split("\n") if f]
files = [f for f in files if (f.startswith(INCLUDE_PREFIX) or f in INCLUDE_FILES) and not EXCLUDE.search(f)]
shutil.rmtree(OUT, ignore_errors=True)
problems = []
for f in files:
    dst = os.path.join(OUT, f)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if f.endswith((".py", ".md", ".tex", ".sh", ".txt", ".toml", ".bib", ".json", ".jsonl", ".sty", ".bst")):
        s = open(f, encoding="utf-8", errors="replace").read()
        s = s.replace(ROOT, "<repo>")
        if f == "docs/PREREG.md":
            s = re.sub(r"(commit|=)\s*`?[0-9a-f]{7,40}`?", r"\1 [hash withheld]", s)
            s = re.sub(r"\(([0-9a-f]{7})\)", "([hash withheld])", s)
        for pat in FORBIDDEN:
            if re.search(pat, s, re.I):
                problems.append((f, pat))
        open(dst, "w", encoding="utf-8").write(s)
    else:
        shutil.copy2(f, dst)
readme = """# Reproducibility package (anonymous)

Code, derived metadata and every committed result file behind the paper and its supplement.
- `gridsim/`, `experiments/`: task generators and model harness (Hugging Face Transformers; model revisions pinned in
  `gridsim/harness.py`; versions in `requirements-lock.txt`).
- `analysis/`: registered analyses (`*_analysis.py`), independent validators (`*_validate.py`), post hoc checks.
- `results/<model>/*.jsonl`: raw scored outputs; `results/*_report.txt`, `*_registered.json`: registered estimates.
- `docs/PREREG.md`: the internal registration log (commit hashes withheld).
- `data/clevr/`: selected-scene metadata derived from CLEVR v1.0 (CC BY 4.0); images are fetched with
  `tools/clevr_fetch.py` (HTTP range requests on the official archive).
- `figures/`, `paper/`: figure and table generators and the LaTeX sources.

CPU-only checks (no GPU, no model weights):
    pip install -r requirements-lock.txt   # or: numpy pandas scipy matplotlib
    PYTHONPATH=$PWD python analysis/p22_analysis.py p22_conf --dry
    PYTHONPATH=$PWD python analysis/p23_analysis.py conf --dry
    PYTHONPATH=$PWD python analysis/p23_addendum.py conf --dry
    PYTHONPATH=$PWD python analysis/p24_analysis.py p24_conf --dry
    PYTHONPATH=$PWD python analysis/p22_validate.py results/internvl3.5-8b/p22_conf.jsonl 2400-2559
    PYTHONPATH=$PWD python paper/verify_paper.py   # skips the 7 checks that need local attention arrays (3.5 GB)
Model runs need one 40 GB GPU and the pinned checkpoints; see the usage line at the top of each experiment script.
"""
open(os.path.join(OUT, "README.md"), "w").write(readme)
man = [dict(path=os.path.relpath(os.path.join(d, f), OUT), bytes=os.path.getsize(os.path.join(d, f)),
            sha256=sha(os.path.join(d, f))) for d, _, fs in os.walk(OUT) for f in sorted(fs)]
json.dump(man, open(os.path.join(OUT, "PACKAGE_MANIFEST.json"), "w"), indent=1)
if problems:
    print("IDENTIFYING STRINGS FOUND (package not archived):")
    for p in problems[:50]:
        print("  ", p)
    raise SystemExit(1)
with tarfile.open("package/lvr_repro.tar.gz", "w:gz") as t:
    t.add(OUT, arcname="lvr_repro")
print(f"{len(man)} files; package/lvr_repro.tar.gz {os.path.getsize('package/lvr_repro.tar.gz') / 1e6:.1f} MB")
