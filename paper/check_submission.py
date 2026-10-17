"""Pre-submission checks for the two PDFs (run after building main and supplementary, from the repository root):
  PYTHONPATH=$PWD .venv/bin/python paper/check_submission.py
Checks: the OpenReview paper ID is set; build logs have no errors, undefined references or overfull boxes; the body
ends on page 8 (references may start on page 8 or 9); US-letter pages; all fonts embedded; no identifying strings in
either PDF; the supplement names no dataset that the main paper does not; reference [29] is cited as version 1; the
single submission PDF (paper/build_submission.sh) is the main PDF followed by the supplement, under 50 MB.
Exit status 1 if any check fails; the paper-ID check is the only one expected to fail before the submission exists."""
import re
import subprocess
import sys

P = "paper"
fails, notes = [], []


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def need(ok, what, detail=""):
    print(("PASS  " if ok else "FAIL  ") + what + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(what)


code = "\n".join(l.split("%", 1)[0] for l in open(f"{P}/paperid.tex"))          # ignore comments
pid = re.search(r"\\def\\wacvPaperID\{([^}]*)\}", code).group(1)
need(pid.strip() not in ("", "*****") and pid.strip().isdigit(), "paper ID set in paper/paperid.tex", f"currently {pid!r}")
for doc in ("main", "supplementary"):
    log = open(f"{P}/{doc}.log", errors="replace").read()
    need(not re.search(r"^!", log, re.M), f"{doc}: no LaTeX errors")
    need("undefined" not in log.lower(), f"{doc}: no undefined references or citations")
    over = re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)
    need(not over, f"{doc}: no overfull boxes", f"{len(over)} found" if over else "")
    # a float taller than the page is clipped content; LaTeX only warns and still exits normally
    big = re.findall(r"Float too large for page by ([\d.]+)pt", log)
    need(not big, f"{doc}: no float taller than the page", f"{len(big)} found ({', '.join(big)} pt)" if big else "")
    vover = [float(x) for x in re.findall(r"Overfull \\vbox \(([\d.]+)pt", log)]
    need(not [x for x in vover if x > 2.0], f"{doc}: no overfull vertical boxes", f"{len(vover)} found" if vover else "")
    info = run("pdfinfo", f"{P}/{doc}.pdf")
    need("612 x 792" in info, f"{doc}: US-letter pages")
    fonts = run("pdffonts", f"{P}/{doc}.pdf").splitlines()[2:]
    unemb = [f for f in fonts if len(f.split()) > 4 and f.split()[-5] != "yes"]
    need(not unemb, f"{doc}: all fonts embedded", f"{len(unemb)} not embedded" if unemb else "")
    text = run("pdftotext", f"{P}/{doc}.pdf", "-")
    ids = [w for w in ("github.com/Vasu", "vasu", "mahajan", "vedantkrish", "Anthropic", "Claude") if w.lower() in text.lower()]
    need(not ids, f"{doc}: no identifying strings", ", ".join(ids))
    hashes = [h for h in re.findall(r"\b[0-9a-f]{7,40}\b", text) if re.search(r"[a-f]", h) and re.search(r"\d", h)]
    need(not hashes, f"{doc}: no commit hashes", ", ".join(hashes[:5]))
npages = lambda f: int(re.search(r"Pages:\s+(\d+)", run("pdfinfo", f)).group(1))
NM = npages(f"{P}/main.pdf")
pages = {p: run("pdftotext", "-f", str(p), "-l", str(p), f"{P}/main.pdf", "-") for p in range(1, NM + 1)}
concl = [p for p, t in pages.items() if re.search(r"\d\.\s*Conclusion", t)]
need(concl and max(concl) <= 8, "main: the body (through the Conclusion) ends by page 8", f"Conclusion on page {concl}")
refs = [p for p, t in pages.items() if "References" in t]
need(refs and min(refs) in (8, 9), "main: references start on page 8 or 9", f"page {refs[:1]}")
need("1. Introduction" in pages[1] or "Introduction" in pages[2].split("\n", 6)[-1][:400],
     "main: the abstract ends on page 1 (the Introduction starts on page 1 or opens page 2)")
supp = run("pdftotext", f"{P}/supplementary.pdf", "-")
need("COCO" not in supp, "supplement: no COCO results (WACV: no results on additional datasets)")
maintext = "".join(pages.values())
for ds in ("CLEVR", "TRANCE", "Imagenette"):
    need(ds not in supp or ds in maintext, f"supplement: {ds} only if the main paper introduces it")
need("2607.12815v1" in "".join(pages[p] for p in range(9, NM + 1)), "main: reference to Osaka et al. cites arXiv v1")
import os
sub = f"{P}/LVR_WACV_SUBMISSION_2027.pdf"
if os.path.exists(sub):
    NS = npages(f"{P}/supplementary.pdf")
    need(npages(sub) == NM + NS, "LVR_WACV_SUBMISSION_2027.pdf: main pages then supplement pages", f"{npages(sub)} = {NM} + {NS}?")
    same = all(run("pdftotext", "-f", str(p), "-l", str(p), sub, "-") == pages[p] for p in (1, 8, NM))
    first_supp = run("pdftotext", "-f", str(NM + 1), "-l", str(NM + 1), sub, "-")
    need(same and "Supplementary" in first_supp, "LVR_WACV_SUBMISSION_2027.pdf: body and references first, then the supplement")
    need(os.path.getsize(sub) < 50e6, "LVR_WACV_SUBMISSION_2027.pdf: under 50 MB", f"{os.path.getsize(sub) / 1e6:.1f} MB")
else:
    need(False, "LVR_WACV_SUBMISSION_2027.pdf built (paper/build_submission.sh)")
print(("\nALL CHECKS PASS" if not fails else f"\n{len(fails)} CHECK(S) FAIL: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
