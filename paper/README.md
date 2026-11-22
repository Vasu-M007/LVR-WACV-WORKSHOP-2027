# paper/

**TMLR revision (23 Nov 2026, branch `tmlr-revision`).** `main.tex` (TMLR style: `tmlr.sty`, `tmlr.bst`,
`fancyhdr.sty`) with `appendix.tex` after the references, in one PDF. Build: `bash paper/build_tmlr.sh` →
`paper/LVR_TMLR_SUBMISSION.pdf`. Check every number: `PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py`
(repository root). New tables: `table_familywise.tex` (`analysis/familywise.py`), `table_p25.tex`
(`figures/make_table_p25.py`). How each review point was addressed: `docs/REVIEW_RESPONSE_2026_11_23.md`.

The WACV version is kept as `main_wacv.tex` + `supplementary_wacv.tex` (submitted PDF: `LVR_WACV_SUBMISSION_2027.pdf`);
the notes below describe that version.

# paper/

First draft of the LVR @ WACV 2027 archival submission (WACV 2027 author kit: `wacv.sty`, `ieeenat_fullname.bst`).

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

- `main.tex`: the paper (review mode, anonymous). Numbers come from `results/phase2_report.txt` and `docs/PROGRESS.md`.
- `refs.bib`: generated from arXiv metadata (`arxiv_meta.json`, fetched 4 Oct 2026) plus two non-arXiv entries.
- `figs/`: copies of `figures/*.pdf` (regenerate with `figures/make_figures.py`, then copy).
- `table_summary.tex`: from `figures/make_tables.py` (minus signs typeset).
- Page rule (WACV 2027 author guidelines): 8 pages including figures and tables; extra pages for references only.
- `figs/fig1_teaser.tex`: Figure 1, drawn in TikZ/pgfplots (compile with `pdflatex` inside `figs/`); its stimuli are the
  real rendered inputs of one test item (`figs/assets/`, from `gridsim`), its numbers from `results/phase2_report.txt`.
- `supplementary.tex` / `supplementary.pdf`: protocol, prompts, models, knockout details, statistics, the full
  registration log with every outcome, extra figures, dropped experiments (build after `main`, it reads `main.aux`).
- `verify_paper.py`: checks every number quoted in `main.tex`, Figure 1 and the supplement, and parses the cells of
  Tables 1-3 and S-P16 (`PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py` from the repository root; exit
  status 1 on any failure). It reports its checks by source: recomputed from raw rows, read from saved analysis
  summaries, from local attention arrays (not in git), report strings, paper text. On 7 Oct: 967/967 (531 raw,
  355 summary, 7 arrays, 44 report, 30 text). It is a consistency check, not an independent re-analysis.
- `check_submission.py`: format checks before upload (OpenReview paper ID in `paperid.tex`, build logs, overfull
  boxes, body on page 8, letter size, embedded fonts, anonymity, no supplement-only datasets, [29] cited as v1).
- `paperid.tex`: the OpenReview submission number, read by both `main.tex` and `supplementary.tex`.
- `table_p12_main.tex`: the compact Table 2 (from `figures/make_table_p12_main.py`); `table_p12.tex` is the full
  version used as supplement Table S3.
