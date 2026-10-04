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
- `verify_paper.py`: recomputes every number quoted in `main.tex` and Figure 1 from the raw result files
  (`PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py` from the repository root; 138/138 on 4 Oct).
