# analysis/: decision rules, robustness checks and claim verification

All scripts read `results/` and print (and some write) a report. No GPU is needed. Run from the repository root.
Confidence intervals are grid-clustered bootstraps (`gridsim/stats.py`, 4,000 resamples); `*` marks a CI excluding 0.

| Script | What it computes | Output |
|---|---|---|
| `analyse_swap.py` | For one swap result file: accuracy / capture / option-mass tables, image − condition contrasts per family, and the registered contrasts **H1–H6** (pooled over `minimal` + `noncancel3`). `--mode code`, `--rb-filter` (drop items whose cells were misread at zero-swap readback) | stdout |
| `analyse_phase2.py` | **Phase 2 with the registered decision rules**: P1 (A − L vs A − B, verdict "indexing explains it / does not / partially"), P3a′, P3a, P2, P4, P5/P5′, P6, P7. Sections run only when their data exist. `python analysis/analyse_phase2.py p1` runs one section | `results/phase2_report.txt` |
| `analyse_h8.py` | H8 masking: accuracy / capture by mask and layer, the primary contrast, the registered guard | stdout |
| `p3_probe.py` | P3b linear probes (CPU): per layer, logistic regression decoding the **updated** and the **source** colour; layer chosen on training grids; label-shuffled null; the primary test on items the model answered with the source code | `results/<model>/p3_probe.txt` |
| `deep_checks.py` | Robustness of phase 1: Holm-adjusted p-values, depth-tax equivalence bounds, GEE logistic models, inert-step position, code-mode error taxonomy, gap vs difficulty, per-grid consistency, queried-cell heterogeneity | `results/deep_checks.txt` |
| `stale_operand.py` | Exploratory: on tiles moved ≥ 2 times, how often the answer is the swap partner's colour read from the *given* state | stdout |
| `verify_claims.py` | **Re-computes every number cited in the review documents from the raw files** and prints PASS / FAIL per claim (currently 53 / 53) | `results/verify_claims.txt` |
| `analyse_d4.py` | Phase 0 (D4 rotations): readback, accuracy, length-matched interaction | stdout |
| `p14_validate.py`, `p15_validate.py`, `p16_validate.py` | Rebuild every answer from the seeds, re-score every row, check completeness and prefills; exit status 1 on a structural error (low option mass is a warning) | stdout, `results/p1[56]_validation.txt` |
| `p14_analysis.py`, `p15_analysis.py`, `p16_analysis.py`, `p15_coupling.py` | Registered analyses of P14–P16; exploratory P15 item coupling | `results/p1[4-6]_*` |
| `pair_sensitivity.py` | Post hoc (after the 7 Oct review): the registered P12 and P16 decision code re-run with source–target pair resampling (and consistent letter scoring in P12); asserts that grid resampling reproduces the registered decisions | `results/pair_sensitivity.{json,txt}` |
| `option_mass.py` | Answer validity: median option mass per condition (interventions separately) in every study reported in the paper | `results/option_mass.json` |

Common commands:
```bash
.venv/bin/python analysis/analyse_swap.py results/qwen2.5-vl-32b-4bit/swap_confirm.jsonl --mode code
.venv/bin/python analysis/analyse_phase2.py p1
.venv/bin/python analysis/verify_claims.py
```
