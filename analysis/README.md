# analysis/: decision rules, robustness checks and claim verification

All scripts read `results/` and print (and some write) a report. No GPU is needed. Run from the repository root.
Confidence intervals are grid-clustered bootstraps (`gridsim/stats.py`, 4,000 resamples); `*` marks a CI excluding 0.

| Script | What it computes | Output |
|---|---|---|
| `analyse_swap.py` | For one swap result file: accuracy / capture / option-mass tables, image − condition contrasts per family, and the pre-registered contrasts **H1–H6** (pooled over `minimal` + `noncancel3`). `--mode code`, `--rb-filter` (drop items whose cells were misread at zero-swap readback) | stdout |
| `analyse_phase2.py` | **Phase 2 with the registered decision rules**: P1 (A − L vs A − B, verdict "indexing explains it / does not / partially"), P3a′, P3a, P2, P4, P5/P5′, P6, P7. Sections run only when their data exist. `python analysis/analyse_phase2.py p1` runs one section | `results/phase2_report.txt` |
| `analyse_h8.py` | H8 masking: accuracy / capture by mask and layer, the primary contrast, the pre-registered guard | stdout |
| `p3_probe.py` | P3b linear probes (CPU): per layer, logistic regression decoding the **updated** and the **source** colour; layer chosen on training grids; label-shuffled null; the primary test on items the model answered with the source code | `results/<model>/p3_probe.txt` |
| `deep_checks.py` | Robustness of phase 1: Holm-adjusted p-values, depth-tax equivalence bounds, GEE logistic models, inert-step position, code-mode error taxonomy, gap vs difficulty, per-grid consistency, queried-cell heterogeneity | `results/deep_checks.txt` |
| `stale_operand.py` | Exploratory: on tiles moved ≥ 2 times, how often the answer is the swap partner's colour read from the *given* state | stdout |
| `verify_claims.py` | **Re-computes every number cited in the review documents from the raw files** and prints PASS / FAIL per claim (currently 53 / 53) | `results/verify_claims.txt` |
| `analyse_d4.py` | Phase 0 (D4 rotations): readback, accuracy, length-matched interaction | stdout |

Common commands:
```bash
.venv/bin/python analysis/analyse_swap.py results/qwen2.5-vl-32b-4bit/swap_confirm.jsonl --mode code
.venv/bin/python analysis/analyse_phase2.py p1
.venv/bin/python analysis/verify_claims.py
```
