# docs/: what each document is, how to read them, and the notation they use

## Reading order for a new co-author

1. [../README.md](../README.md): the question, the current findings, the repository map.
2. [PROGRESS.md](PROGRESS.md): the dated lab notebook (**newest entries first**). Every observed number, with the
   result file it came from. Entries are labelled **[Observed]**, **[Decision]**, **[Interpretation]**, **[Plan]**.
3. [PREREG.md](PREREG.md): the registration (internal: committed to git before the data, not an external registry;
   frozen 2 Oct) and Amendments 1–28 (dated). Hypotheses, primary contrasts and decision rules live here. **Its text is never edited after registration**; it still uses the old file
   names (see the map below).
4. [reviews/INDEPENDENT_REVIEW.md](reviews/INDEPENDENT_REVIEW.md): the most recent critical review (every number
   re-computed, the pre-registration timeline audited).

## All documents

| File | What it is | When |
|---|---|---|
| [PROGRESS.md](PROGRESS.md) | Lab notebook: every run, result, decision | 2–3 Oct, ongoing |
| [PREREG.md](PREREG.md) | Registration (internal) + Amendments 1–28 | frozen 2 Oct; amendments 2–6 Oct |
| [HANDOFF.md](HANDOFF.md) | Current state, standing rules, experiment ledger, next steps | updated 7 Oct |
| [reviews/REVIEW_2026_10_07.md](reviews/REVIEW_2026_10_07.md) | Independent review of the full draft and repository, with validation scripts (`reviews/validation_2026_10_07/`) | 7 Oct |
| [DESIGN_ORIGINAL.md](DESIGN_ORIGINAL.md) | The original design (D4 rotations, the "visual depth tax" hypothesis); superseded | 2 Oct |
| [reviews/RETHINK.md](reviews/RETHINK.md) | Rethink after the D4 task failed: the pivot to tile swaps | 2 Oct |
| [reviews/REVIEW2_VALIDATION.md](reviews/REVIEW2_VALIDATION.md) | Validation of an external review: literature checks, the format-compliance threat (M1) | 2 Oct |
| [reviews/AUDIT.md](reviews/AUDIT.md) | Claim → evidence → objection matrix | 2–3 Oct |
| [reviews/REVIEW3_DEEP.md](reviews/REVIEW3_DEEP.md) | Deep review: strengths, ranked weaknesses, simulated reviewers, experiment designs P1–P7 | 2–3 Oct |
| [reviews/INDEPENDENT_REVIEW.md](reviews/INDEPENDENT_REVIEW.md) | Independent re-check of every claim and to-do; integrity audit | 2–3 Oct |

The reviews are historical: each reflects what was known when it was written. **PROGRESS.md is the current record.**

## Project timeline (short)

| When (IST) | Step | Outcome |
|---|---|---|
| 2 Oct, day | D4 rotations/flips (E0) on Qwen2.5-VL-7B, Qwen3-VL-8B, Qwen2.5-VL-32B | Infeasible silently → pivot to tile swaps |
| 2 Oct, evening | Swap pilots; format-compliance fix (prefill rule); pre-registration frozen | Old pilot numbers superseded |
| 2 Oct, night | Confirmatory runs (grids 100–159) on 32B, 7B, InternVL; H7 CoT; H8 masking; codebook control | H1, H2, H6, H9 at 32B; no depth tax |
| 3 Oct, morning | Independent review → P1 labelled-text baseline (fresh grids 160–219) | Image advantage = row-list indexing artefact (3 models); depth crossover discovered |
| 3 Oct, afternoon | Gemma-3-27B (non-Qwen LLM), mechanism (P3a′, P3b), P7 shapes, P5′ CoT | Running / queued |

## Notation and glossary

| Term | Meaning |
|---|---|
| **Silent** | One forward pass; the answer is read from next-token log-probabilities over the valid options; no generated text |
| **Prefill** | Text placed at the start of the assistant turn (`Answer:` or `Answer: **`), chosen per model on pilot grids so ≥ 97% of probability mass lands on valid answers |
| **Colour mode / code mode** | Answer with the colour word / with the colour's letter from a per-grid random codebook (`red = K, ...`): one extra lookup |
| **Endpoint control** | Every family for a (grid, net swap) ends at the same final grid, so answers are identical across families |
| `minimal`, `noncancel3`, `noncancel5` | 1, 3, 5 genuine swaps composing to the same net swap |
| `noop3` | 1 swap + 2 inert numbered steps ("Keep all the tiles exactly where they are.") |
| `filler3` | 1 swap + non-step filler sentences; `chain2` = 2 swaps sharing a cell (its own endpoint) |
| `A` / `B` / `L` / `L2` | Image grid / row list / labelled lines (`top-left: red`) / labelled lines in shuffled order |
| `H` / `E` / `G` | ASCII grid / row list padded to the image's token count / row list rendered as an image |
| **Capture** | The answer equals the queried cell's *original* colour (or that colour's code): the model answered from the given state |
| **Composition shortfall** | accuracy(lookup alone) × accuracy(swap alone) − accuracy(swap + lookup) |
| **Pooled** | `minimal` + `noncancel3` combined (the pre-registered summary of an effect) |
| **CI** | 95% bootstrap interval resampling grids (4,000 resamples); `*` = excludes 0 |
| Grid ranges | 0–19 pilot · 100–159 confirmatory (phase 1) · 160–219 fresh (phase 2); never overlapping |
| **Formula notation** | `[A − B](noncancel3) − [A − B](minimal)` = the image − text gap at 3 swaps minus the gap at 1 swap |

## Old file names → new locations (PREREG and older PROGRESS entries use the old names)

| Old | New |
|---|---|
| `gridcore.py` | `gridsim/grid.py` |
| `swapcore.py` | `gridsim/swaps.py` |
| `items.py`, `harness.py` | `gridsim/items.py`, `gridsim/harness.py` |
| `attnmask.py` | `gridsim/interventions.py` |
| `Boot` in `analyse_swap.py` | `gridsim/stats.py` |
| `run.py`, `check_harness.py`, `diag_cot.py`, `diag_swap.py` | `experiments/d4_feasibility/` (`run.py` → `run_d4.py`) |
| `swap_pilot.py`, `swap_confirm.py`, `choose_prefix.py`, `swap_cot.py`, `swap_cot_confirm.py` | `experiments/swaps/` |
| `h8_mask.py`, `p3_line_mask.py`, `p3_probe_dump.py` | `experiments/mechanism/` |
| `p2_legend.py`, `p4_wording.py`, `p5_cot.py`, `p6_robust.py`, `p7_shapes.py` | `experiments/phase2/` |
| `analyse.py` | `analysis/analyse_d4.py` |
| `analyse_swap.py`, `analyse_h8.py`, `analyse_phase2.py`, `deep_checks.py`, `stale_operand.py`, `verify_claims.py`, `p3_probe.py` | `analysis/` |
| `test_gridcore.py` | `tests/test_grid.py` |
| `logs/runner.sh`, `logs/jobs/*.sh`, `logs/q_*.sh`, `logs/step*.sh` | `jobs/runner.sh`, `jobs/{queue,done,dropped,hold}/`, `jobs/history/` |
| `README.md` (original design) | `docs/DESIGN_ORIGINAL.md` |
| `RETHINK.md`, `REVIEW2_VALIDATION.md`, `REVIEW3_DEEP.md`, `INDEPENDENT_REVIEW.md`, `AUDIT.md` | `docs/reviews/` |

The refactor (3 Oct) changed no behaviour: prompts and images hash identically, `analysis/verify_claims.py` reproduces
53/53 cited numbers, and the analysis reports regenerate byte-identically.
