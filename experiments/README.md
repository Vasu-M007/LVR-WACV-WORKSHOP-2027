# experiments/: one runnable script per experiment

Run every script **from the repository root** (outputs go to `results/<model>/`). Every runner is **resumable**: it
skips items already in its output file. GPU runs normally go through the job queue in [../jobs/](../jobs/), which
records the exact command used for each result. Hypothesis IDs refer to [../docs/PREREG.md](../docs/PREREG.md).

## d4_feasibility/: phase 0, rotations and flips (superseded)

| Script | What it does | Output | Status |
|---|---|---|---|
| `run_d4.py` | E0: D4 operations (rotate / mirror the whole grid) under endpoint-fixed families; image vs text; colour and code modes | `results/<model>/E0*/results.jsonl` | Done: all models near chance at ≥ 3 operations → task abandoned |
| `check_harness.py` | GPU sanity checks of the harness (visual-token counts, batching, greedy = forced choice, length matching) | stdout | Done (2 Oct) |
| `diag_cot.py` | Can the 7B rotate a grid even with chain-of-thought? | `results/qwen2.5-vl-7b/diag_cot_n3.json` | Done: no (2/28 rotations) |
| `diag_swap.py` | First tile-swap diagnostic (the pivot) | `results/<model>/diag_swap*.jsonl` | Done (numbers superseded by the prefill fix) |

## swaps/: the swap task (phase 1 and the general runner)

| Script | What it does | Output | Status |
|---|---|---|---|
| `swap_pilot.py` | Pilot on grids 0–19: conditions A/B/H/G/E (colour) and A/B (code). Args: `model n_grids prefix [all\|colour]` | `swap_pilot.jsonl` (prefill `Answer:`) / `swap_pilot_boldprefix.jsonl` (`Answer: **`) | Done for 32B, 7B, InternVL, Gemma-12B (failed competence), Gemma-27B (passed) |
| `choose_prefix.py` | The pre-registered **prefill rule**: of the two prefills, take the one with the higher minimum option mass over the colour conditions on the pilot. `--report` prints masses and 1-swap accuracy | stdout | Used for every model |
| `swap_confirm.py` | **The general runner.** Any grid range, conditions, answer modes; all six families; readback. Args: `--model --prefix --grids --conds --modes --code-conds --exp` | `results/<model>/<exp>.jsonl` | Used for H1–H9 (`--exp swap_confirm`, grids 100–159) and P1 (`--exp p1_labelled`, grids 160–219) |
| `swap_cot.py` | Pilot chain-of-thought check (32B, grids 0–19) | `swap_cot.jsonl` | Done (superseded by H7) |
| `swap_cot_confirm.py` | **H7**: chain-of-thought on 40 paired 5-swap items (32B) | `swap_cot_confirm.jsonl` | Done: ceiling (inconclusive) |

## mechanism/: what happens inside the model

| Script | What it does | Output | Status |
|---|---|---|---|
| `h8_mask.py` | **H8**: block the answer position from the whole state (row list or image tokens) at layers ≥ ℓ, vs an equal-size block on instruction tokens. `--mode code --exp p3_mask` gives P3a | `h8_mask.jsonl` (7B) | H8 done (guarded); P3a on hold (replaced by P3a′, Amendment 8) |
| `p3_line_mask.py` | **P3a′**: block only ONE cell from the answer position (InternVL): the queried cell's line/patches (*source*), the cell holding the correct colour (*target*, positive control), or an untouched cell (*control*). Tests whether labelled-text capture is late re-reading of the given label. `--limit 8` = smoke test | `p3_line_mask.jsonl` | Done: positive control failed, no conclusion (Amendment 10) |
| `p3c_knockout.py` | **P3c** (Amendment 10): attention knockout. Hide ONE cell (source / target / control) from a route of later tokens (all / swap steps / question + answer) at layers ≥ ℓ; fresh grids 220–279; saves all option scores. Asks whether the model computes the update underneath the stale answer. `--limit 8` = smoke test | `p3c_knockout.jsonl` | Queued (InternVL); Gemma + 7B if the gate passes |
| `p3_probe_dump.py` | **P3b**: answer-position hidden states at every layer for A, B, L (code mode, grids 160–219), for linear probes (`analysis/p3_probe.py`) | `p3_hidden_<cond>.npy` (float16, not in git), `p3_hidden_meta.jsonl` | Queued (32B, InternVL) |

## phase2/: further phase-2 experiments (Amendments 5–9)

| Script | What it does | Output | Status |
|---|---|---|---|
| `p7_shapes.py` | **P7**: nine black shapes drawn (A_shape) vs named in rows (B_shape) or labelled lines (L_shape); shape → letter codebook | `p7_shapes.jsonl` | Queued (32B, InternVL) |
| `p5_cot.py` | **P5′**: chain-of-thought vs silent on the same items; `--conds A_img_grid L_txt_labelled --exp p5b_cot_labelled` (InternVL) | `p5b_cot_labelled.jsonl` | Queued. (P5 with A vs B was dropped) |
| `p2_legend.py` | P2: grid as image/labelled text × codebook as words/colour-swatch legend (second image) | `p2_legend.jsonl` | **Dropped before data** (Amendment 6) |
| `p4_wording.py` | P4: noop3 with other inert-step sentences | `p4_wording.jsonl` | **Dropped as designed** (Amendment 6) |
| `p6_robust.py` | P6: paraphrase / misaligned image / digit codes, image vs row list | `p6_robust.jsonl` | **Dropped before data** (Amendment 6) |

Dropped scripts are kept because they are part of the registered record and may be re-registered in a new design.

## Typical commands

```bash
export HF_HOME=$PWD/hf_cache
# a model's pilot and prefill
.venv/bin/python experiments/swaps/swap_pilot.py internvl3.5-8b 20 "Answer: **" colour
.venv/bin/python experiments/swaps/choose_prefix.py internvl3.5-8b --report
# P1 on fresh grids
.venv/bin/python experiments/swaps/swap_confirm.py --model internvl3.5-8b --prefix "Answer: **" --grids 160-219 \
    --exp p1_labelled --conds A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf --modes colour code \
    --code-conds A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf
# P3a' smoke test, then the full run
.venv/bin/python experiments/mechanism/p3_line_mask.py --limit 8 --layers 18
```
