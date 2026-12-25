# Re-addressing original states: How vision-language models answer about scenes that changed

Code, prompts, stored model answers and test log for the paper of the same title.

## Reproduce the numbers of the paper (CPU only)

Run from the repository root, after the installation in section 6:

```bash
.venv/bin/python paper/spl/scripts/letter_numbers.py     # task, knockouts, patching, moved tags, over-updates, from the raw answers
.venv/bin/python paper/spl/scripts/letter_tests.py       # the tests behind these results
.venv/bin/python paper/prl/scripts/prl_numbers.py        # adds new layouts, answer formats and the pilot; pools all 94 tests (Holm)
.venv/bin/python paper/prl/scripts/recheck.py            # second implementation of 45 results
python3 paper/prl/scripts/hand_check.py                  # headline numbers by plain counting, with sample rows
```

| Section of the paper | Raw answers (`results/<model>/`) |
|---|---|
| 4.1 Errors are stale | `p1_labelled.jsonl`, `p8_paint.jsonl` |
| 4.2 Answers are read from the original scene | `p3c_knockout.jsonl`, `p3f_pointer.jsonl`, `p11_split.jsonl`, `p10_*.jsonl` |
| 4.3 The question acts as an address | `p12_address.jsonl` |
| 4.4 Moved tags; new layouts | `p23g_routes_conf.jsonl`; `p25_routes_conf.jsonl` with `data/clevr/p25_pairs.json` |
| 4.5 Over-updates | `esc_feature_conf.jsonl`, `esc_featctl_conf.jsonl`, `esc_p16_conf.jsonl` |
| 4.6 Answer format | `p22_conf.jsonl`, `p24_conf.jsonl` |
| 5 Pilot with a latent-reasoning model | `results/lvr-7b/esc_lvr_controls_pilot.jsonl` |

The test log is [docs/PREREG.md](docs/PREREG.md): an internal log with git commit times, not an external registry.

`paper/main.tex` and `paper/main_wacv.tex` are earlier, longer versions of the text. The rest of this file and the
documents in `docs/` were written while the project was running and describe its state at that time.

---

> **New here? Read in this order:** this README → [docs/HANDOFF.md](docs/HANDOFF.md) (current state, rules, ledger)
> → [docs/README.md](docs/README.md) (all documents, notation, file map) → [docs/PROGRESS.md](docs/PROGRESS.md)
> (dated lab notebook) → [docs/PREREG.md](docs/PREREG.md) (the registration and its 28 amendments: an internal
> registration, plans and analysis code committed to git before the data, not an external registry).

---

## 1. The question in one paragraph

When a vision-language model must **update a scene silently** (one forward pass, no written reasoning), what is the
update, and what goes wrong? We test this on **GridSim**: a 3×3 grid of nine distinct colours given as an image, as
row-list text or as labelled text, a sequence of tile **swaps** between named cells, and a question about one cell,
answered with a letter from a per-grid **codebook** (or with the colour word). Every history family for a grid ends in
the same final grid (**endpoint control**), so only the path changes. Answers are read from next-token log-probabilities
over the valid options (**silent forced choice**). Intervals are paired bootstrap intervals that resample grids.

## 2. Status

All studies are complete (P1 to P25 in `docs/PREREG.md`). Sections 3 and 5 below cover the state of October 2026.

## 3. What the paper claims (observed; numbers in the paper, checked by `paper/verify_paper.py`)

1. **Stale answers.** Silent single-token answers after swaps are mostly the queried cell's *original* content, and
   more so as swaps are added at a fixed net effect; repaints that state the new colour rarely produce them (P1, P8).
2. **The answer is fetched from the original entries** (attention knockouts, P3c/P11): text lines or image patches;
   with code answers through the code list. In InternVL and Gemma the same heads read text and images (P3e).
3. **The question carries an address** (interchange at the question tokens, P12): which original cell to read, not the
   colour (labelled text, all four models; with images only InternVL passes the registered test). This extends
   retrieval-time rebinding with address heads shown in text LMs (Oh & Demberg 2026) to images and to failures.
4. **A stale answer is the default address** (the queried cell itself); a correct address repairs 3-swap failures (P12).
   One whole-grid operation almost never redirects it with code answers (P13).
5. **Over-updates** (P15, P16): told to exchange one feature of two objects, all four models often report the
   partner's value for the untouched feature (0.40–0.58 with text grids; also boxes and framed photos), although they
   read the state back correctly and say the feature did not change; the partner's entry causes it (knockout) and the
   question carries the partner's address (interchange, text grids). The strong "feature-blind" form is not general.
6. **The image–text gap depends on the text format:** images beat row lists in all four models but tie with
   (InternVL) or lose to (three models) labelled lines (P1).

**Not claimed** (retired or not supported): that a complete updated scene is computed and then overridden; that the
models "do not update" in any general sense (a changed mapping into unchanged entries is itself a state); a circuit or
an address subspace; that visual advantages in general are text-format artefacts; anything about video or trained
latent reasoning. The full list of forbidden claims is in `docs/NOVELTY_SPRINT.md` and `docs/POSITIONING.md`.

## 4. Repository map

```
README.md              this file
pyproject.toml         makes `gridsim` importable (pip install -e .); versions pinned to those used
requirements-lock.txt  the exact environment (pip freeze of the project venv)
gridsim/               core library: task, prompts, model harness (pinned model revisions), interventions, statistics
experiments/           one runnable script per experiment, grouped by purpose                  → experiments/README.md
analysis/              analyses, decision rules, validators, robustness checks                 → analysis/README.md
jobs/                  the GPU job queue (runner + job scripts: queue / running / done / failed) → jobs/README.md
results/               every result file (one row per scored item), per model, and MANIFEST.json → results/README.md
paper/                 main.tex, supplementary.tex, tables, figures, verify_paper.py             → paper/README.md
docs/                  hand-off, lab notebook, registration, reviews, positioning               → docs/README.md
tools/make_manifest.py writes results/MANIFEST.json (provenance of every committed result file)
tests/                 unit tests for the task code                                            → tests/README.md
explog.jsonl           compute log of the 15 phase-0/phase-1 GPU runs only (later runs: results/MANIFEST.json)
```

## 5. Experiment index

Registered = committed to `docs/PREREG.md` before the data (internal registration). Every amendment, test and outcome,
including the failures, is in the supplement's registration table.

| ID | Question | Script | Results | Am. | Outcome |
|---|---|---|---|---|---|
| E0 | Are D4 rotations/flips trackable silently? | `experiments/d4_feasibility/run_d4.py` | `results/<model>/E0*/` | plan | No: chance at ≥ 3 ops (dropped) |
| H1–H9 | Phase 1 swap contrasts (grids 100–159) | `experiments/swaps/swap_confirm.py` | `swap_confirm.jsonl` | plan, 1–4 | See the registration table |
| P1 | Image vs row-list vs labelled text (grids 160–219) | `swap_confirm.py --exp p1_labelled` | `p1_labelled.jsonl` | 5, 7, 9 | Image beats row lists, ties/loses to labelled text |
| P3c, P11 | Which entries and routes deliver the answer (knockouts) | `experiments/mechanism/p3c_knockout.py`, `p11_readout.py` | `p3c_knockout*.jsonl`, `p11_split.jsonl` | 10, 11, 21 | Original entries, through the code list; steps through the question |
| P3e, P3f | Heads shared by text and image; steps hidden | `experiments/mechanism/p3e_heads.py`, `p3e_transfer.py`, `p3f_pointer.py` | `p3e_*`, `p3f_pointer*.jsonl` | 13, 14 | Shared heads, causal transfer (InternVL, Gemma) |
| P5′ | Written reasoning | `experiments/phase2/p5_cot.py` | `p5b_cot_labelled.jsonl` | 7, 12 | Helps InternVL and the 7B; Gemma writes the right grid, answers the original |
| P7 | Shapes instead of colours | `experiments/phase2/p7_shapes.py` | `p7_shapes.jsonl` | 5 | Same format pattern |
| P8 | Swaps vs repaints | `experiments/phase2/p8_paint.py` | `p8_paint.jsonl` | 15 | Stale answers specific to traced updates (4 of 4) |
| P9, P9b, P9c | Where the queried cell is named | `experiments/phase2/p9_query_first.py`, `p9b_position.py`, `p9c_anchor.py` | `p9_*.jsonl`, `p9c_anchor.jsonl` | 16, 17, 21 | Naming first helps; naming after can anchor |
| P10 | Natural photos in the tiles | `experiments/phase2/p10_objects.py` | `p10_*.jsonl` | 18–20 | Registered in the 32B: all three primaries pass |
| P12 | Interchange: does the question carry an address? (grids 340–399) | `experiments/mechanism/p12_address.py` | `p12_address.jsonl` | 22, 23 | Address in all labelled-text arms; image code arms fail in the 7B and Gemma |
| P13 | One global operation (grids 460–519) | `experiments/phase2/p13_transforms.py` | `p13_*.jsonl` | 24, 25 | Stale answers dominate; code-list fetch general |
| P14 | Where vs what (grids 520–579) | `experiments/phase2/p14_compose.py` | `p14_compose.jsonl` | 26 | Supplement only; no novelty increase |
| P15 | Over-updates (grids 580–619, 640–679; sets 1000–1119) | `experiments/escape/feature_swap.py` and siblings | `esc_*_conf.jsonl` | 27 | Over-update in every measurable arm; feature-blind form not general |
| P16 | Interchange on over-updates (grids 680–719) | `experiments/escape/p16_interchange.py` | `esc_p16_conf.jsonl` | 28 | Partner's address, all four models |

## 6. Reproduce

```bash
python3 -m venv --system-site-packages .venv            # reuses the system torch 2.9.1+cu129
.venv/bin/pip install -r requirements-lock.txt           # the exact versions that produced every result
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD             # weights load at the revisions pinned in gridsim/harness.py
.venv/bin/python tests/test_grid.py && .venv/bin/python tests/test_swaps.py
.venv/bin/python paper/verify_paper.py                   # every number in the paper vs the results; exit 1 on any failure
.venv/bin/python analysis/p15_validate.py                # also p14_validate.py, p16_validate.py: rebuild every answer
.venv/bin/python analysis/pair_sensitivity.py            # post-hoc: P12/P16 decisions with source-target pair resampling
.venv/bin/python analysis/option_mass.py                 # answer validity per condition
.venv/bin/python tools/make_manifest.py                  # provenance manifest (results/MANIFEST.json)
```
Hardware: one NVIDIA A100 40 GB. Qwen2.5-VL-32B and Gemma-3-27B run with NF4 4-bit language models (vision encoders in
bf16); all other models run in bf16. Run scripts from the repository root (they write to `results/<model>/`).
`analysis/analyse_phase2.py <section>` rewrites `results/phase2_report.txt` (restore with git checkout).

## 7. Conventions (full glossary in [docs/README.md](docs/README.md))

- **Conditions:** `A` image grid · `B` row list · `L` labelled lines · `L2` labelled lines, shuffled · `H` ASCII grid ·
  `E` row list padded to the image's token count · `G` row list rendered as an image.
- **Families** (all end at the same grid): `minimal` 1 swap · `noncancel3` / `noncancel5` 3 / 5 genuine swaps · `noop3` 1
  swap + 2 inert steps · `filler3` 1 swap + non-step filler · `chain2` 2 swaps (different endpoint).
- **Answer modes:** `colour` (the colour word) · `code` (a letter from a per-grid codebook: one extra lookup).
- **Capture** = **stale**: the answer is the queried cell's *original* colour (or its code).
- **Prefill:** the assistant turn starts with `Answer:` or `Answer: **`, chosen per model by a rule fixed before the
  confirmatory runs (the higher minimum option mass on pilot grids). Option mass per condition: `results/option_mass.json`.

## 8. Research integrity

Hypotheses and decision rules are registered in [docs/PREREG.md](docs/PREREG.md) before the data they govern (an
internal registration with local git commit times, not an external registry). The studies were designed in sequence, each after the results and pilots before it. Exceptions
and accidents are disclosed in the registration log (H9, H10, the partial P12 analysis run, the P14 prefill accident).
Provenance: `results/MANIFEST.json` lists every committed result file with its row count, SHA-256 and first/last
commit, every job script with its runner start/end times, the pinned model revisions, the library versions and the
Imagenette tree hash. `explog.jsonl` covers only the first 15 GPU runs. Before 7 Oct 2026 the job runner logged
"exit 0" for every job and moved jobs to `done/` before running them, so those log lines are not evidence of success;
the study validators (`analysis/p14_validate.py`, `p15_validate.py`, `p16_validate.py`), which rebuild every answer from
the seeds and check completeness, are. `paper/verify_paper.py` reports its checks by source (raw rows, saved
summaries, local attention arrays, report strings, paper text); not all of them are independent recomputations.
