# Silent state tracking in vision-language models: image vs text states

Working repository for an **archival 8-page paper** at the *Latent Visual Reasoning: Perception, Imagination, and
Multimodal Thought* workshop @ WACV 2027 ([CFP](https://chenliu-1996.github.io/LVR-WACV2027/); deadline
**10 Oct 2026, AoE**; WACV 2027 author kit; OpenReview).

> **New here? Read in this order:** this README → [docs/README.md](docs/README.md) (all documents, notation, file
> map) → [docs/PROGRESS.md](docs/PROGRESS.md) (dated lab notebook, newest first) → [docs/PREREG.md](docs/PREREG.md)
> (pre-registration and every amendment; an internal registration: plans and analysis code committed to git before
> the data, not an external registry).

---

## 1. The question in one paragraph

When a vision-language model must **update a state silently** (one forward pass, no chain of thought), does it matter
whether the state is given as an **image** or as **text**, and does any difference grow with the number of updates?
The original hypothesis was a *visual depth tax*: image-encoded states would degrade faster as silent updates
accumulate. We test this on **GridSim**: a 3×3 grid of nine distinct colours, a sequence of tile **swaps** between
named cells, and a question about one cell (answered with the colour word, or with a letter from a per-grid
**codebook**, which adds one lookup step). Every history family for a given grid ends in the same final grid
(**endpoint control**), so only the path changes. Answers are read from next-token log-probabilities over the valid
options (**silent forced choice**). Statistics are 95% bootstrap CIs that resample grids (items are clustered by grid).

## 2. Status (updated Sun 4 Oct 2026, ~03:00 IST)

| Phase | State |
|---|---|
| Phase 0: rotations / flips (D4) feasibility | Done. Infeasible silently for every model (all near chance at ≥ 3 operations) |
| Phase 1: confirmatory swap experiments (grids 100–159; Qwen2.5-VL-32B, -7B, InternVL3.5-8B) | Done |
| Phase 2: P1 labelled-text baseline (fresh grids 160–219; 32B, InternVL, 7B) | Done |
| Phase 2: Gemma-3-27B (non-Qwen language model) | Done (3 Oct): P1 replicates; H10 only partly holds (see finding 3) |
| Phase 2: mechanism, InternVL (P3a′: no conclusion; **P3c knockout: stale source-state route at the question**; P3b probes done) | Done (3 Oct) |
| Phase 2: P7 shapes (32B, InternVL), P5′ chain-of-thought (InternVL) | Done (3 Oct): both as registered |
| Phase 2: P3c extension (Gemma-27B, 7B; colour mode for InternVL and 7B; Amendment 11) | Done (3 Oct): question route delivers the stale answer in all 3 models; registered rule met in 2 of 3 (Gemma's update uses the queried line) |
| Phase 2: heads, timing and transfer (P3e, P3f, Amendments 13–14; InternVL, 7B, Gemma) | Done (3–4 Oct): see finding 6 |
| Phase 2: repaint vs swap (P8, Amendment 15; four models) | Done (4 Oct): primary passes in all four (finding 7) |
| Phase 2: ask-first and where the cell is named (P9, P9b, Amendments 16–17; four models) | Done (4 Oct): finding 8 |
| Phase 2: natural photos of objects in the tiles (P10, Amendments 18–20) | Done (4 Oct): registered in the 32B (3 primaries pass); InternVL/Gemma/7B exploratory; colour-chosen heads on photos fail the registered test (finding 9) |
| Writing | Not started; story freeze Tue 6 Oct 12:00 IST |

## 3. Findings so far (observed; full tables in [docs/PROGRESS.md](docs/PROGRESS.md))

1. **No visual depth tax** (pre-registered H5). With the endpoint fixed, the image–text gap does not move against the
   image as genuine updates are added: Qwen2.5-VL-32B +0.045 [−0.007, +0.097], InternVL3.5-8B +0.045 [−0.005, +0.090]
   at 3 swaps (one-sided 95% bounds exclude any tax). Against labelled text the picture is model-specific (finding 3).
2. **"Images are tracked better than text" is a text-format artefact** (P1, four models, fresh grids). The row-list
   text format (`Row 2: yellow, brown, black`) makes the model locate the k-th word of a row; giving the same state as
   labelled lines (`middle-right: black`) removes every image advantage. Code mode, image − text, pooled 1 and 3 swaps:

   | Model | vs row list | vs labelled lines |
   |---|---|---|
   | Qwen2.5-VL-32B (4-bit) | +0.212 [+0.185, +0.238] | **−0.072 [−0.100, −0.042]** |
   | InternVL3.5-8B | +0.153 [+0.128, +0.179] | +0.010 [−0.016, +0.036] |
   | Qwen2.5-VL-7B | +0.079 [+0.060, +0.098] | **−0.057 [−0.082, −0.032]** |
   | Gemma-3-27B (4-bit; confirmatory) | +0.160 [+0.135, +0.187] | **−0.209 [−0.243, −0.174]** |

3. **Read-vs-update crossover: model-specific, not general** (H10; discovered in three models, tested on Gemma).
   Labelled text is the easiest format to *read*. In InternVL and the 7B it collapses below chance as silent updates
   accumulate, with most answers being the cell's *original* colour (source-state capture). Code mode, labelled / image:

   | Model | 1 swap (labelled / image) | 3 swaps | 5 swaps | labelled answers = original colour, 1 → 5 swaps |
   |---|---|---|---|---|
   | Qwen2.5-VL-32B | 0.760 / 0.632 | 0.222 / 0.207 | 0.158 / 0.135 | 0.21 → 0.49 |
   | InternVL3.5-8B | 0.555 / 0.422 | **0.060** / 0.213 | **0.025** / 0.118 | 0.43 → 0.92 |
   | Qwen2.5-VL-7B | 0.357 / 0.228 | **0.032** / 0.047 | **0.012** / 0.062 | 0.40 → 0.87 |
   | Gemma-3-27B | 0.950 / 0.683 | 0.332 / 0.180 | 0.143 / 0.077 | 0.05 → 0.59 (image 0.16 → 0.66) |

   Gemma (confirmatory): the registered code-mode test holds (+0.115 [+0.070, +0.162]) but the colour-mode test and the
   capture test reverse (labelled text captures *less* than the image). An exploratory scale check (share of
   above-chance accuracy kept from 1 to 3 swaps) shows the image holding up better only in InternVL (+0.444); the 32B
   is even (+0.013) and Gemma favours labelled text (−0.143). So the absolute-difference test mostly reflects labelled
   text starting near ceiling; the genuine collapse is specific to InternVL and the 7B.
4. **Why stale answers win: a question-time route to the original state** (P3c, InternVL, fresh grids 220–279; registered
   before data). Hiding the queried cell's given line ("top-middle: yellow") from the **question tokens only** raises
   3-swap accuracy from 0.068 to 0.352 and cuts stale answers from 0.80 to 0.02; hiding it from the swap steps changes
   nothing. Positive control (hide the cell holding the correct colour): accuracy → 0.000. Among the remaining non-stale
   answers 0.33 are correct (chance 1/8). What this supports: information sufficient for the correct answer is present,
   and a causally accessible stale source-state route, used by the question between layers 9 and 18 of 36, wins the
   competition at the answer. It does not show that a complete updated grid is built and then overwritten (models can
   aggregate state at the query; Tang et al., ICML 2026). The image arm shows the same route, more weakly (0.225 →
   0.323). **Extension (Amendment 11):** registered result also in the 7B (0.053 → 0.177) and without the codebook
   (InternVL and 7B, colour mode). In Gemma, hiding the line from the question alone has the same effect (secondary
   analysis: labelled stale 0.48 → 0.003, accuracy +0.105; image 0.58 → 0.04), but its registered test (hide from all
   later tokens) fails because Gemma's swap processing also reads the queried line; the cross-model rule (2 of 3) is
   met. The fresh-grid replication of the collapse is confirmatory (labelled 0.068, upper bound 0.085 < 1/9). Probes
   agree (updated colour decodable on stale answers for 32B image and labelled text and InternVL labelled text; not
   for row lists). **Addressability** (the question naming the same key as the state line) amplifies stale answers only
   in some models (InternVL, 7B); it is not necessary (images are fetched stale through the question too) and not
   sufficient (Gemma's labelled text is less stale than its image).
5. **Written reasoning helps two models, and exposes the override in the third** (P5′, Amendments 7 and 12; same 40 + 40
   items per model). Stale answers at 3 swaps (labelled text), silent → written: InternVL 0.85 → 0.15 (registered
   +0.70 [+0.53, +0.85]); 7B 0.85 → 0.35 (+0.50 [+0.33, +0.65]); Gemma 0.43 → 0.23 (+0.20 [+0.00, +0.40], no reduction
   shown). Exploratory: in 21 of Gemma's 22 stale written answers, its own written final grid shows the **correct**
   value at the queried cell, so the original value is retrieved at the answer step even after a correct explicit
   update (InternVL 2 of 9, 7B 5 of 28). **Not about colour words** (P7, shapes): the image beats row-list text (+0.29
   32B, +0.09 InternVL) but not labelled text (−0.01, −0.09).
6. **The lookup: which heads, and when** (P3e/P3f, Amendments 13–14). The heads that read the queried and source
   entries at the question are largely **the same for text and image** (Spearman ρ across heads 0.85 InternVL, 0.90
   Gemma; 11 of the top 16 shared in both, p < 1e-18), and the sharing is **causal across modalities**: hiding the
   queried entry in the 64 heads chosen on text removes image stale answers about as well as the image's own heads
   (InternVL +0.253 vs +0.217; Gemma +0.257 vs +0.253 at k = 16), and vice versa (InternVL +0.283 vs +0.310); random
   heads do nothing. With the swap steps hidden from the question, answers become the original value (stale 0.99 /
   0.88 InternVL text / image, 0.99 7B, 1.00 / 0.84 Gemma); the steps are still needed at half depth and no longer by
   three-quarters, after the entries are fetched. The lookup is specific but distributed (top-64 heads remove 0.2–0.5;
   in Gemma's text arm only 0.08 of 0.45).
7. **Stale answers are specific to traced updates** (P8, Amendment 15, fresh grids 280–339). With 3 operations and the
   same net change, swaps leave 0.42–0.83 stale answers (labelled text) while repaints that state the new colour leave
   0.02–0.19, with 0.79–1.00 accuracy; primary passes in all four models (+0.358 to +0.763).
8. **Where the queried cell is named matters** (P9/P9b, Amendments 16–17). Named before the text state, it reduces stale
   answers in all four models (+0.047 to +0.442); named after the state is in context, it helps less (primary passes in
   3 of 4) and can **anchor the original value**: more stale answers in InternVL, the 7B and Gemma (e.g. 7B image −0.285).
   Static-VQA precedent (Abhinandan et al. 2026) finds echoing the question around the image helps; for state tracking
   our image "before" condition (an echo) gives at most small gains, except the 32B (+0.227).
9. **Natural photos** (P10, Amendments 18–20; Imagenette objects in the same tiles). Registered in the 32B (the only
   model to pass the pilot rules): stale answers 0.29 at 3 swaps (chance 0.11, 0.09 at 1 swap); hiding the queried photo
   from the question cuts them to 0.16, hiding the correct photo cuts accuracy 0.34 → 0.18, and without the swap steps
   0.77 of answers are the original object; the steps are still needed at half depth. Exploratory in InternVL, Gemma
   and the 7B (stale 0.33, 0.63, 0.75), with the same two-stage signature in InternVL and Gemma. Colour-chosen heads
   carry the photo lookup in Gemma (0.335 of 0.377) but little in InternVL (0.045 vs 0.015 random) and the 32B
   (registered test fails; +0.040 over random even with 256 heads). Text–image head overlap on colour grids also holds
   in the 32B (ρ 0.877).
10. **What did not hold:** the pre-registered "pixel channel" account (H3), a general "inert steps hurt text" effect (H6
   is a row-list effect), any claim that chain-of-thought dissociates the modalities (H7 hit ceiling), P3a′
   (answer-position masking; positive control failed), "a few heads carry the lookup" (top-16 not enough), and
   "attention balance predicts the answer" (1 of 3 models).

## 4. Repository map

```
README.md            this file
pyproject.toml       makes `gridsim` importable (pip install -e .)
gridsim/             core library: task, prompts, model harness, interventions, statistics   → gridsim/README.md
experiments/         one runnable script per experiment, grouped by purpose                  → experiments/README.md
analysis/            analyses, decision rules, robustness checks, claim verification         → analysis/README.md
jobs/                the GPU job queue (runner + job scripts: queued / done / dropped / hold) → jobs/README.md
results/             every result file (one row per scored item), per model                  → results/README.md
docs/                lab notebook, pre-registration, reviews, original design                → docs/README.md
tests/               unit tests for the task code                                            → tests/README.md
explog.jsonl         compute log: one line per GPU run (model, passes, runtime, VRAM, args)
```

## 5. Experiment index

| ID | Question | Script | Results | Registered | Outcome |
|---|---|---|---|---|---|
| E0 | Are D4 rotations/flips trackable silently? | `experiments/d4_feasibility/run_d4.py` | `results/<model>/E0*/` | CP2 plan | No: chance at ≥ 3 ops |
| Pilot | Swap task, controls, format check (grids 0–19) | `experiments/swaps/swap_pilot.py` | `swap_pilot*.jsonl` | n/a (pilot) | Prefill rule; hypotheses |
| H1–H9 | Confirmatory swap contrasts (grids 100–159) | `experiments/swaps/swap_confirm.py` | `swap_confirm.jsonl` | PREREG + Am. 1–4 | See PROGRESS (2 Oct) |
| H7 | Chain-of-thought, 5 swaps | `experiments/swaps/swap_cot_confirm.py` | `swap_cot_confirm.jsonl` | PREREG | Ceiling: inconclusive |
| H8 | Late access to state tokens (7B) | `experiments/mechanism/h8_mask.py` | `h8_mask.jsonl` | Am. 2 | Guarded: access necessary |
| P1 | Is the image advantage a text-indexing artefact? | `experiments/swaps/swap_confirm.py --exp p1_labelled` | `p1_labelled.jsonl` | Am. 5 | Yes, in all 4 models |
| H10 | Depth × text format (labelled text) | P1 data | `p1_labelled.jsonl` | Am. 7, 9 | Gemma: H10a holds, H10b/c reverse; model-specific |
| G27 | Gemma-3-27B: competence + P1 | `swap_pilot.py`, `swap_confirm.py` | `results/gemma3-27b-4bit/` | Am. 5, 9 | Done; P1 replicates |
| P3a′ | Is labelled-text capture late re-reading of the queried line? | `experiments/mechanism/p3_line_mask.py` | `p3_line_mask.jsonl` | Am. 8 | Positive control failed: no conclusion |
| P3c | Attention knockout: is the update computed under the stale answer, and which route carries the stale colour? | `experiments/mechanism/p3c_knockout.py` | `p3c_knockout[_colour].jsonl` | Am. 10, 11 | Computed but overridden via the question route (InternVL, 7B); Gemma: question route yes, all-route primary no |
| P3b | Is the updated colour decodable when the model copies? | `experiments/mechanism/p3_probe_dump.py` + `analysis/p3_probe.py` | `p3_hidden_*.npy` (not in git), `p3_probe.txt` | Am. 5, 7 | Done: decodable on stale answers for image + labelled (32B), labelled (InternVL); not row lists |
| P5′ | Does chain-of-thought rescue labelled text after many operations? | `experiments/phase2/p5_cot.py` | `p5b_cot_labelled.jsonl` | Am. 7, 12 | InternVL, 7B: yes; Gemma: no (writes the right grid, answers the original value) |
| P7 | Do the effects hold for shapes instead of colours? | `experiments/phase2/p7_shapes.py` | `p7_shapes.jsonl` | Am. 5 | Done: image > row list, not > labelled (as with colours) |
| P2, P4, P6 | Legend 2×2, inert wording, robustness of image − row list | `experiments/phase2/` | n/a | Am. 5 | **Dropped** before data (Am. 6: premises false after P1) |

## 6. Reproduce

```bash
python3 -m venv --system-site-packages .venv            # uses the system torch (2.9.1+cu129 on our VM)
.venv/bin/pip install -e . "transformers>=4.57" accelerate bitsandbytes qwen-vl-utils statsmodels scikit-learn pandas scipy "jinja2>=3.1"
export HF_HOME=$PWD/hf_cache                            # model weights; Gemma needs an HF token with licence access
.venv/bin/python tests/test_grid.py --tokenizer          # task unit tests
.venv/bin/python experiments/swaps/swap_confirm.py --model qwen2.5-vl-7b --prefix "Answer:" --grids 160-219 \
    --exp p1_labelled --conds A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf --modes colour code \
    --code-conds A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf
.venv/bin/python analysis/analyse_phase2.py p1           # applies the pre-registered P1 decision rules
.venv/bin/python analysis/verify_claims.py               # re-computes every number cited in the reviews (53/53)
```
Hardware: one NVIDIA A100 40 GB. Qwen2.5-VL-32B and Gemma-3-27B run with NF4 4-bit language models (vision encoders in
bf16); all other models run in bf16. Run scripts from the repository root (they write to `results/<model>/`).

## 7. Conventions (full glossary in [docs/README.md](docs/README.md))

- **Conditions:** `A` image grid · `B` row list · `L` labelled lines · `L2` labelled lines, shuffled · `H` ASCII grid ·
  `E` row list padded to the image's token count · `G` row list rendered as an image.
- **Families** (all end at the same grid): `minimal` 1 swap · `noncancel3` / `noncancel5` 3 / 5 genuine swaps · `noop3` 1
  swap + 2 inert steps · `filler3` 1 swap + non-step filler · `chain2` 2 swaps (different endpoint).
- **Answer modes:** `colour` (the colour word) · `code` (a letter from a per-grid codebook: one extra lookup).
- **Capture** = the answer is the queried cell's *original* colour (or its code).
- **Prefill:** the assistant turn starts with `Answer:` or `Answer: **`, chosen per model by a fixed rule so that ≥ 97%
  of next-token probability lands on valid answers.

## 8. Research integrity

Hypotheses and decision rules are registered in [docs/PREREG.md](docs/PREREG.md) **before** the data they govern;
each amendment is dated and its git commit time can be checked against the data timestamps in `explog.jsonl`. Exceptions
are stated openly: H9 cannot be shown to precede the 32B data (it was committed after them), and H10 is a discovery in
three models (registered before analysis only for the 7B). Pilot grids (0–19), confirmatory grids (100–159) and fresh
phase-2 grids (160–219) never overlap. Every number cited in the review documents is re-computed by
`analysis/verify_claims.py`.
