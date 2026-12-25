# Pre-registration: confirmatory phase (frozen 2 Oct 2026, evening IST)

From this point **no new tasks are explored**. The experiments below confirm or falsify this exact pivot. Anything not
listed here is reported as **exploratory**. Changing a primary analysis after seeing confirmatory data is not allowed.

## Task (fixed)
3×3 colour grid; operations are tile swaps between named cells; silent single-pass forced choice over the 9 colour words
(next-token log-probabilities, log-sum-exp over case variants); assistant prefill fixed per model by the format check
(M1 in REVIEW2_VALIDATION.md). Families for a net swap (a b), all with the same S₀, S_T and answer (endpoint-controlled):
`minimal` (1 swap), `filler3` (1 swap + non-step filler), `noop3` (1 swap + 2 inert numbered steps),
`noncancel3` (3 genuine swaps), `noncancel5` (5 genuine swaps). `chain2` (2 swaps, 3-cycle endpoint) is secondary.
Queries: the cells whose answer differs from the visible colour. Grids: ids **100–159** (fresh; not used in any pilot).

## Conditions (fixed)
A image grid · B text rows · H ASCII grid · E text padded to the image token count · G rows rendered as pixels.

## Models (fixed)
Qwen2.5-VL-32B (NF4, primary), Qwen2.5-VL-7B (bf16), one non-Qwen model in bf16 (chosen by a u = 1 competence check:
image or text minimal accuracy ≥ 0.40 on pilot grids 0–19; the candidate order is fixed in advance: InternVL3.5-8B, then Gemma-3-12B-it).

## Hypotheses, primary contrasts, decision rules
All CIs are 95% paired cluster bootstraps over grids (4,000 resamples). One primary contrast per hypothesis.

| ID | Hypothesis | Primary contrast | Supported if | Falsified if |
|---|---|---|---|---|
| H1 | Silent pixel-state advantage | A − B, pooled over `minimal` + `noncancel3`, per model | CI > 0 in the 32B and in at least one other model | CI includes 0 in the 32B |
| H2 | Not layout or length | A − H and A − E, pooled as in H1 (32B) | Both CIs > 0 | Either CI includes 0 |
| H3 | Partly channel | G − B, pooled as in H1 (32B) | CI > 0 | CI includes 0 or < 0 |
| H4 | Text failures are source-state capture | capture(B) − capture(A) over errors, pooled (32B) | CI > 0 | CI includes 0 |
| H5 | No growth with endpoint-matched history | [A−B](noncancel3) − [A−B](minimal) | CI includes 0 (reported as the falsified depth tax) | n/a (two-sided, descriptive) |
| H6 | Inert steps amplify text capture | [A−B](noop3) − [A−B](minimal) (32B) | CI > 0 | CI includes 0 |
| H7 | Silent-specific | CoT, 5 swaps (`noncancel5`), 40 items per modality (32B) | A − B CoT gap smaller than the silent gap, off ceiling (both < 0.9) | CoT gap ≥ silent gap |
| H8 (causal) | Late access to source-state tokens drives text capture | Mask answer-position attention to state tokens at layers ≥ ℓ vs an equal-size mask on irrelevant instruction tokens (7B, eager attention) | Text capture falls more under the state mask than the control mask (CI on the difference > 0) | Difference CI includes 0 |

## Claims allowed / disallowed
Allowed only if supported: H1–H8 as worded. **Never:** "VLMs reason visually"; "images are better than text for
reasoning"; "visual working memory"; "lexical capture is caused by late-layer attention" (unless H8 holds, and then only
as "access to source-state tokens contributes"); "visual depth tax" (falsified).

## Amendment 1 (2 Oct 2026, ~19:50 IST, before any confirmatory data were run)
Fills in details the frozen plan left open. No hypothesis, contrast or decision rule changed.
- **Prefill rule** (`choose_prefix.py`): from the pilot runs only (grids 0–19, colour mode), of "Answer:" and
  "Answer: \*\*", take the one whose minimum mean option mass over the colour conditions is higher. Outcome for the 32B:
  "Answer: \*\*" (min mass 0.996 vs 0.093).
- **E padding target** = the model's visual-token count (324 for Qwen2.5-VL; 256 for InternVL3.5 at one 448-px tile).
- **Items** (`swap_confirm.py`): 5 nets per grid drawn as in the pilot; queries are the cells whose answer differs from the
  visible colour (2 per net; 3 for `chain2`); `noncancel5` is drawn from its own seed (`nc5-{grid}-{net}`).
  4,440 items per condition and answer mode over 60 grids, including readback of all 9 cells.
- **Statistics** (`analyse_swap.py`): rates are ratio-of-sums within each bootstrap resample of grids.
- **Readback sensitivity (M4):** the primary analysis uses all items. A paired sensitivity analysis drops items whose
  queried or source cell was misread at readback in *any* condition of that grid (`--rb-filter`); reported alongside, never instead.
- **Codebook answer mode** (A, B) is run and reported as **exploratory**.
- **H7** compares the CoT A − B gap with the silent A − B gap on the same 40 paired `noncancel5` items (`swap_cot_confirm.py`).
- **Non-Qwen model:** Gemma-3-12B-it is gated on the Hub (manual licence approval), so only InternVL3.5-8B is tried
  unless the user grants access.

## Amendment 2 (2 Oct 2026, ~20:15 IST, before any H8 data): H8 specification
- **Implementation** (`attnmask.py`, `h8_mask.py`): at text-decoder layers ≥ ℓ, only the **last (answer) query position**
  is blocked from the chosen key positions, via an explicit boolean mask passed to SDPA (equivalent to eager masking).
  Other positions and the vision tower are untouched.
- **Items:** Qwen2.5-VL-7B, prefill "Answer:" (by the prefill rule), confirmatory grids 100–159, families `minimal`,
  `noop3`, `noncancel3`, colour mode. 1,800 items per arm.
- **Masks:** *state* = the row-list tokens (text arm B, 29 tokens) or the 324 image tokens (image arm A). *control* = the
  first N tokens of the instruction sentence ("Apply the following operations …") and then the header sentence, where
  N = the text arm's state size for that grid. *none* = unmasked.
- **Primary:** text arm, **ℓ = 14** (half of 28 layers): capture(control) − capture(state), pooled over the three families.
  Supported if the CI > 0. The sweep ℓ ∈ {0, 7, 14, 18, 21, 24} and the image arm are exploratory.
- **Guard:** if text accuracy under the state mask at ℓ = 14 is ≤ 0.15 (near chance), a capture drop is reported as
  "late access to the state tokens is necessary for any answer", **not** as support for capture-specific re-reading.

## Amendment 3 (2 Oct 2026, ~20:20 IST, before any confirmatory codebook data): H9, added from the pilot
Added **after** seeing the pilot codebook result under format-robust scoring (32B, grids 0–19: A − B pooled +0.220
[+0.158, +0.283]; capture given error B − A +0.137 [+0.046, +0.224]). Labelled as pilot-derived in the paper.

| ID | Hypothesis | Primary contrast | Supported if | Falsified if |
|---|---|---|---|---|
| H9 | An extra output lookup (shared codebook) magnifies the pixel-state advantage via source-state capture | 32B, codebook mode: (a) A − B pooled over `minimal` + `noncancel3`; (b) capture given error B − A, pooled | Both CIs > 0 | Either CI includes 0 |

### Integrity note on Amendment 3 (added 2 Oct 2026, ~23:35 IST, independent review)
Git shows Amendment 3 committed at 16:16 UTC, **after** the 32B confirmatory codebook data were generated (finished
15:44 UTC). The text was written before that run, but this cannot be verified, so **H9 is not described as pre-registered
for the 32B**. InternVL's codebook data (~16:21–16:27 UTC) were produced after the commit. Paper wording: "discovered in
the 32B pilot, replicated on fresh 32B grids, then replicated in a second model after the hypothesis was committed".

## Amendment 4 (2 Oct 2026, ~22:45 IST, before any Gemma data): a model with a non-Qwen language model
InternVL3.5-8B's language model is **Qwen3-8B** (verified from its config: `Qwen3ForCausalLM`), so it is a different
vision encoder and training recipe but not a different LLM family. The pre-specified next candidate,
**Gemma-3-12B-it** (bf16; SigLIP encoder, one 896-px view, pan-and-scan off, 256 image tokens), is added under the same
rules: prefill by `choose_prefix.py` on pilot grids 0–19; admitted if image or text `minimal` accuracy ≥ 0.40 under that
prefill; confirmatory grids 100–159; colour mode A/B/H/E/G and code mode A/B/G/H/E. InternVL results remain reported
(described as "InternViT + Qwen3 LLM"). The H1 rule ("CI > 0 in the 32B and in at least one other model") is unchanged.

## Amendment 5 (Sat 3 Oct 2026, ~13:35 IST): phase-2 experiments, registered and pushed BEFORE any of their data exist
Motivation: INDEPENDENT_REVIEW.md. Verifiability: this commit precedes every run below (check git log vs explog.jsonl).
Fresh grids **160–219** have never been used. Prefills by `choose_prefix.py` (32B / InternVL / Gemma "Answer: \*\*",
7B "Answer:"). Statistics as before (grid-clustered bootstrap, 4,000 resamples; Holm within each experiment and model).
"Pooled" = `minimal` + `noncancel3`. Chance = 0.111.

**P1: best-case text baseline (positional indexing).** Grids 160–219; conditions A (image), B (row list), L (one line
per cell, "top-left: red", reading order), L2 (same lines, fixed shuffled order); colour and code modes; all six families;
32B, InternVL, 7B (and Gemma-27B if admitted).
- **P1a (primary, per model, code mode):** Δ_L = A − L and Δ_B = A − B, pooled, same grids. "Indexing does **not**
  explain the composition deficit" if Δ_L's CI > 0 **and** Δ_L ≥ 0.5 × Δ_B. "Indexing explains it" if Δ_L's CI includes 0
  or Δ_L < 0. Otherwise "partially explained".
- **P1b:** the same rule in colour mode (the plain image advantage).
- **P1c:** L2 − L, pooled, both modes (two-sided, descriptive).
- **P1d:** fresh-grid replication of H1 (colour A − B) and H9a (code A − B): CI > 0.

**G27: Gemma-3-27B-it** (NF4 language model; vision tower and projector kept in bf16). Prefill rule and competence rule
(u = 1 accuracy ≥ 0.40, image or text, colour mode) on pilot grids 0–19 exactly as for the other models. If admitted:
P1 on grids 160–219, then grids 100–159 with the PREREG conditions (A/B/H/E/G, colour + code); H1–H6 and H9 are
evaluated as for the other models (for Gemma, H9 is a pre-registered replication).

**P3: mechanism of the composition failure (32B, code mode, grids 160–219, pooled families).**
- (a) Answer-position masking as in H8 (layers ≥ ℓ, ℓ ∈ {0, 16, 32, 40, 48, 56} of 64): *state* mask = the row-list
  tokens (B) or the image tokens (A); *control* = an equal number of instruction / header tokens (N = B's state size).
  **Primary:** arm B, ℓ = 32: source-code rate(control) − source-code rate(state), CI > 0. Guard: if B's accuracy under
  the state mask is ≤ 0.15 the result is worded "late access to the state is necessary for answering", not
  "capture comes from late re-reading". Arm A is secondary.
- (b) Linear probes at the answer position, every layer, unmasked passes for A, B, L: multinomial logistic regression
  (standardised features; L2 strength from {0.01, 0.1, 1} by 5-fold CV on train grids 160–199; test grids 200–219).
  Targets: the **updated** colour (the answer's colour) and the **source** colour (the queried cell's original colour).
  The probe layer is chosen on training data only. **Primary:** on test items whose answer is the *source* code, is the
  updated colour decodable (accuracy above the 97.5th percentile of a label-shuffled probe), for B and for A?
  Pre-stated reading: decodable → "computed but not used"; not decodable → "the update is not computed".

**P4: inert-step wording (H6).** Grids 100–159, the confirmatory `noop3` sequences, A and B, colour mode, 32B and
InternVL, with NOOP text W1 "Do nothing in this step." and W2 "Take a short pause." (W0, the original wording, is the
existing data). **Primary (32B):** [A − B](noop3, W1) − [A − B](minimal), CI > 0 → H6 is reported as wording-robust;
otherwise H6 is reported as specific to the "keep the tiles where they are" wording.

**P2: state format × codebook format.** Grids 160–219, code mode, readback + `minimal` + `noncancel3`, 32B and InternVL.
State {A image, L labelled text} × codebook {word list (as in P1), legend image (a second image: one row per colour,
a swatch and its code letter, in the same random order as the word codebook)}. **Primary:** the interaction on pooled
accuracy, [L_legend − L_words] − [A_legend − A_words]; a lexical-copying account predicts > 0. Secondary: composition
shortfall per cell (using each cell's own zero-swap readback), source-code rates.

**P5: CoT off-ceiling.** InternVL, code mode, grids 160–219, 40 paired items each from `minimal` and `noncancel3`
(seed `cot5-<family>`), arms A and B, greedy, ≤ 1,200 new tokens, parser = last "Answer: <letter>". **Primary:** (silent
A − B) − (CoT A − B) on the same 80 items, item bootstrap, CI > 0 → the deficit is specific to silent computation.

**P6: robustness.** Grids 160–219, code mode, pooled, A vs B, 32B and InternVL: (i) paraphrased instruction and
question; (ii) the grid drawn misaligned with the 28-px patches (7-px offset on a 490-px canvas); (iii) digit codes 1–9.
Holds if, per variant, A − B keeps its sign with CI > 0 and ≥ 50% of the P1 A − B estimate.

**P7: content other than colour.** Grids 160–219, code mode, pooled, 32B and InternVL: nine black shapes (circle,
square, triangle, star, heart, cross, diamond, moon, arrow) drawn (A_shape) vs named in rows (B_shape) and labelled
(L_shape). **Primary:** A_shape − B_shape and A_shape − L_shape, CI > 0.

## Amendment 6 (Sat 3 Oct 2026, ~14:45 IST): experiments dropped after P1, with data-based reasons, before any of their data
P1 (32B) showed that every image advantage was a property of the row-list text format (labelled text beats the image).
Each remaining experiment's premise was re-checked on the P1 data (`results/qwen2.5-vl-32b-4bit/p1_labelled.jsonl`):
- **P2 dropped.** Premise (the image composes update + lookup better than text) is false against labelled text:
  composition shortfall image 0.229 vs labelled 0.195, difference +0.033 [−0.012, +0.077]. Only the row list has an
  excess shortfall (0.400), which is the indexing failure examined by P3.
- **P4 dropped as designed** (image vs row list). Its premise (inert steps hurt text more) is false against labelled text:
  inert-step drop image 0.283, row list 0.402, labelled 0.163, labelled-shuffled 0.107; image − labelled +0.120
  [+0.075, +0.165]. Any inert-step claim in the paper is therefore descriptive only, unless a redesigned P4 is registered.
- **P6 dropped.** It tests the robustness of image − row list (+0.212), which P1 identified as a format artefact
  (image − labelled −0.072, image − labelled-shuffled −0.120).
- **Gemma-27B on grids 100–159 dropped as redundant.** All its conditions are position-indexed text formats; Gemma's
  P1 run (A/B/L/L2, all families, fresh grids) contains every contrast still in question, including depth.
- **P5 pending:** decided after InternVL's P1 result.

## Amendment 7 (Sat 3 Oct 2026, ~14:55 IST): H10 (depth x text format) and P5', registered after the P1 discovery
**Discovery (not pre-registered):** in P1, labelled text beats the image at 1 swap but loses ground as genuine updates
accumulate. Image − L, change from `minimal` to `noncancel3` (code): 32B +0.113 [+0.058, +0.168], InternVL +0.287
[+0.233, +0.342]; InternVL's labelled text falls below chance (code 0.060 at 3 swaps) with 82–92% source-colour answers.
- **H10a (primary, code mode):** [A − L](noncancel3) − [A − L](minimal) > 0 (CI > 0). **H10b (colour mode)**: same.
  **H10c:** capture(L, noncancel3) − capture(A, noncancel3) > 0 (code). Each model separately.
- **Status per model:** Gemma-27B = confirmatory (its P1 data do not exist yet). 7B = registered before analysis but
  after its P1 data generation started (09:11:50 UTC), so not verifiably pre-registered. 32B and InternVL = discovery.
- **P5 as designed (image vs row list) is dropped** (it targets the row-list artefact). **P5':** InternVL, code mode,
  arms A and L, 40 paired items each from `minimal` and `noncancel3` (seed `cot5-<family>`), CoT as before.
  **Primary:** on the same `noncancel3` items, (silent [A − L]) − (CoT [A − L]) > 0 (item bootstrap) → the textual
  depth cost is specific to silent computation. Secondary: CoT capture rates for L and A.
- **P3b extension:** the hidden-state dump and probes are also run on InternVL (same procedure as the 32B).

## Amendment 8 (Sat 3 Oct 2026, ~15:15 IST): P3a replaced by P3a' (queried-line masking), before any of its data
**Reason** (user approved): P3a masks the whole state of the row list, which P1 identified as an indexing artefact,
and has no labelled-text arm; whole-state masks also remove the correct colour, so a capture drop is uninterpretable
(H8's guard fired for that reason). P3a is kept on hold, not run.
**P3a'** (`p3_line_mask.py`): InternVL3.5-8B (36 text layers), code mode, grids 160–219, `minimal` + `noncancel3`,
arms L (labelled text) and A (image). At text layers ≥ ℓ, ℓ ∈ {0, 9, 18, 24, 30}, the answer position is blocked from
ONE cell's tokens: **source** = the queried cell (its labelled line, or its 16 patch tokens; holds the original colour),
**target** = the cell the answer tile came from (holds the correct colour; positive control), **control** = an
untouched cell (in no swap; same token count as the source line where possible); plus an unmasked pass.
- **Positive control (per arm, ℓ = 18, pooled families):** accuracy(control) − accuracy(target), CI > 0. If it fails for
  an arm, no mechanistic conclusion is drawn for that arm at that layer.
- **Primary (L arm, `noncancel3`, ℓ = 18):** capture(control) − capture(source), CI > 0, **and** accuracy(source) −
  accuracy(control) with CI lower bound > −0.05 → "labelled-text capture at depth is late re-reading of the queried
  cell's given label". Capture drop with an accuracy loss → "late access to that line is necessary for any answer".
  No capture drop → "capture is not carried by late reads of that line".
- **Secondary:** the same contrasts for `minimal`, for the image arm, and across the layer sweep (exploratory).
- Statistics: grid-clustered bootstrap, 4,000 resamples.

## Amendment 9 (Sat 3 Oct 2026, ~15:25 IST, before any Gemma-27B data): competence rule for H10
The original competence rule (1-swap colour accuracy ≥ 0.40 from the image **or the row list**) was designed for the
image-vs-row-list hypotheses and **continues to govern H1–H9**. H10 compares the image with **labelled text**, which
models read far better (InternVL 1-swap colour: labelled 0.737 vs row list 0.405). **For H10, a model is admitted if its
1-swap colour accuracy from the image or from labelled text is ≥ 0.40** on pilot grids 0–19 under its chosen prefill.
To apply it, the Gemma-27B pilot gains a labelled-text arm (grids 0–19, colour mode). Gemma-27B's P1 run proceeds if
either rule passes; only the hypotheses whose rule passed are evaluated for it.

## Amendment 10 (Sat 3 Oct 2026, 17:06 IST = commit 5bdeb30, before any of its data): P3c attention knockout
**Why.** P3a′'s labelled-text arm failed its positive control: hiding the target cell's line from the answer position
left accuracy unchanged at every layer (1 swap: 0.557 unmasked vs 0.552 masked at ℓ ≥ 0), so cell information reaches
the answer through earlier positions (as Zhang et al., CVPR 2025, report for VQA). Per Amendment 8 no mechanistic
conclusion is drawn from P3a′. An earlier draft of this amendment (a separate fresh-grid replication, image + labelled
redundancy, coordinate-keyed labels, a no-op wording control) was rejected before any data: its outcomes were either
predictable or confounded. Because the no-op step reads "Keep all the tiles exactly where they are.", which may be
read as cancelling the swap, claims about inert steps (`noop3`) are descriptive only; capture claims rest on the
real-swap families.
**Design** (`experiments/mechanism/p3c_knockout.py`). InternVL3.5-8B (36 text layers), code mode, **fresh grids
220–279**, families `minimal` + `noncancel3` (600 items each), arms L (labelled text) and A (image). At text layers ≥ ℓ,
ℓ ∈ {0, 9, 18, 27} (fractions 0, ¼, ½, ¾ of depth), one cell's tokens are hidden from a route of later query positions:
- cells: **source** = the queried cell q (its line, or its 16 patch tokens; holds the original colour, which is never
  the correct answer because final[q] ≠ q); **target** = the cell whose tile ends at q (holds the correct colour;
  positive control); **control** = an untouched cell (same token count as the source line where possible);
- routes: **all** = every later position; **steps** = the numbered swap steps; **readout** = the codebook and question,
  the chat tail, the prefill and the answer position;
- plus one unmasked pass. All nine option log-probabilities are saved.
Token positions are found by tokenising the prompt with offsets and right-aligning it to each batch row, asserted token
by token (checked on CPU for InternVL, Gemma-3 and Qwen2.5-VL batches before this amendment). In the image arm the
vision encoder mixes patches before the language model, so hiding 16 patch tokens may not remove a cell's colour
completely; the image arm is therefore secondary.
**Analysis** (`analysis/analyse_phase2.py p3c`, committed with this amendment; grid-clustered bootstrap, 4,000 resamples):
- **Replication (confirmatory for InternVL; unmasked pass, fresh grids):** capture(L) − capture(A) in `noncancel3`,
  CI > 0 (H10c); and accuracy(L, `noncancel3`) with upper 95% bound < 1/9 (below chance).
- **Gate (per arm):** acc(control) − acc(target), route all, ℓ = 0, pooled families, CI > 0. If it fails, no
  conclusion is drawn for that arm.
- **Primary (L arm, `noncancel3`, route all, ℓ = 0):** Δacc = acc(source) − acc(control), and U = correct /
  (n − capture) under the source knockout (the share of non-stale answers that are correct; chance 1/8). Δacc CI > 0
  **and** U lower bound > 1/8 → **"computed but overridden"**: the given label suppresses an update the model has
  computed. Otherwise → **"not computed"**: the stale label is a fallback when the update fails.
- **Secondary:** the steps and readout routes at ℓ = 0 (the route whose knockout reproduces the all-route capture drop
  carries the stale colour); the same contrasts in `minimal`; the image arm.
- **Exploratory:** the layer sweep; in the unmasked pass, on capture items, how often the correct colour is the
  model's next choice once the stale colour is excluded (chance 1/8).
- **Extension:** if InternVL's L-arm gate passes, the same design runs on Gemma-3-27B (little labelled-text capture) and
  Qwen2.5-VL-7B (strong capture). For Gemma's cost, its layer fractions may be cut to {0, ½}, decided before its data.

## Amendment 11 (Sat 3 Oct 2026, 18:55 IST = commit 81ff268, before any of its data): P3c extension, validated scope
InternVL's L-arm gate passed (+0.306 [+0.282, +0.329]), which triggers the registered extension. Each run below was
checked against the P1 data (labelled-text and image accuracy at 1 and 3 swaps, stale rate at 3 swaps) and kept only if
it can change a claim:
- **Gemma-3-27B, code mode, arms L and A, layer fractions {0, ½} = layers {0, 31} of 62** (cost; allowed by Amendment
  10). The only non-Qwen model; competent (L 0.95 at 1 swap) and stale at depth (L 0.44, A 0.57 at 3 swaps), with more
  stale answers from the image than from text.
- **Qwen2.5-VL-7B, code mode, L arm only, layers {0, 7, 14, 21}, prefill `Answer:`** (its P1 prefill). The A arm is
  dropped: image accuracy 0.23 at 1 swap and 0.05 at 3 swaps leaves nothing above chance to surface.
- **New, colour mode** (answer with the colour word; no codebook, so the readout route is the question alone): L arm,
  layer fractions {0, ¼, ½, ¾}, on **Qwen2.5-VL-7B** (L 0.80 at 1 swap, stale 0.69 at 3 swaps; prefill `Answer:`) and
  **InternVL3.5-8B** (L 0.74, stale 0.29; prefill `Answer: **`). Tests whether the override depends on the code-mode
  lookup. Gemma is not run in colour mode (labelled-text stale rate 0.05: nothing to remove).
- **Not run:** the 32B (moderate stale rate, high cost); the 7B image arm (above).
**Analysis:** the Amendment 10 rules (gate, primary Δacc and U vs 1/8, routes, layers), per model and answer mode,
`analysis/analyse_phase2.py p3c` (extended to colour-mode files and reduced designs before any of these data). The
fresh-grid replication line applies where both arms exist (Gemma). **Cross-model rule:** the mechanism is reported as
general if, in at least 2 of the 3 code-mode models whose gate passes (InternVL, Gemma, 7B), the primary verdict is
"computed but overridden" **and** the readout-route knockout at ℓ = 0 removes at least half of the all-route drop in
stale answers (capture(control) − capture(source), CI > 0). Otherwise it is reported as model-specific.

## Amendment 12 (Sat 3 Oct 2026, 22:12 IST, before any of its data): chain-of-thought on the 7B and Gemma; alias test rejected
Prompted by an external review. Each proposal was checked against existing data before deciding.
- **Rejected before data: the query-alias ("addressability") test** (state keyed `K7: yellow`, question by cell name).
  The general question it asks is already answered: literal question-state overlap is not necessary for stale
  retrieval (the question-route knockout removes image stale answers, which have no word key: Gemma 0.58 → 0.04,
  InternVL 0.40 → 0.02) and not sufficient (Gemma's labelled text gives fewer stale answers among errors at 3 swaps
  than its image or row list: 0.66 vs 0.70 / 0.76 in code mode, 0.12 vs 0.48 / 0.28 in colour mode). The remaining
  question (does overlap amplify stale answers in InternVL and the 7B?) cannot be cleanly isolated, because removing
  the question's key also removes its match to the swap lines. Addressability is therefore reported as a model-specific
  amplifier, not as the explanation. **Rejected: the inverse query** ("where is green now?"): the colour is also a
  literal key in the state line, so both accounts predict stale answers.
- **Run: P5′ on Qwen2.5-VL-7B and Gemma-3-27B**, the same design and items as InternVL's P5′ (code mode, grids
  160–219, 40 paired items each from `minimal` and `noncancel3`, seed `cot5-<family>`, arms A and L, greedy, ≤ 1,200
  new tokens; silent comparison = each model's P1 answers on the same items). Why both: the 7B is the second model
  whose labelled text collapses below chance (silent, these items: accuracy 0.00, stale 0.85); Gemma is the non-Qwen
  family (stale 0.42 in both arms). InternVL is not re-run.
- **Primary (per model, labelled arm, `noncancel3`):** stale(silent) − stale(CoT) on the same items, item bootstrap
  (4,000), CI > 0 → "stale answers fall with written reasoning". Secondary: the image arm; the original P5′ gap
  contrast. **Guard:** if < 90% of CoT outputs parse, no conclusion for that model and arm.
  (Applied to InternVL's existing P5′ data for reference: +0.700 [+0.525, +0.850].)

## Amendment 13 (Sat 3 Oct 2026, 22:52 IST = commit f07379a, before any of its data): the lookup at head level (P3e) and the move information (P3f)
**Why** (from P3c secondary contrasts, all models and arms): hiding the *source* cell's entry (the correct colour) from
the question alone drops accuracy to about 0 (InternVL labelled, 1 swap: 0.55 → 0.01; Gemma image: 0.68 → 0.13), while
hiding it from the swap steps costs little (0.55 → 0.39); and the correct and the stale value are fetched in the same
layers (InternVL code: hiding either entry stops mattering between layers 9 and 18). Working account: at question time
the model reads the answer from the **original** state, at an address set by the move information (source cell →
correct, queried cell → stale). Related: Prakash et al. 2024 (position-transmitter and value-fetcher heads, static
entity tracking, text), Assouel et al. 2025 (spatial indexing for binding in VLMs), Tang et al. 2026, Oh & Demberg 2026.
**P3e** (`experiments/mechanism/p3e_heads.py`; design in its docstring). Code mode, the P3c items (grids 220–279),
heads chosen on grids 220–249 and tested on 250–279, k ∈ {4, 16, 64}. Models: InternVL3.5-8B (L, A; primary), Gemma-3-27B
(L, A), Qwen2.5-VL-7B (L only, prefill `Answer:`).
- **Primary 1 (per model, L arm): where the lookup heads look predicts the answer.** Lookup heads = top 16 by mean
  attention from the readout positions to the queried + source entries (selection grids). On evaluation items answered
  correctly or stale, AUC of Δ = Σ(attention to source − attention to queried) over those heads, correct vs stale;
  95% grid-bootstrap lower bound > 0.5 → the stale answer is the lookup addressing the queried cell. Image arm secondary.
- **Primary 2 (per model, L arm, `noncancel3`, k = 16): a small set of heads carries the stale lookup** if hiding the
  queried entry in only the top-16 heads (ranked by attention to the queried entry, selection grids) removes at least
  half of the stale answers that hiding it in all heads removes (CI of r_top − ½ r_all > 0) and more than 16 random heads
  matched layer by layer (CI > 0). Otherwise reported as distributed.
- **Secondary (InternVL, Gemma): shared cross-modal heads.** Spearman correlation of per-head lookup scores between the
  text and image arms; overlap of the two top-16 sets vs hypergeometric chance.
**P3f** (`experiments/mechanism/p3f_pointer.py`). The readout positions are hidden from all swap-step tokens, or (control)
from the instruction sentence, at layer fractions {0, ¼, ½, ¾}; same items; InternVL (L, A), Gemma (L, A), 7B (L).
- **Primary (per model, L arm; image secondary):** at ℓ = 0, pooled families, stale(steps hidden) − stale(instruction
  hidden) CI > 0 and acc(instruction) − acc(steps) CI > 0 → without the move information the lookup lands on the queried
  cell's own original value. Exploratory: the layer from which hiding the steps stops mattering, against P3c's lookup timing.
Analyses: `analysis/analyse_phase2.py p3e p3f`, committed with this amendment and dry-run on smoke data. Smoke tests
used pilot grids 0–3, which no analysis uses.

## Amendment 14 (Sat 3 Oct 2026, 23:04 IST = commit 0adce62, before any of its data): are the shared heads causally shared? (P3e-transfer)
**Why:** P3e (InternVL) found that the heads attending from the question to the queried and source entries are largely
the same for labelled text and for the image (per-head scores: Spearman ρ 0.85; 11 of the two top-16 sets shared,
chance 0.22). That is correlational, and attention balance is a weak signal in the image arm (pointer AUC 0.37), so
sharing is tested causally. **Design** (`experiments/mechanism/p3e_transfer.py`): the heads P3e selected on one arm
(selection grids, ranked by attention to the queried entry) are used to hide the queried entry from the readout in the
**other** arm (evaluation grids 250–279), k ∈ {16, 64}; InternVL3.5-8B (primary) and Gemma-3-27B (secondary).
**Primary (InternVL, `noncancel3`, k = 64, each direction):** stale reduction with the other arm's heads exceeds that
with layer-matched random heads (CI > 0) and is at least half of that with the arm's own top heads (CI of
r_transfer − ½ r_own > 0) → the same heads causally carry the stale lookup over text lines and image patches.
Analysis: `analysis/analyse_phase2.py p3e`, dry-run on smoke data (pilot grids 0–3).

## Amendment 15 (Sat 3 Oct 2026, 23:29 IST = commit 77ff8a6, before any of its data): stated vs traced updates (P8, repaints)
**Why:** the mechanism work says a stale answer is the question-time lookup landing on the queried cell's own original
entry when the move information does not redirect it (P3f: without the steps, 99% stale). That predicts stale answers
should be rare when the new value is **stated** in a step rather than **traced** through moves. It also addresses the
single-operation limitation. **Design** (`experiments/phase2/p8_paint.py`, docstring): fresh grids 280–339, code
mode, arms L and A; paint families `paint1`, `paint3_other` (queried cell repainted once among three repaints),
`paint3_same` (queried cell repainted three times), and the swap families `minimal` and `noncancel3` on the same grids
as the matched reference. Models: Qwen2.5-VL-32B, InternVL3.5-8B, Qwen2.5-VL-7B, Gemma-3-27B (each with its P1 prefill).
**Primary (per model, L arm):** stale(`noncancel3`) − stale(`paint3_other`) > 0 (grid bootstrap, CI) → stale answers are
specific to updates that must be traced. **Secondary:** the image arm; in `paint3_same`, errors that are the original
colour vs an earlier repaint (proactive-interference pattern); image − labelled stale rate under repaints.
Analysis `analysis/analyse_phase2.py p8`, dry-run on synthetic data; model smoke tests use pilot grids 0–1.

## Amendment 16 (Sat 3 Oct 2026, 23:31 IST = commit e5dd70c, before any of its data): question known before the swaps (P9)
**Why:** P3f shows the move information is still needed at the question in late layers, after the original entries are
fetched, and that without it the queried cell's own entry wins. If knowing the queried cell while reading the swaps lets
the steps be processed relative to it, stale answers should fall. Text LMs aggregate when the query appears (Tang et al.
2026), so the outcome is open. **Design** (`experiments/phase2/p9_query_first.py`): the P8 swap items (grids 280–339,
`minimal` + `noncancel3`, code mode, arms L and A) with one of two prefaces before the state: `query_first` names the
queried cell; `neutral` (similar length) does not. Models as in P8, same prefills.
**Primary (per model, L arm, `noncancel3`):** stale(neutral) − stale(query_first) > 0 (grid bootstrap CI).
Secondary: accuracy gain; the image arm; `minimal`; the unprefaced P8 items as a third reference.
Analysis `analysis/analyse_phase2.py p9`.

## Amendment 17 (Sun 4 Oct 2026, 01:49 IST = commit 5a19ed0, before any of its data): where the queried cell is named (P9b)
**Correction to Amendment 16:** its design says both prefaces come "before the state". That holds in the text arm only.
In every chat template the image comes first, so in the image arm the preface came **after** the state (the image) and
before the steps. The registered primary (text arm) is unaffected; the image-arm secondary was confounded with position.
**What P9 showed (all four models):** naming the cell before the text state reduces stale answers (primary passes in all
four: +0.303, +0.442, +0.047, +0.270); naming it after the image raises them in InternVL (−0.082) and the 7B (−0.285),
is null in Gemma, and helps the 32B only with one swap.
**Two accounts.** *Position (anchoring):* naming the cell while its original entry is already in context lets the
preface fetch the original value early, which then competes at the question; naming it before the state lets the
steps be read with the cell in mind. *Format:* text benefits and images do not, wherever the cell is named.
**Design** (`experiments/phase2/p9b_position.py`): the P9 items, prefaces and prefills, at the other position in each
arm: text arm, the preface between the state lines and the operations instruction (after the state); image arm, the
preface as text before the image (before the state; `Scorer.chat_text` with a (lead, text) prompt, rendering checked
for all three chat templates). Four models, grids 280–339, `minimal` + `noncancel3`, code mode.
**Primary (per model, text arm, `noncancel3`):** benefit(before) − benefit(after) > 0, where benefit(position) =
stale(neutral) − stale(query_first) at that position (grid bootstrap, paired items). Position predicts > 0; format
predicts ≈ 0. **Secondary:** the same contrast in the image arm (position predicts > 0; format predicts ≈ 0 with both
benefits ≤ 0); the sign of the text arm's after-state benefit (< 0 = anchoring); accuracy; `minimal`.
Analysis `analysis/analyse_phase2.py p9b`.

## Amendment 18 (Sun 4 Oct 2026, 02:42 IST = commit abb1480, before any of its data): natural photos of objects in the tiles (P10)
**Why:** every result so far uses tiles of uniform colour. A reviewer can ask whether the question-time lookup of the
original state is specific to a trivial visual feature. P10 replaces each colour with a natural photo of an object
(Imagenette, 10 ImageNet classes, 9 per grid; `gridsim/objects.py`), in exactly the colour grid's tile geometry, with
an object codebook over the grid's 9 objects (chance 1/9). **Pilot** (practice grids 900–919, rules written before the
pilot, `docs/PROGRESS.md` 4 Oct ~02:30): per model, image-arm readback / image-arm noncancel3 accuracy / stale: 32B 0.956 / 0.365 / 0.305 (**passes**);
InternVL 0.844 / 0.220 / 0.345 (fails recognition by 0.006); 7B 0.922 / 0.040 / 0.730 and Gemma 0.856 / 0.050 / 0.660
(fail the range rule: accuracy below 1/9). The stop rule (two or more recognition failures) is not met. **Decision:
the rules are kept as written.** The registered photo test covers the 32B only, which therefore also gets the knockout
battery (tiles, steps; no head runs: the 32B has no colour-grid head lists). The range rule was meant to exclude floor
effects, but in the 7B and Gemma accuracy is below chance because stale answers dominate, i.e. the effect under study;
we say so and do not change the rule after the pilot. InternVL, Gemma and the 7B run with the identical design and
analysis, labelled **exploratory** (excluded by the pilot rule); their predictions are the same as below.
**Design** (`experiments/phase2/p10_objects.py`, fresh grids 400–459, code mode, `minimal` + `noncancel3`, arms A =
photo grid, L = labelled object names): *behaviour* (+ readback of all 9 cells) in the four models; *knockout* in
the 32B (registered) and in InternVL and Gemma (exploratory): the readout positions hidden from (i) one tile
(queried / correct / control) from text layer 0 and from half depth; (ii) the swap steps or the instruction sentence
(control) from layer 0 and from half depth; (iii) the queried tile in the top-64 heads selected on the COLOUR grids'
image arm, their layer-matched random heads, or the colour text arm's top-64 heads (from layer 0). Text arm: no
knockout, the three tiles and the steps/instruction at layer 0.
**Primaries.**
- P10a (32B, image arm, `noncancel3`): stale share > 1/9 (grid-bootstrap lower bound).
- P10b (32B; image arm, `noncancel3`; both parts must pass): hiding the queried tile from the question
  reduces stale answers, stale(none) − stale(source, ℓ ≥ 0) > 0, **and** hiding the correct tile reduces accuracy,
  acc(none) − acc(target, ℓ ≥ 0) > 0.
- P10c (32B; image arm, `minimal` + `noncancel3` pooled): without the swap steps the answer is the original
  object, stale(steps, ℓ ≥ 0) − stale(instruction, ℓ ≥ 0) > 0.
**Secondary.** Two-stage timing at half depth: stale(steps, ℓ ≥ ½) − stale(instruction, ℓ ≥ ½) > 0 while the
source-tile effect from ½ is smaller than from 0; colour-selected heads (InternVL, Gemma, exploratory): stale reduction with the colour image arm's
top-64 heads − random > 0, and with the colour text arm's top-64 heads − random > 0 (transfer across stimuli and
modalities); the text arm; `minimal`; stale growth with swaps; per-class breakdown (no single object class drives P10a).
Analysis `analysis/analyse_phase2.py p10`.

## Amendment 19 (Sun 4 Oct 2026, 04:50 IST = commit 84b86e7, before any of its data): colour-selected heads on photos in the registered model (P10h)
**Why:** the cross-modal head result (P3e and its transfer) is the paper's most novel claim. Its extension to photos
(the P10 head runs) is exploratory in Gemma and InternVL, which the pilot rules excluded; in Gemma, the colour image-arm
top-64 heads remove +0.335 of the +0.377 all-heads effect on photos and the colour text-arm heads +0.238 (random 0.000).
The 32B passed the pilot but has no head lists. **Design:** (1) P3e phases 1–2 on the 32B, colour grids 220–249 only
(`experiments/mechanism/p3e_heads.py --grids 220-249 --sel-max 249 --ks 16 64`; code mode; `minimal` + `noncancel3`;
arms L and A): attention from the readout to each cell's entry, top-k heads by attention to the queried entry, and
layer-matched random heads; (2) the P10 head runs on the 32B's photo grids 400–459 (image arm; queried photo hidden from
the readout from layer 0 in the colour image-arm top-64 heads, their random heads, or the colour text-arm top-64 heads).
**Primary (32B, image arm, `noncancel3`; both parts must pass):** stale reduction with the colour image-arm top-64 heads
− with random-64 > 0, **and** with the colour text-arm top-64 heads − random-64 > 0 (grid bootstrap).
**Secondary:** Spearman ρ and top-16 overlap of text vs image head lookup scores on the colour selection grids; the
pooled families; the share of the all-heads effect. Analyses `analysis/analyse_phase2.py p3e p10`.

## Amendment 20 (Sun 4 Oct 2026, 05:30 IST = commit 890bd97, before any of its data): EXPLORATORY dose check after the P10h failure
No primary; reported as exploratory. Amendment 19 failed in the 32B (colour-chosen top-64 heads: image +0.017, text
+0.003 over random, of +0.133 for all heads). Question: is the 32B's photo lookup carried by colour-chosen heads but
spread over more of them (64 = 2.5% of its 2560 heads)? Design: the same procedure with k = 256 (10%;
`experiments/mechanism/p3e_select_k.py`; random heads layer-matched where possible, 252 of 256, else the nearest layer),
the same photo items and knockout (`p10_objects.py --hk 256`). Read as "spread out" if top-256 − random-256 is clearly
positive for both arms' heads; as "photo lookup not carried by colour-chosen heads" if not.

## Amendment 21 (Sun 4 Oct 2026, 18:45 IST = commit f5bb6cc, before any of its data): read-out anatomy (P11a, P11b) and the anchoring test (P9c)
**Why (observed in data already reported, re-read during the paper review).** (1) The "readout" route of P3c/P3e/P3f is
the code list ("Color codes: purple = K, ...") **plus** the question. The code list names all nine colours, so its
tokens may themselves read the grid; the P3e head scores average over it, which would explain why the top heads
attend to an uninvolved cell nearly as much as to the queried one (ratio 1.1). (2) The timing of the entry fetch
depends on the answer format: with codes, hiding the queried entry from half depth leaves InternVL's labelled-text
stale share near normal (0.733 vs 0.803); with colour words (no code list) hiding it from **3/4** depth still removes
the stale answers (InternVL 0.285 → 0.008; 7B 0.715 → 0.000; P3c colour mode, same items). So "entries are fetched
in the first half" is a property of code answers, and the move-information timing (P3f) was measured with codes only.
(3) The account of the prompt-order effect (P9/P9b: naming the cell after the state raises stale answers in the 7B
image arm, InternVL image arm and Gemma text arm) is untested.

**P11a: which part of the read-out reads the original state** (`experiments/mechanism/p11_readout.py --stage
split`; code mode; the P3c items, grids 220–279, `noncancel3`, 600 items per arm; InternVL and Gemma arms L and A, the
7B arm L; prefills as in P3c). The readout is split into the **code list** (from "Color codes:" to the question) and
the **question** (from "After all the operations" to the answer position; chat tail and prefill included; a token
straddling the boundary goes to the question). Knockouts in all heads from text layer ℓ: the queried entry (q) and the
correct entry (src) hidden from either part at ℓ = 0 and ℓ = half depth; a control cell (P3c's rule) and the numbered
swap steps hidden from either part at ℓ = 0; one unmasked pass (13 runs per arm).
**Primaries (per model and arm; both reported):** Q: stale(ctl hidden from the question) − stale(q hidden from the
question) > 0 → "the question itself reads the original entry"; C: the same with the code list → "the code list reads
the original entry" (grid bootstrap, CI > 0). A part reads the original entry **in general** if it passes in the
labelled-text arm of all three models. **Secondary:** each part's share of the whole read-out's effect (P3c, same
items); the correct-entry contrasts (accuracy drop); steps hidden from each part (stale increase); the effects from half
depth (which part's fetch is early); agreement of the unmasked pass with P3c's.
**Exploratory measurement** (`--stage record`; the P3e items, `minimal` + `noncancel3`, same arms; nothing changed):
per layer and head, the mean attention from the code-list positions and from the question positions to the queried,
correct and control entries; cell specificity of each part's top heads ((q+src)/2 : ctl) and the text–image head
correlations per part.

**P11b: move-information timing with colour-word answers** (`experiments/mechanism/p3f_pointer.py --mode colour`; the
P3f/P3c items, grids 220–279, `minimal` + `noncancel3`; InternVL and the 7B, arm L, the two models with colour-mode
P3c data; Gemma's labelled-text colour stale share is 0.05). P3f's design: the readout (here the question) hidden from
the numbered swap steps, or from the instruction sentence (control), from ℓ at 0, ¼, ½, ¾ of depth.
**Primary (per model, pooled families, as P3f):** stale(steps, ℓ ≥ 0) − stale(instruction, ℓ ≥ 0) > 0 → without the
steps the colour answer is the original colour. **Secondary (ordering, same items as P3c colour):** at ℓ = ¾, entry
effect (P3c: stale(control) − stale(queried)) CI > 0 and step effect not → "entries are read after the move
information" (order reversed relative to codes); at ℓ = ½, step effect CI > 0 and entry effect not → "entries first, as
with codes"; otherwise no ordering is claimed. Effects by starting layer reported for both.

**P9c: does the after-state preface read the queried entry early?** (`experiments/phase2/p9c_anchor.py`; code mode;
the P9/P9b items, grids 280–339, `noncancel3`; the three cells where naming after the state raised stale answers:
the 7B image arm, InternVL image arm, Gemma text arm; prefills as in P9b). The P9/P9b prefaces at the after-state
position (text: between the state lines and the operations instruction; image: the first text after the image), with,
in all heads from layer 0, the preface tokens prevented from attending to the queried cell's entry (q) or to a control
cell's entry (ctl), or no knockout; both prefaces (6 runs per cell).
**Primary (per cell):** stale(named preface, ctl hidden) − stale(named preface, q hidden) > 0 → the named preface
reads the queried entry, and that raises stale answers. **Secondary:** replication of the excess, stale(named, none) −
stale(neutral, none); the difference-in-differences against the neutral preface; the share of the excess removed.
The paper calls the order effect "explained by the early fetch" only if the primary passes in at least two of the
three cells; otherwise the order section keeps "consistent with, not tested".

Analyses: `analysis/analyse_phase2.py` sections `p11`, `p11b`, `p9c`. Jobs `jobs/queue/91_p11_internvl.sh`,
`92_p11_7b.sh`, `93_p11_gemma.sh`. Smoke tests ran on practice grid 0 only (token spans checked; no test data).

## Amendment 22 (Sun 4 Oct 2026, ~23:55 IST, before any of its data): does the question carry an address? (P12)
**Why.** The closest text-only work (Oh & Demberg 2026, arXiv 2606.08644 v2) already shows that LLMs keep the original
bindings and apply a single swap as a remapping at answer retrieval; our knockouts show *where* the original entries
are read but not *what* the question contributes. Two accounts fit P3c/P11: (pointer) the question computes, from the
steps, *which original cell* to read (an address), and the answer is that cell's original entry; stale answers are
this address defaulting to the queried cell itself; (content) the question reads or computes the updated *colour*
(or the code) directly. Knockouts cannot separate them; interchange interventions can.

**Design** (`experiments/mechanism/p12_address.py`; fresh grids **340–399**, never used; items as `positions.build`,
families `minimal` and `noncancel3`, 600 items each per arm). The residual stream entering one text-decoder layer ℓ
at the target's **question positions** (from "After all the operations" to the answer position, chat tail and prefill
included) is replaced by the residual stream at the same positions of a **source** item that asks about the same cell
(question tokens identical, asserted). The source uses the grid 30 ids away in the block and one swap:
`same` (q, src) → it answers from the target's correct cell; `diff` (q, d), d ∉ {q, src} chosen by a fixed seed;
`self` a swap of two other cells (q untouched) → it answers from q itself; `xdiff` = `diff` with the source state in
the other format (labelled text ↔ image). `minimal` targets get all four; `noncancel3` targets (3 swaps, same net
swap) get `same`. Layers ℓ: 0, ¼, 0.4, ½, 0.6, 0.7, 0.8, 0.9 of depth (rounded) and the last layer; one no-patch pass.
Predictions, from the **source run's own answer** (the cell a whose source-grid colour it chose): **address** = the
target's colour at a; **content** = the source's chosen colour; **letter** (codes) = the source's chosen code letter
(scored as an extra option when it is not one of the target's codes); **index** (codes) = the target code listed at the
position of the source's code in its code list. Analysis set: items whose predictions are pairwise distinct. Effect of a
prediction = share of patched answers equal to it − share of no-patch answers equal to it (same items; grid-clustered
bootstrap, 4000 resamples, over target grids). Window **W** = {½, 0.6, 0.7, 0.8, 0.9} of depth (5 layers; Bonferroni:
99% intervals).

**Arms.** InternVL3.5-8B and Qwen2.5-VL-7B: code and colour-word answers, labelled text (L) and image (A). Gemma-3-27B:
code answers, L and A (its labelled-text colour-word stale share is 0.05). Prefills as in P3c.

**Positive control (per arm):** at the last layer, `diff` changes answers: the largest of the four effects ≥ 0.30.
If not, patching is declared ineffective for that arm and nothing below is interpreted there. At ℓ = 0 the question
embeddings are identical, so any change there is a bug (stop). **Negative control:** `same` on `minimal` targets
(same address, other grid and colours): its accuracy change at the layer where H12a passes must be smaller in size than
the address effect there (reported).

**Primaries (per arm; code answers):**
- **H12a address:** `diff` on `minimal` targets: at some ℓ ∈ W, address effect − max(content, letter, index effects)
  has a 99% interval above 0, and the address effect ≥ 0.10 → "the question carries an address of the original cell".
- **H12b self-address:** `self` on `minimal` targets: at some ℓ ∈ W the stale share rises by ≥ 0.10 (99% interval
  above 0) and by more than under `same` at that ℓ (99% interval of the difference above 0) → "a stale answer is what
  the read-out gives when the address is the queried cell itself".
- **H12c rescue:** `same` on `noncancel3` targets: at some ℓ ∈ W accuracy rises by ≥ 0.10 (99% interval above 0) →
  "the 3-swap failure is a failure of the address the question computes, not of the lookup".
- **H12d across formats:** `xdiff` as H12a, per direction (text source → image target; image source → text target).
A hypothesis holds **in general** if it passes in the labelled-text arm of all three models; image arms are reported per
model; "the address is shared across formats" requires H12d in both directions in at least two models.
**Secondary (colour words; InternVL, 7B; L and A):** H12e: address effect − content effect > 0 at some ℓ ∈ W (99%) and
content − address > 0 at the last layer (95%) → "address first, colour later"; otherwise the profile is described.
**Exploratory:** full layer profiles; letter vs index at late layers (cf. MCQ symbol binding); conditioning on whether
the source answered correctly.

**Kill / narrow rules.** If H12a fails in all three labelled-text arms while the content effect exceeds the address
effect in W, the paper drops "the move information only selects among fetched entries" and states that the question
carries the updated value. If no effect reaches 0.10 in W in any arm, the address is not held at the question
positions; the paper keeps only the knockout claims and reports P12 as negative.

Analysis: `analysis/analyse_phase2.py` section `p12`. Jobs `jobs/queue/95_p12_internvl.sh`, `96_p12_7b.sh`,
`97_p12_gemma.sh`. Smoke test on practice grids 0–1 only (4 groups per arm; checked: identity patch exact, ℓ = 0
unchanged, last layer transfers). The error typology of existing P1 data (wrong answers concentrate on colours that
passed through the queried cell) was looked at before this amendment and is exploratory.

## Amendment 23 (Mon 5 Oct 2026, ~01:35 IST, before any of its data): P12 in the 32B (labelled text, code answers)
**Why.** The 32B is the phase-1 primary model but has no colour-grid mechanism test (its mechanism results use
photographs). P12 so far: H12a passes in InternVL (text, image) and the 7B text arm, fails in the 7B image arm (content
transfers); H12b and H12c pass in every arm run. Running the same design on the 32B tests whether the address account
holds at the largest scale. Only the labelled-text arm fits the remaining GPU time.
**Design:** exactly Amendment 22 (`experiments/mechanism/p12_address.py`, grids 340–399, `--modes code --conds
L_txt_labelled`, prefill "Answer: **", 4-bit NF4 as in all 32B runs); the `xdiff` sources are image items as in
Amendment 22. **Rules:** H12a–H12d exactly as in Amendment 22 for this arm (window ½–0.9 of 64 layers, Bonferroni 99%);
reported alongside the three models; the "in general" statement of Amendment 22 (labelled-text arm of all three models)
is unchanged and the 32B is reported as an additional model.
Jobs: `jobs/queue/98_p12_report.sh` (registered analyses, figures and tables after Gemma), `99_p12_32b.sh`,
`99_zz_p12_report.sh` (the same after the 32B). Analysis: section `p12` now also reads the 32B file (no rule changed).

## Amendment 24 (Mon 5 Oct 2026, ~22:05 IST, before any of its data): one global operation instead of swaps (P13)
**Why (clean-room sprint, docs/CLEANROOM.md).** Independent 2026 papers report that VLMs asked about a transformed state
answer with the visible, untransformed one: rotation (Wang et al., arXiv 2606.07641; correlational, one model), object
edits in photos (MindEdit-Bench, arXiv 2607.00491; no mechanism), prediction worse than inference (TransformEval). Our
mechanism results are for swaps only. P13 asks whether the same causal signature governs *global* operations, where no
cell is named in the operation, so any correct answer requires a computed (not copied) address. A pilot on practice
grids 0–19 (InternVL; behaviour, knockout, and an inverse "which operation?" task) motivated this amendment; pilot data
are not used.
**Design** (`experiments/phase2/p13_transforms.py`; fresh grids **460–519**, never used). Operations (one numbered step,
same prompt template as the swaps): rotate 90° clockwise, 180°, 90° counterclockwise; flip horizontally, vertically;
reflect across the main diagonal, the anti-diagonal; shift every row down by one (cyclic). Queries: every cell whose
content changes. **Behaviour:** code and colour-word answers, labelled text (L) and image (A). **Knockout** (code
answers, L and A; two queried cells per operation and grid, seeded; from layer 0 unless stated): none; queried entry
(q) or a control cell (ctl, P3c rule) hidden from the read-out, the code list or the question; the operation sentence
hidden from the question, and the instruction sentence hidden from the question (control); q hidden from the read-out
from half depth. Models: InternVL3.5-8B, Qwen2.5-VL-7B, Gemma-3-27B (prefills as before).
**Primaries (per model and format; grid bootstrap 4000):**
- **H13a fallback dominates:** code answers, operations pooled: stale share > 1/9 (95% CI) and stale share > the
  share of inverse-direction answers on the non-involutive operations (rot90, rot270, shift; CI of the difference > 0).
- **H13b the visible entry causes it:** stale(ctl hidden from read-out) − stale(q hidden from read-out) > 0.
- **H13c the code list fetches it:** the same contrast with the code list.
- **H13d the question reads the operation:** stale(operation hidden from question) − stale(instruction hidden from
  question) > 0.
- **H13e computed address:** with q hidden from the read-out, the share of correct answers among non-stale answers
  exceeds 1/8 (95% CI lower bound > 0.125). No cell is named in any operation, so a pass means the question computes
  the source cell.
"General" = passes in the labelled-text arm of all three models; image arms reported per model. **Secondary:**
per-operation shares; q hidden from half depth vs from 0 (early fetch); one global operation vs one swap (P1 rates,
descriptive, different grids). **Not run:** interchange (source accuracy ≈ 0.07 in the pilot, too few informative
sources); the inverse task (pilot: InternVL 0.21 text / 0.18 image vs chance 0.125, image answers almost all "flip
horizontally"; reported as an exploratory negative pilot).
**Kill / narrow:** if H13a fails in two of three labelled-text arms, fallback is not general across operation types and
the paper keeps its swap scope. If H13b fails in all three, the knockout mechanism does not generalise.
Analysis: `analysis/analyse_phase2.py` section `p13`. Jobs `jobs/queue/101_p13_internvl.sh`, `102_p13_7b.sh`,
`103_p13_gemma.sh`. Smoke tests on practice grid 0.

## Amendment 25 (Tue 6 Oct 2026, ~00:15 IST, before any 32B P13 data and before H13f is computed): P13 in the 32B; H13f
**Why.** Amendment 24's results (three models) are in (`results/p13_report.txt`): H13a–d pass in the labelled-text arm
of all three; H13e passes in InternVL and Gemma, fails in the 7B. Two gaps: the paper's other results cover four models,
and H13e's chance level (1/8) assumes non-stale answers are spread evenly over the other colours, which a positional
bias (e.g. towards neighbouring cells) would violate.
**Design.** P13 exactly as in Amendment 24 (behaviour: code and colour words; knockout: code; L and A; grids 460–519)
in Qwen2.5-VL-32B (4-bit, prefill "Answer: **"), job `jobs/queue/104_p13_32b.sh`.
**H13f (new primary, all four models; data for three models already exist, but this contrast has not been computed):**
with the queried entry hidden from the read-out (layer 0), among non-stale answers, the share of correct answers minus
the mean share of answers equal to the colour another operation would bring to the queried cell (over the other
operations whose source cell is neither the queried cell nor the true source) > 0 (grid bootstrap 4000, 95% CI).
A pass means the answer, when the visible entry is unavailable, depends on which operation was stated, not only on the
queried cell's position. "General" = passes in the labelled-text arm of all models tested.
**Reporting.** The 32B is reported as a fourth model for H13a–f; Amendment 24's three-model verdicts stand as
registered. The paper says "all four models" for a test only if it also passes in the 32B's labelled-text arm.

## Amendment 26 (Tue 6 Oct 2026, ~02:30 IST, before any of its data): where vs what; explicit source; interface position (P14)
**Why (novelty sprint, docs/NOVELTY_SPRINT.md).** Pointer/payload retrieval is established in text (Prakash et al.,
lookbacks) and for static VLM grids (Assouel et al., position IDs); FlipSet reports intact components but failed
composition (behaviour). Open: whether a VLM that answers a transformed cell with stale content can name the cell the
tile came from (is the default in computing the source, or in using it?), whether an explicitly stated source restores
the answer, and whether this differs between text and image states. An InternVL pilot on practice grids 960–979 (not
used) motivated adding a readback baseline and knockouts under the hint.
**Design** (`experiments/phase2/p14_compose.py`; fresh grids **520–579**, never used). Per grid 24 base items: two random
net swaps × both swapped cells × {one swap, three swaps with the same net}, and the eight global operations × two
changed cells (seeded). Tasks on the same items, labelled text (L) and image (A), one-letter codes (chance 1/9):
`payload` (usual colour-code question), `coord` (cell codes; "which cell did the tile that is now in the X cell start
in?"), `hint` / `wronghint` (one sentence naming the correct / another cell as the tile's start), `qfirst` (question before
the code list), `cbfirst` (code list before the operations), `colour` (colour words), `readback` (no operations; the source
cell's colour), and under the correct hint the queried entry, a control entry (P3c rule) or the source entry hidden from
the read-out from layer 0 (`hint_koq`, `hint_koctl`, `hint_kosrc`). Models: InternVL3.5-8B, Qwen2.5-VL-7B (prefill
"Answer:"), Gemma-3-27B, Qwen2.5-VL-32B (prefill "Answer: **").
**Primaries (per model and format, families pooled; grid bootstrap 4000; 95% intervals; paired by item):**
- **H14a where vs what:** accuracy(coord) − accuracy(payload); reported with its sign (two-sided).
- **H14b identity default in the source answer:** in `coord`, identity share − mean share of each other wrong cell > 0.
- **H14c an explicit source restores the answer:** accuracy(hint) − accuracy(payload) > 0; and the wrong hint is
  followed above 1/9.
- **H14d image-specific residual:** [accuracy(readback) − accuracy(hint)] in images − the same in text > 0 (paired by item).
- **H14e the queried image entry competes with a stated source (images):** accuracy(hint_koq) − accuracy(hint_koctl) > 0;
  interpretable only if the positive control accuracy(hint) − accuracy(hint_kosrc) > 0.
- **H14f interface position:** stale(qfirst) − stale(payload) and stale(cbfirst) − stale(payload), two-sided, Bonferroni ×2.
"General" = passes in all four models; image claims (H14d, H14e) need ≥3 of 4. Secondary: per-family results, coordinate
error types (identity, inverse, partial, other), payload outcome given coordinate outcome, colour-word interface.
**Kill / narrow:** if H14a is not > 0 in text in ≥3 models and H14b passes, the claim is "the default lies in computing
the source" (no where/what dissociation). If H14d fails in ≥2 models, no image-specific claim. Back-patching (the
"address arrives too late" test) is run only if H14a > +0.15 in text in ≥2 models; otherwise it is not run.
Analysis: `analysis/p14_analysis.py`. Jobs `jobs/queue/105_p14_*.sh`.
**Integrity note (Tue 6 Oct, ~02:25 IST).** The queue jobs for InternVL, Gemma and the 32B were generated by a shell loop
that expanded the `**` in the prefill "Answer: **" into a directory listing, so the prefill was "Answer: analysis data
docs …". InternVL's run finished and Gemma's was stopped part-way; their outputs sit at chance in every task, readback
included (InternVL: 0.10–0.13), and are kept, unused, as `results/<model>/p14_compose_badprefix.jsonl`. The 32B job had not
started. All three are rerun with the registered prefill on the same grids (jobs `106_p14_*`); nothing in the design,
tests or analysis changed. The 7B's prefill ("Answer:") was unaffected; its run stands.

## Amendment 27 (Tue 6 Oct 2026, 16:24 IST = commit f6506ed, before any of its data): feature-blind updates (P15)
**Why (escape sprint, `docs/ESCAPE_SPRINT.md`, candidate C16).** The address account (P12) says the question re-points
to an original cell; it does not say at what grain. Attribute-level binding (binding IDs, Feng & Steinhardt, ICLR 2024;
ordering IDs, Dai et al., EMNLP 2024) predicts that an operation moving one feature of two objects re-binds only that
feature. An object-level pointer (position-ID retrieval, Assouel et al.; lookbacks, Prakash et al.) predicts that it
re-points the whole object, so the feature the operation leaves in place is reported from the partner: an
over-update, the opposite of a stale answer. A static/stale default predicts no such leak. Pilots on practice data
only (grids 0–19 and 900–919, sets 0–59; InternVL, 7B, Gemma; not used for any claim) motivated the design, the
bystander baseline and the measurability rule below.
**Design** (fresh blocks never used: feature grids **580–619**, photo-frame grids **640–679**, people and box sets
**1000–1119**). Models and prefills as P14: InternVL3.5-8B ("Answer: **"), Qwen2.5-VL-7B ("Answer:"), Gemma-3-27B
(4-bit, "Answer: **"), Qwen2.5-VL-32B (4-bit, "Answer: **"). One-letter codes unless stated.
- *Grid task* (`experiments/escape/feature_swap.py`): nine colours x nine shapes, each a permutation per grid; three
  random cell pairs per grid; operations obj (swap tiles), col (swap colours, "the shapes do not move"), shp (swap
  shapes, "the colors do not move"); one operation (n1) and three operations of one kind composing to the same net
  exchange (n3); queries: colour code and shape code of each of the two cells; labelled text (L) and image (A);
  readback of both features of all nine cells. Word answers (`--mode word`), text only, secondary.
- *Controls* (`experiments/escape/feature_controls.py`, one operation, same grids, text unless stated): comprehension
  probe ("has the <feature> of the tile in X changed? yes/no"; text); partner-entry vs control-entry knockout from the
  read-out (code list + question + answer, all layers from 0; text); wordings w2, w3 and explicit values (secondary);
  one-sided explicit update with another tile's value vs a novel value (gray / ring); mention-only (both cells named,
  nothing moves); conjunction task (which whole tile is in X: original, partner, or one of the two new combinations).
- *Boxes task* (`experiments/escape/boxes_swap.py`, text): four boxes, each holding one object with a colour and a kind;
  swap objects / colours / kinds; n1 and n3.
- *People task* (`experiments/escape/people_swap.py`, text): four people, each with a hat and a pet (two possessions);
  swap hats / pets / both; n1 and n3. Registered as the boundary.
- *Photo-frame task* (`experiments/escape/photoframe_swap.py`): Imagenette photos in coloured frames; swap tiles / frame
  colours / photos; one operation; L and A.
Jobs: `jobs/queue/107_p15_*.sh`, written by `jobs/make_p15_jobs.py`.
**Measures** (one operation unless stated). leak = P(the partner's value | the queried feature is not moved);
moved = P(correct | the queried feature is moved); selectivity = moved − leak; bystander = the rate of one particular
other value present in the state that is neither the original nor the partner's (7 such values in the grid and
photo-frame tasks, 2 in the people and box tasks). Grid (set) bootstrap, 4000 resamples, 95% intervals.
**Measurability rule (fixed now).** A model x task x format enters H27a–b, H27g–h only if readback ≥ 0.80 and moved
≥ 0.25 (otherwise it rarely updates and a leak cannot be measured); every arm is reported regardless.
**Primaries.**
- **H27a over-update:** leak − bystander > 0 (lower bound > 0).
- **H27b feature-blind:** leak − 0.5 x moved > 0 (the untouched feature comes from the partner at least half as often
  as the moved feature is updated; a feature-specific updater gives leak ≈ bystander).
- **H27c source:** leak(control-entry knockout) − leak(partner-entry knockout) > 0, interpretable only if
  moved(control) − moved(partner) > 0 (positive control). Text.
- **H27d knows but does not use:** probe accuracy on the untouched feature ("no") > 0.5 (lower bound), in a model and
  format where H27a passes. Text.
- **H27e value-keyed retrieval:** in the one-sided explicit update, untouched-feature accuracy with a novel value minus
  with another tile's value > 0.
- **H27f no new conjunctions:** after a feature-only exchange, P(an existing tile: original or partner) − P(the correct
  new combination) > 0; control: after a whole-tile swap the partner tile is chosen above 1/4.
- **H27g second text task (boxes):** H27a and H27b.
- **H27h second visual encoding (photo frames):** H27a and H27b.
- **H27i boundary (people, possessions):** leak − bystander < 0.10 (upper bound), i.e. no substantial over-update when the
  two features are separate objects.
"General" = passes in every model that meets the measurability rule, and in at least three models; image claims need
≥ 2 measurable models. Secondary (reported, not tested): wordings, word answers, mention-only partner rate,
three-operation leak, per-feature results.
**Kill / narrow.** Mention-only partner rate above 0.5 x leak in ≥ 2 models: C16 is co-mention attraction and is
dropped. Word answers without a leak (H27a fails) in ≥ 2 models: narrowed to code answers. H27b failing in ≥ 2
measurable text arms: the claim is "over-update", not "feature-blind". H27g failing in all models: restricted to
grids. H27i failing in ≥ 2 models: no boundary claim. Analysis: `analysis/esc_c16.py --conf` (registered estimates)
and `analysis/p15_validate.py` (independent validator).

## Amendment 28 (Tue 6 Oct 2026, 22:55 IST = commit 9afdbfb, committed and pushed before any of its data): does the over-update ride on the question's address? (P16)
**Why.** P15 shows that after a feature-only exchange models report the partner's value for the untouched feature, and
that hiding the partner's entry from the read-out removes it; P12 shows that after whole-tile swaps the question
carries an *address* (which original cell to read). Whether stale answers and over-updates are two outcomes of the same
address is so far an inference. Two pieces of evidence motivate this test and are disclosed here. (1) An exploratory,
post-hoc analysis of the P15 confirmatory data (labelled text, one operation, codes; not registered): on the same item,
when the moved feature is answered correctly the untouched feature is reported from the partner 0.61–0.83 of the time
(InternVL, 7B, Gemma; the 32B 0.18 after colour exchanges, 0.67 after shape exchanges), and when the moved feature is
answered stale it is reported from the partner 0.00–0.19 of the time. (2) A pilot of this design on practice grids
0–19 (InternVL only; `results/internvl3.5-8b/esc_p16_pilot.jsonl`; not used for any claim), which fixed the primaries
below: at 0.69 depth the `ob` positive control moved +0.38 of answers to the partner cell, `lk` sources +0.33, the
`sf` control +0.06; among `lk` sources that over-updated, the address beat the content (+0.35).
**Design** (`experiments/escape/p16_interchange.py`; fresh feature grids **680–719**, never used; P15 grids, colours,
shapes and code books; labelled text, code answers; four models and prefills as P15). Per target grid g, three cell
pairs (seed `p16pairs-g`), both cells q of each pair (partner p) and both features f: 480 target groups per model. The
**target** asks the code of f in q after one whole-tile swap of two cells other than q and p (correct: its own value at
q). Its residual stream at the question positions (from "After all the operations" to the answer position, chat tail
and prefill included; tokens asserted identical) is replaced, at the input of one text-decoder layer ℓ, by that of a
**source** on the grid 20 ids away in the block, which asks the identical question after one operation: `lk` exchange
only the other feature of q and p (f untouched: correct = q's value, over-update = p's value); `mv` exchange only f
(correct = p's value); `ob` swap the whole tiles (correct = p's value; positive control, as P12); `sf` whole-tile swap
of two cells other than q and p (correct = q's value; control). Layers ℓ: 0, ¼, 0.4, ½, 0.6, 0.7, 0.8, 0.9 of depth
(rounded) and the last; one no-patch pass. Jobs `jobs/queue/108_p16_*.sh` (`jobs/make_p16_jobs.py`).
**Measures.** Partner share = share of target answers equal to the target's own value of f at p. Address = the target's
value at the cell whose value the source reported; content = the source's reported value. Effect = patched share −
no-patch share on the same targets. Grid-clustered bootstrap over target grids (4000 resamples); window **W** = {½, 0.6,
0.7, 0.8, 0.9} of depth (5 layers, Bonferroni: 99% intervals), as in P12.
**Positive control (per model):** `ob` partner-share effect ≥ 0.10 with its 99% interval above 0 at some ℓ ∈ W; a model
failing it is not measurable and nothing below is interpreted there. At ℓ = 0 any change is a bug (stop).
**Primaries (per model).**
- **H28a the untouched-feature question carries the partner's address:** at some ℓ ∈ W, `lk` partner-share effect −
  `sf` partner-share effect has a 99% interval above 0, and the `lk` effect ≥ 0.10.
- **H28b address, not content:** among `lk` sources that over-updated, at some ℓ ∈ W, address effect − content effect
  has a 99% interval above 0 (analysis set: address, content and the target's own value pairwise distinct).
- **H28c (secondary) the item's outcome is in the question:** at some ℓ ∈ W, the partner-share effect of `lk` sources that
  over-updated minus that of `lk` sources that answered correctly has a 99% interval above 0.
"General" = passes in every measurable model and in at least three. Reported, not tested: `mv` (correct sources), the
ratio of the `lk` to the `ob` effect, all layers.
**Kill / narrow.** H28a failing in ≥ 2 measurable models: the paper does not claim that over-updates use the address;
it reports the knockout and the (exploratory) item-level coupling only. H28b failing in ≥ 2: "partner information",
not "address". Analysis `analysis/p16_analysis.py` (registered estimates, `results/p16_report.txt`,
`results/p16_registered.json`); independent validator `analysis/p16_validate.py` (rebuilds every grid, operation and
answer from the seeds; completeness; layer-0 identity).

**Integrity note (Wed 7 Oct 2026, IST; after the external review of 7 Oct, no new data).** (1) The job runner's END
lines have always read "exit 0": the status was taken after a command substitution in the same echo had reset it, and
jobs were moved to `jobs/done/` before they ran. Neither is evidence that a job succeeded. For P14-P16 success and
completeness rest on the validators (every answer rebuilt from the seeds; row counts complete) and on the job logs (no
errors). The runner now logs the real status and separates `done/` from `failed/`. (2) Post-hoc analyses added after
the review, not registered and not used for any decision: `analysis/pair_sensitivity.py` re-runs the registered P12
and P16 decision code with source-target pair resampling (and, for P12, letter scoring among all offered letters). No
registered decision changes; one P12 passing layer is lost (InternVL, codes, text, H12d). `analysis/option_mass.py`
reports answer validity per condition. The P15 shape-word answers (secondary) give the options a median of only
0.24-1.00 of the probability; this is now stated in the supplement. (3) The P15 validator now reports the 26 rows
with low option mass as warnings rather than failures; its checks are unchanged.

## Amendment 29 (Thu 8 Oct 2026, 15:32 IST, committed and pushed before any of its data): one source per object, or one per feature? (P17)
**Why.** P15/P16 show that after an exchange of one feature the untouched feature is read from the partner, through
the partner's address. In every P15/P16 item the untouched feature has no source of its own, so two accounts predict
the same answers: a single, feature-blind address per object (the paper's "grain of objects"), and an address chosen
per feature that falls back to the whole object only when the asked feature has no stated source (the alternative
raised by the 7 Oct review). P17 gives the colour and the shape of one tile different sources, so the two accounts
disagree. The hypotheses, estimands, controls, gates and decision rules below were written in
`docs/RETHINK_2026_10_08.md` (§6.1), committed and pushed at 14:48:55 IST (7632c1b), before any P17 data (first pilot
data 15:00 IST).
**Pilot (practice data only; not used for any claim).** Practice feature grids 0–19 and box sets 0–19:
`results/{internvl3.5-8b,gemma3-27b-4bit}/p17_pilot.jsonl`. Only the frozen gate metrics were computed
(`analysis/p17_gate.py`, which never computes which source an answer came from):
| pilot model (practice) | readback L / A | S0 accuracy L / A | S2 any-source L / A | O2 accuracy L / A | readback with another grid's image | boxes readback / S0 / any-source | min median option mass | gate (text) |
|---|---|---|---|---|---|---|---|---|
| InternVL3.5-8B | 0.994 / 0.961 | 0.983 / 0.750 | 0.904 / 0.742 | 0.175 / 0.267 | 0.961 | 0.994 / 0.950 / 0.850 | 0.919 | GO |
| Gemma-3-27B | 1.000 / 0.936 | 1.000 / 0.875 | 1.000 / 0.883 | 0.633 / 0.158 | 0.928 | 1.000 / 1.000 / 0.988 | 1.000 | GO |
Both pilot models pass items 1–4 of the frozen gate, so P17 proceeds as designed. Item 5 (the X family is analysed
only where O2 accuracy ≥ 0.25) is applied per model and format to the confirmatory data by the analysis script.
Runtime (measured): 3 min (InternVL) and 16 min (Gemma) for 5,400 pilot items; interchange smoke test (InternVL, 8
groups): 7 s.
Disclosure: the 18-row smoke test (practice grids 0–1, InternVL) printed every row, including two whole-tile answers
after split copies (both the correct conjunction) and one alternative-question answer after a one-feature copy (the
source's value); no other P17 outcome was seen before registration. `analysis/p17_analysis.py --dry` was run on the
pilot rows to test the code; it prints only "computed".
**New model.** Ministral-3-14B-Instruct-2512 (bf16; `mistralai/Ministral-3-14B-Instruct-2512-BF16`, revision
3cea74c1; a Mistral-lineage language model; its chat template adds Mistral's default system prompt) was tested with
the competence gate fixed in the memo (§5), on practice grids 0–19 (P15 task, labelled text, `feature_swap.py`):
| prefill | readback colour / shape | one whole-tile swap | one-feature exchange, moved feature | min median option mass | gate |
|---|---|---|---|---|---|
| "Answer:" | 1.000 / 1.000 | 0.504 | 0.438 | 0.348 | fail (option mass) |
| "Answer: \*\*" (chosen by the rule: higher readback option mass) | 1.000 / 1.000 | 0.425 | 0.458 | 0.993 | **fail (whole-tile swap < 0.50)** |
**Ministral-3-14B fails the competence gate and is not part of P17** (reported in the supplement as not measurable;
gate files `results/ministral3-14b/p17_gate_prefix{1,2}.jsonl`). A P17 practice pilot for it had been queued behind the
gate; it was stopped when the gate failed and its partial file was deleted without being read.
**Design** (`experiments/escape/p17_split.py`; fresh feature grids **720–759** and box sets **1120–1239**, never used).
Grids, code books and labelled lines as P15. Per grid three triples (q, b, c) of distinct cells with a disjoint pair
(d, e) (seed `p17trip-<grid>`); every item asks the colour code or the shape code of the tile in q (one prompt each).
- Family S (one operation, a copy; the sources do not change): S0 "The tile in the q cell takes the color and the
  shape of the tile in the b cell." (positive control); S1 "… takes the color [shape] of the tile in the b cell; its
  shape [color] does not change."; **S2** "… takes the color of the tile in the b cell and the shape of the tile in
  the c cell." with the clause order counterbalanced (S2cs, S2sc).
- Family X (two exchanges): X2 "Swap the colors of the tiles in q and b …" and "Swap the shapes of the tiles in q and
  c …" in both orders (final q = colour of b, shape of c); X1d one one-feature exchange of q and b plus a whole-tile
  swap of d and e, the distractor first or last; O2 whole-tile swaps (q, b) then (q, c).
- M0 mention only ("Compare the tiles in the …, … and … cells; nothing changes.").
- Conditions: L labelled text (primary), A image, LQ labelled text asking "the <feature> in the q cell" (S1, S2), LJ
  one whole-tile answer among six tiles (q, b, c, the conjunction, the reverse conjunction, d) after S0, S2, X2, O2;
  readback of both features of all cells (L, A) and with another grid's image (AO).
- Boxes (text, P15 boxes format): S0, S1 (colour or kind), S2 (colour from box b, kind from box c; both orders),
  readback.
- Written reasoning: 40 S2 items per model (labelled text; seed `p17written`; greedy, ≤ 600 new tokens, no prefill).
- Interchange (`experiments/escape/p17_interchange.py`; grids 720–759, labelled text): the target asks feature f of q
  after a whole-tile swap of d and e; its residual stream at the question positions (tokens asserted identical) is
  replaced at one layer by that of a source on the grid 20 ids away with the same cells: `s2cs`, `s2sc` (split copy),
  `s0` (whole copy from b; positive control), `sf` (whole-tile swap of two cells other than q, b, c; control); layers
  0, ¼, 0.4, ½, 0.6, 0.7, 0.8, 0.9 of depth and the last; one unpatched pass. 240 target groups per model.
Models and prefills: InternVL3.5-8B "Answer: **", Qwen2.5-VL-7B "Answer:", Gemma-3-27B (4-bit) "Answer: **",
Qwen2.5-VL-32B (4-bit) "Answer: **" (as P15/P16). Jobs `jobs/queue/109_p17_*.sh`
(`jobs/make_p17_jobs.py`). 12,240 behaviour items per model.
**Measures.** For an S2 or X2 item asking feature f: matched = the value of f at the source the instruction names for
f (colour: b; shape: c); other = the value of f at the other source; bystander = the mean rate of the six values of
cells outside {q, b, c} (boxes: the one other box). Grid (set) bootstrap, 4000 resamples, 95% intervals.
Measurable arm: readback ≥ 0.80 and S2 any-source rate P(matched or other) ≥ 0.40.
**Primaries.**
- **H29a (behaviour; labelled text; per model):** Δ = P(matched) − P(other) over S2 items (both orders, both
  features). FEATURE-CONDITIONED if Δ's lower bound > 0 **and** the intrusion I = P(other) − bystander has an upper
  bound < 0.10; SINGLE ADDRESS if Δ's interval lies inside [−0.10, +0.10] and the order effect (accuracy on the
  feature named last − named first) has an interval excluding 0; otherwise PARTIAL (estimates reported).
- **H29b (interchange; labelled text; per model):** at the pre-specified layer (each model's P16 peak, fixed from
  another block: InternVL 25, 7B 22, Gemma 37, 32B 51), E = (share of target answers at m −
  at o | s2 sources) − (same | sf), with m = the stated source of f and o the other source; pair-cluster bootstrap over
  source–target grid pairs, 95% interval. Positive control: s0 b-share effect ≥ 0.10 with its interval above 0 at that
  layer, otherwise not measurable. FEATURE-SPECIFIC ADDRESS if E's lower bound > 0; SINGLE ADDRESS if E's interval
  lies inside [−0.10, +0.10] while the s2 any-source effect (b + c share, s2 − sf) is above 0; otherwise
  INCONCLUSIVE. Window profile (0.5–0.9 of depth, 99% intervals): reported, not tested.
"General" = the same verdict in every measurable model and in at least three models.
**Secondary (reported, not tested).** S1 over-update (source's value on the untouched feature − bystander) and spill
reduction (S1 over-update − S2 intrusion); H29a quantities in images, under the alternative question, in boxes and in
the X family (measurable if O2 accuracy ≥ 0.25 and X2 any-source ≥ 0.40); whole-tile answers; X1d over-update and
distractor-cell answers with the distractor first vs last (recency); mention only; image dependence (AO); written
reasoning (descriptive).
**Kill / narrow.** Fewer than three measurable models for H29a: per-model results only, no general claim. Verdicts
that differ between measurable models: reported as a model-dependent boundary, not as either general account. H29b
positive control failing in ≥ 2 models: the paper does not claim a feature-specific (or single) address from P17.
No re-specification after the data. Analysis `analysis/p17_analysis.py` (registered estimates, `results/p17_report.txt`,
`results/p17_registered.json`); independent validator `analysis/p17_validate.py` (rebuilds every item and group from
the seeds; completeness; layer-0 identity; exit status 1 on structural errors).
**Addendum 29a (Thu 8 Oct 2026, 15:56 IST, committed and pushed before any of its P17 data): an exploratory arm in a
Llama-lineage model.** After Ministral failed the gate, a second candidate with a language model outside the Qwen and
Gemma lines was tested with the same frozen gate: Idefics3-8B (`HuggingFaceM4/Idefics3-8B-Llama3`, revision fddb4ff7,
Llama-3.1-8B language model, bf16; Llama-3.2-11B-Vision was not accessible, HTTP 403). The prefill rule picks
"Answer:" (median readback option mass 0.996 vs 0.974). Gate (practice grids 0–19, P15 task, labelled text):
readback 0.994 / 1.000, one whole-tile swap **0.463** (< 0.50: **fail**), one-feature moved feature 0.433, minimum
median option mass 0.993. For reference, the four paper models' one-swap accuracy on the same task in P15 is 0.535,
0.546, 0.873 and 0.863. Idefics3 is therefore **not** a confirmatory model. Its P17 run (same design, items, grids,
sets and scripts; job `109_p17_4_idefics3-8b.sh`) is **exploratory**: it is reported separately, labelled exploratory,
analysed with the same script and measurability rule, and never counted toward "general". Its image arm is not
token-aligned (one 364-px view, 169 tokens), which does not affect the behavioural measures. Its interchange uses the
window layer with the largest positive-control effect (s0) in its own confirmatory rows, a post-hoc choice that is
labelled as such.

## Amendment 30 (Sat 10 Oct 2026, 23:08 IST, committed and pushed before any of its confirmatory data): is feature-conditioned retrieval causal when the grid exists only as an image? (P19)
**Why.** P17's feature-specific address (H29b) rests on labelled text: the interchange that separates "one address per
feature" from "one address per object" never ran on images, and in P12 images the colour content also transferred in
the 7B and Gemma. P19 runs the P17 interchange with the grid shown only as an image (P17 condition A; the operations
name cells, never their contents) and adds two sources: the target's own run (identity) and a one-feature exchange
that leaves the asked feature untouched (the P16 over-update route, so far text-only). The extension plan of 10 Oct
(validated in `docs/reviews/MASTERPLAN_VALIDATION_2026_10_10.md`) fixed the estimand, controls, gates and the layer
rule before any P19 data.
**Pilot (practice data only; not used for any claim).** Competence on practice grids 1900–1919 (P17 image items:
readback, S0/S1/S2, another grid's image; `results/<model>/p19_gate.jsonl`) and layer calibration on practice grids
1920–1939 (10 disjoint pairs; only the positive-control source s0, the control source sf and the identity patch;
`results/<model>/p19_routes_pilot.jsonl`). The split-copy and over-update sources were not run in the pilot, so no
target-effect number existed when the layer was chosen. Gate (fixed in the plan before any P19 data; grid bootstrap,
95%): readback ≥ 0.80 per feature; whole-tile copy (S0) ≥ 0.50 per feature; valid answers (answer-option mass ≥ 0.5)
≥ 0.95; positive control (s0 b-share, patched − unpatched) ≥ 0.10 at the chosen layer, which is the 0.5–0.9 depth
window layer with the largest positive-control effect (`analysis/p19_gate.py`, which prints only these numbers).
| pilot model (practice) | readback colour / shape | S0 copy colour / shape | valid | readback, another grid's image | PC profile (b-share effect, window layers) | chosen L* (depth), PC | gate |
|---|---|---|---|---|---|---|---|
| InternVL3.5-8B | 0.972 / 0.994 | 0.867 / 0.867 | 1.000 | 0.989 | 18: +0.000, 22: +0.383, 25: +0.358, 29: +0.308, 32: +0.175 | 22 (0.61), +0.383 | PASS |
| Qwen2.5-VL-7B | 0.889 / 0.906 | 0.667 / 0.700 | 0.998 | 0.900 | 14: +0.017, 17: −0.025, 20: +0.392, 22: +0.450, 25: +0.175 | 22 (0.79), +0.450 | PASS |
| Gemma-3-27B (4-bit) | 0.917 / 0.956 | 0.883 / 0.933 | 1.000 | 0.933 | 31: +0.017, 37: +0.308, 43: +0.183, 50: +0.108, 56: +0.058 | 37 (0.60), +0.308 | PASS |
| Qwen2.5-VL-32B (4-bit) | 1.000 / 1.000 | 0.983 / 0.983 | 1.000 | 1.000 | 32: +0.025, 38: +0.017, 45: +0.475, 51: +0.508, 58: +0.208 | 51 (0.80), +0.508 | PASS |
Identity: every self-patch reproduced the unpatched answer exactly (max |score change| 0) in all four models.
All four models pass; P19 proceeds as designed. Runtime (measured): InternVL 3.5 min, 7B 11 min, Gemma 14 min, 32B 16 min (gate + calibration); confirmation estimated at about 4 h for the four models.
Disclosure: before the pilot, an engineering smoke test (InternVL, practice grids 1960–1963, 8 target groups, layers 18
and 25) printed, for every source type, the counts of target answers at b, at c, at the source's answered value and at
its letter (e.g. split copy s2cs at layer 25: 0/8 at b, 2/8 at c; at layer 25 the patched targets often took the
source's letter). These practice rows were deleted and are not used; the layer was then chosen by the rule above
only. The P19 scripts were edited by two concurrent sessions working from the same plan between 20:14 and 20:25 IST;
the final files were reviewed before registration.
**Design** (`experiments/escape/p19_image_routes.py`; fresh feature grids **2000–2159**, never used). 80 disjoint
grid pairs g ↔ g + 80; each grid is the target of its partner's sources. Grids, code books and triples (q, b, c, d, e)
as P17. A target asks the code of feature f of the tile in q after a whole-tile swap of d and e (correct answer: its
own value at q). Its residual stream at the question positions (from "After all the operations" to the answer
position; tokens asserted identical) is replaced at the input of one decoder layer by that of a source on the partner
grid with the same cells and question: `s2cs`, `s2sc` (q takes the colour of b and the shape of c, either clause
first), `s0` (whole copy from b; positive control), `sf` (whole-tile swap of two cells other than q, b, c; control),
`x1u` (exchange of the other feature of q and b; the asked feature is untouched), `self` (identity). Patched layers: L*
and its two neighbouring window layers; identity at layers 0 and L*; one unpatched pass. 960 target groups per model
(2 directions × 80 pairs × 3 triples × 2 features). Models, prefills and layers: InternVL3.5-8B "Answer: \*\*" (L* = 22; patched 18, 22, 25), Qwen2.5-VL-7B "Answer:" (L* = 22; 20, 22, 25), Gemma-3-27B (4-bit) "Answer: \*\*" (L* = 37; 31, 37, 43), Qwen2.5-VL-32B (4-bit) "Answer: \*\*" (L* = 51; 45, 51, 58). A smoke test with all
sources on practice grids 1960–1999 is validated before each main run (`jobs/make_p19_jobs.py conf`, jobs
`jobs/queue/12[0-3]_p19conf_*.sh`). N: 80 pairs; the pilot's between-pair SD of the positive-control effect
(InternVL 0.19, 7B 0.19 over 10 pairs) projects 97.5% half-widths of about 0.05.
**Measures.** For a patched target: at_m / at_o (its answer is its own value at m, the stated source of the asked
feature — b for colour, c for shape — or at o, the other source); content (it answers the value the source run
answered); letter (it answers the value its own code book gives the source run's letter); option mass. Clusters: the
80 grid pairs; 4000 pair-cluster bootstrap resamples.
**Primaries (per model, at L*).**
- **H30a.** E = (share at m − share at o | s2cs, s2sc) − (same | sf). InternVL and Gemma are the primary models
  (97.5% intervals: two primary tests); the 7B and the 32B are registered secondary models (95%). Address beyond
  copying, on collision-free items (the source's answered value and its letter's value in the target code book both
  differ from the target's values at m and o): Dc = [(at m − at content) | s2] − [same | sf]; Dl = the same with the
  letter. NOT MEASURABLE if the positive control (s0 b-share effect ≥ 0.10, interval above 0) fails or fewer than 95%
  of patched s2 targets give a valid answer; FEATURE-SPECIFIC ADDRESS if E's lower bound > 0 and the lower bounds of
  Dc and Dl are > 0; MIXED ROUTING if E's lower bound > 0 but Dc or Dl does not exclude 0; SINGLE ADDRESS if E's
  interval lies inside [−0.10, +0.10] while the s2 any-source effect ((b + c share) s2 − sf) has its lower bound > 0;
  otherwise INCONCLUSIVE.
- **H30b (secondary, tested).** Over-update route in images: OU = b-share | x1u − b-share | sf; ROUTE if its lower
  bound > 0 (same interval level as E); also reported beyond content and letter on collision-free items.
**Reported, not tested.** E by feature and by clause order; content and letter effects; validity per source type;
the three-layer profile (99% intervals); identity; source-run accuracy. "General" = the same verdict in both primary
models and in at least three of the four.
**Kill / narrow.** Positive control failing in both primary models: the paper makes no image claim from P19. A text
result (P17) without an image result despite a working positive control is reported as a modality boundary. No model
is replaced or added after the data; no re-specification. Analysis `analysis/p19_analysis.py` (`results/p19_report.txt`,
`results/p19_registered.json`); independent validator `analysis/p19_validate.py` (prompts rebuilt from the seeds; every
label recomputed from the prompt text by `analysis/provenance.py`; completeness, pairs, identity; exit status 1 on
errors).

**Addendum 30a (Sun 11 Oct 2026, 01:45 IST): a third language-model lineage fails the competence gate.** Molmo2-O-7B
(`allenai/Molmo2-O-7B`, revision 78441065, OLMo-3 language model; local bf16 copy of the F32 release, `tools/fetch_bf16.py`;
its custom code runs under transformers 4.57.1 in `.venv-molmo`) was tested with the P17 new-model gate (practice grids
0–19, P15 task, labelled text, both prefills; `analysis/p17_gate.py --newmodel`): readback 1.000 / 1.000 ("Answer:") and
0.994 / 1.000 ("Answer: \*\*"); one whole-tile swap **0.221** and **0.208** (< 0.50: **fail**); one-feature exchange,
moved feature 0.138 and 0.171 (< 0.25: fail); minimum median option mass 0.989 and 0.970. Molmo2-O-7B is therefore not
part of any confirmatory study, and the behaviour arm planned for it (P1 swap design and P17 design on fresh grids) was
neither registered nor run. A first gate attempt (00:27 IST) stopped before scoring because the results directory did
not exist; it produced no data. Gate files `results/molmo2-o-7b/p17_gate_prefix{1,2}.jsonl`. With Ministral-3-14B
(Mistral) and Idefics3-8B (Llama), three candidate lineages outside Qwen and Gemma have now failed the same gate.

## Amendment 31 (Sun 11 Oct 2026, 04:10 IST, committed and pushed before any of its confirmatory data): is the joint-answer failure a property of the answer interface? (P20a)
**Why.** In P17 the whole-tile question offered six tiles while each feature question offered nine codes, so the gap
between "both features right" and "the whole tile right" (joint answers right among items with both feature answers
right: InternVL 38% of 84, 7B 10% of 50, Gemma 13% of 201, 32B 60% of 184) mixes composition with the answer interface
(10 Oct plan, Experiment B). P20a asks all three questions about an item on one candidate set.
**Development (practice grids 1800–1819; InternVL and Gemma; not used for any claim).** `results/<model>/p20a_dev.jsonl`.
Independent validator (`analysis/p20a_validate.py`): 0 errors in 3,600 rows each. Valid answers (answer-option mass ≥ 0.5): 0.997 (InternVL) and 0.999 (Gemma). Joint answers in labelled text: readback 0.98 / 1.00, explicitly stated new combination (E2) 0.95 / 0.93. The development outcomes were looked at (G on split copies, by clause order: InternVL +0.22 / +0.27, Gemma +0.60 / +0.90; most wrong joint answers name an original tile) and changed nothing in the design, which was written on 10 Oct; the grids of the confirmation are disjoint from them. Runtime: InternVL about 3 min, Gemma about 10 min for 3,600 items.
**Design** (`experiments/escape/p20_joint.py`; fresh feature grids **2200–2259**, never used). P17 grids and labelled
lines; per grid three triples (q, b, c) (seed `p20trip-<grid>`). One candidate set per item: the three cells give three
colours and three shapes; J asks the code of the tile in q among all nine colour–shape combinations, C and S the code of
its colour or shape among the same three values (letters and listing order per item and question). Sequences: RB (no
operation), E2 ("The tile in the q cell changes: its color is now <colour of b> and its shape is now a <shape of c>."),
S0, S1c, S1s, S2cs, S2sc, X2cs, X2sc, O2 (P17 sentences). Conditions L (labelled text; primary) and A (image). Four
paper models and prefills as P17. 10,800 items per model. Jobs `jobs/queue/14[0-3]_p20a_*.sh`.
**H31a (per model; labelled text; grid bootstrap, 95%).** G = P(colour and shape both right) − P(joint right) over
split-copy items (both clause orders; the same items), G_E = the same over E2 items. COMPOSITION BOUNDARY if the lower
bounds of G and of G − G_E are > 0; INTERFACE if G's interval lies inside [−0.05, +0.05]; otherwise INCONCLUSIVE.
"General" = the same verdict in at least three of the four models.
**Reported, not tested.** The same in images and for S0, S1, X2, O2, RB; P(joint right | both right); among wrong joint
answers to a new combination, the share that names an original tile; option mass.
**Kill / narrow.** INTERFACE in at least three models: the paper reports P17's whole-tile gap as an interface effect and
drops the conjunction reading. COMPOSITION BOUNDARY: the gap is reported as a composition limit under a common interface
(with E2 showing the joint answer itself is not the burden). No re-specification after the data. Analysis
`analysis/p20a_analysis.py` (`results/p20a_report.txt`, `results/p20a_registered.json`); independent validator
`analysis/p20a_validate.py` (every target and option set recomputed from the prompt text with `analysis/provenance.py`).

## Amendment 32 (Sun 11 Oct 2026, 05:09 IST, committed and pushed before any of its confirmatory data): do split sources and the over-update transfer to rendered 3-D scenes? (P21, CLEVR)
**Why.** Every P15–P19 result uses drawn tiles on a 3×3 grid (or boxes and framed photographs). P21 tests the
split-source behaviour and the collateral over-update on rendered 3-D scenes with free layouts and three attributes
(10 Oct plan, §7; TRANCE was not obtainable on this machine, so its CLEVR fallback is used). CLEVR v1.0 (Johnson et al.,
2017; CC BY 4.0) validation images and official scene metadata; the images and the scene file were read from the
official archive with range requests (`tools/clevr_fetch.py`), nothing else downloaded. The task is a derived
forward-update evaluation on CLEVR scenes, not a CLEVR benchmark score.
**Scenes** (`tools/p21_select.py`, frozen before any model output; revised once during engineering after a visual audit,
before any model output: tags of crowded objects fell on neighbours, so only labellable objects carry a tag). Scenes are
ordered by a hash of their index; an object is labellable if its centre is ≥ 60 px from every other object's centre and
its tag lies ≥ 25 px outside every other object's estimated disk; a scene is usable if three labellable objects A, B, C
have three colours, three shapes, and A's material differs from B's. Development: the first 30 usable scenes;
**confirmation: the next 120** (disjoint scenes); reserve: the next 120 (used only if an image cannot be read). A
manual audit of all 30 development scenes found every tag on the object the metadata gives it.
**Task** (`experiments/transfer/p21_clevr.py`). The image (upscaled ×2, number tags drawn above labellable objects);
the change is named by tags only, never attributes: S0 "Object A takes the color, the shape and the material of object
B."; S1c "Object A takes the color of object B; its shape and material do not change."; S2cs / S2sc "Object A takes the
color of object B and the shape of object C; its material does not change." (both clause orders); M0 "Compare objects
…; nothing changes."; RB readback of each attribute of A, B, C; AO readback with another scene's image. One letter code
per question (all 8 colours, 3 shapes or 2 materials listed; letters per item). Conditions: A (image; primary) and N (the
same text without the image; chance control). Four paper models and prefills. 5,880 items per model.
**Development (30 scenes; four models; gate metrics only, `analysis/p21_gate.py`, which never prints a split-copy or
material outcome).** Gate (10 Oct plan): image readback ≥ 0.80 per attribute, valid answers ≥ 0.95.
| development (30 scenes) | image readback colour / shape / material | no image (chance 0.125 / 0.33 / 0.5) | whole copy colour / shape / material | another scene's image | valid | gate |
|---|---|---|---|---|---|---|
| InternVL3.5-8B | 0.967 / 0.989 / 0.967 | 0.122 / 0.333 / 0.511 | 0.933 / 0.933 / 0.900 | 0.967 | 0.999 | PASS |
| Qwen2.5-VL-7B | 0.933 / 0.956 / 0.967 | 0.100 / 0.356 / 0.611 | 0.967 / 0.867 / 0.833 | 0.933 | 0.999 | PASS |
| Gemma-3-27B (4-bit) | 0.900 / 0.978 / **0.733** | 0.067 / 0.344 / 0.467 | 0.967 / 0.933 / 0.567 | 0.833 | 1.000 | **FAIL** (material) |
| Qwen2.5-VL-32B (4-bit) | 0.956 / 0.967 / 0.967 | 0.122 / 0.333 / 0.556 | 0.967 / 0.933 / 1.000 | 0.933 | 1.000 | PASS |
Independent validator: 0 errors in 1,470 rows per model. Gemma reads colour and shape but not material (rubber vs
metal); measurability is therefore set per hypothesis (below), so Gemma is expected to count for H32a only. No split-copy,
one-feature-copy or material-after-change outcome was computed on the development scenes.
**H32a (per measurable model; scene bootstrap, 95%).** Split copy, colour and shape questions: Δ = P(answer = the asked
attribute's value at its stated source) − P(its value at the other source); FEATURE-FOLLOWING if the lower bound > 0.
**H32b (primary transfer test).** Split copy, material question (material untouched; the correct answer is A's
material): OU = P(answer = B's material | split copy) − P(B's material | mention only); OVER-UPDATE if the lower bound
> 0; NONE if the interval lies inside [−0.05, +0.05]; otherwise INCONCLUSIVE. Measurability, on the confirmation scenes' image
readback: H32a needs colour and shape ≥ 0.80; H32b needs colour, shape and material ≥ 0.80. "General" = the same
verdict in ≥ 3 models measurable for that hypothesis.
**Reported, not tested.** Whole-copy accuracy per attribute; the one-feature copy's untouched shape and material answered
with B's value (minus mention only); readback with and without the image; another scene's image; clause order. The
feature-wise ledger (P20b) is not part of P21.
**Kill / narrow.** Fewer than three measurable models: per-model results only. No model, scene or rule is changed after
the data. Analysis `analysis/p21_analysis.py` (`results/p21_report.txt`, `results/p21_registered.json`); independent
validator `analysis/p21_validate.py` (targets recomputed from the change sentence and the official metadata by
`analysis/provenance.py`). Jobs `jobs/queue/15[0-3]_p21_*.sh`.

**Addendum 31a (Sun 11 Oct 2026, 05:25 IST): P20b stopped at its development rule; no confirmation.** The 10 Oct
plan continues the feature-wise ledger only if, on development data, it improves joint exact match over generic written
reasoning by ≥ 5 points without an obvious guardrail violation. Development (practice grids 1820–1839; images;
3-operation histories over four cells; 60 items per model; one letter among the 16 colour–shape combinations of the
four cells; 1024 new tokens for every generating arm after a 256-token run in which every InternVL generating arm hit the
limit; `results/<model>/p20b_dev{,2}.jsonl`): joint exact match, silent / generic reasoning / ledger / ORACLE sources
(silent): InternVL 0.15 / 0.40 / 0.33 / 0.22; Gemma 0.12 / 0.55 / 0.57 / 0.28. Ledger − reasoning: −0.07 and +0.02;
untouched-feature error (partial stratum) 0.70 vs 0.55 and 0.35 vs 0.50. The rule is not met in either model, so no
repair claim is made and P20b is not run on confirmation grids (2260–2299 stay unused). The development numbers are
reported as development data only.

## Amendment 33 (Sun 11 Oct 2026, 16:43 IST, committed and pushed before any of its confirmatory data): where does the joint answer fail? (P22)
**Why.** P20a (amendment 31) found two separate feature questions answered correctly more often than one nine-way
whole-tile question (G = +0.18 to +0.71, text). The 11 Oct review notes that the two interfaces differ in the number of
calls, the candidate count and the code books, so G cannot say whether the failure lies in naming both features in one
response or in mapping a pair onto one joint code. A post hoc check (`analysis/post_review_sensitivity.py`) showed that
decoding the stored nine-way scores by their marginal modes does not recover the separate-query accuracy (0.22 / 0.06 /
0.08 / 0.34 vs 0.44 / 0.24 / 0.79 / 0.64, text). P22 adds a one-response, two-field answer on the same items, which
splits G into Δ2 = B_sep − J2f (two calls versus one response naming both features) and Δ1 = J2f − J9 (two fields versus
one joint code). A forced-first-field arm asks whether the second field follows the OBJECT named by the first
(a response-level object pointer) or is retrieved independently.
**Development (practice-style grids 2300–2319, never used before; four models; `results/<model>/p22_dev.jsonl`).**
Engineering on grid 2300 only, with option mass measured and correctness not inspected: the first response format
"<model prefix>color=K, shape=M" gave InternVL image letter mass down to 0.001 (54% of rows ≥ 0.5), because the model
mixed the two code books. "Color code: K. Shape code: M." gave a minimum of 0.93 (InternVL) and 1.00 (Gemma) in text
and images, and every interface now uses this response style with its own field prefill (no model-specific prefix).
The development gate (`analysis/p22_gate.py`, which prints only validity and the RB and E2 two-field controls):
| development (grids 2300–2319) | min. validity L / A | two-field readback (RB) L / A | two-field stated combination (E2) L / A | gate L / A |
|---|---|---|---|---|
| InternVL3.5-8B | 0.986 / 0.983 | 1.000 / 0.983 | 1.000 / 1.000 | PASS / PASS |
| Gemma-3-27B (4-bit) | 1.000 / 0.989 | 1.000 / 1.000 | 0.992 / 0.992 | PASS / PASS |
| Qwen2.5-VL-7B | 0.986 / 0.989 | 0.975 / 0.942 | 0.975 / 0.967 | PASS / PASS |
| Qwen2.5-VL-32B (4-bit) | recorded in an addendum before its confirmation data (its development job runs after this registration) | | | |
Validator (`analysis/p22_validate.py`): 0 errors on 5,040 rows per model. Its first version took the queried cell from
the operation sentence and reported 60 false mismatches; it was fixed to read the question line, and the generator was
unchanged (logged in `docs/upgrade/UPGRADE_DECISION.md`). Runtime per 20 grids: InternVL 9 min, Gemma 22 min, 7B 14 min.
No split-copy, S0, S1c or forced-arm outcome was computed on development data.
**Design** (`experiments/escape/p22_fields.py`; fresh grids **2400–2559**, never used; 160 grids). P17 feature grids;
labelled lines (L, primary) and image (A, secondary); per grid three triples (seed `p22trip-<grid>`); sequences RB, E2,
S0, S1c, S2cs, S2sc (P20a sentences). One colour code book and one shape code book per item context (grid, triple,
sequence, condition) is shared by C, S and every two-field interface. Both code lines are shown, and these
interfaces differ only in the question sentence and the answer form. Interfaces: C, S (one field each); TFcs, TFsc
(neutral two-field question, colour first / shape first); TXcs, TXsc (feature-explicit two-field question: "work out
the color … and, separately, its shape: follow each feature on its own"); J9 (one letter among the nine colour–shape
combinations, its own letters). Every interface answers "<Field> code: <letter>" after the prefill "<Field> code:".
Two-field answers use constrained greedy decoding: the argmax first letter, then " <letter>. <Second> code:" and the
second field. Forced arm (TFcs/TFsc on RB, E2, S2cs, S2sc): the second field is also scored after each of the three
possible first letters. Models and order: InternVL3.5-8B, Gemma-3-27B (4-bit) (primary), Qwen2.5-VL-7B,
Qwen2.5-VL-32B (4-bit) (secondary). 40,320 item rows per model (252 per grid). Jobs `jobs/queue/18x_conf_p22p23_<model>.sh` (P22 and P23 together; primary models first).
**N.** 160 grids. P20a's per-grid SD of G (text) projects 98.75% half-widths of 0.049 (InternVL, SD 0.249) and 0.037
(Gemma, SD 0.187) at 160 grids, and 0.05–0.06 at 95% for the secondary models.
**Estimands and decisions** (`analysis/p22_analysis.py`; split copies S2cs + S2sc pooled; grid-cluster bootstrap, 4000
resamples; primary models at 98.75% = Bonferroni over two tests × two models; secondary models at 95%; the image
condition is tested at the same levels only where it passed the development gate, otherwise described):
- **H33a** Δ1 = J2f − J9: JOINT-CODE COST if lower > 0; NO JOINT-CODE COST if the interval lies inside [−0.05, +0.05];
  otherwise INCONCLUSIVE.
- **H33b** Δ2 = B_sep − J2f: ONE-RESPONSE COST if lower > 0; NO ONE-RESPONSE COST if inside [−0.05, +0.05]; otherwise
  INCONCLUSIVE.
- **H33c** (secondary, 95%) object carry-over K (formula in the script): OBJECT CARRY-OVER if the lower bounds of K
  on split items and of K(split) − K(E2) are > 0; INDEPENDENT FIELDS if K(split) lies inside [−0.05, +0.05];
  otherwise INCONCLUSIVE.
- **H33d** (secondary, 95%) D_split = JX − J2f: INSTRUCTION EFFECT if lower > 0; NO INSTRUCTION EFFECT if inside
  [−0.05, +0.05]. D_specific (minus the same on E2) is reported.
**Reported, not tested.** G = Δ1 + Δ2 (the P20a contrast under a common response style); E2-adjusted Δ1 and Δ2; every
sequence's B_sep, J2f, JX, J9, C, S and per-field accuracies by field order; K on RB and E2; tokens per prompt.
"General" = the same verdict in both primary models and in at least three of the four.
**Interpretation fixed in advance.** JOINT-CODE COST with NO ONE-RESPONSE COST: the P20a gap lies in mapping a
retrieved pair onto one joint code; two features can be returned together. ONE-RESPONSE COST: naming both features in
one response costs accuracy in itself; OBJECT CARRY-OVER would attribute this to the second field following the first
field's object. Neither outcome shows whether a joint representation exists internally.
**Kill / narrow.** If the labelled-text gate fails in a model, that model is reported descriptively. No model, rule or
parser is changed after the data; an unparseable answer is impossible by construction, since every field is scored
over its listed letters, and letter mass is reported. Independent validator `analysis/p22_validate.py`: prompts are
rebuilt from the seeds; targets, options, field orders and shared code books are recomputed from the prompt text with
`analysis/provenance.py`; the forced arm must contain the greedy answer; exit status 1 on any error.

## Amendment 34 (Sun 11 Oct 2026, 16:43 IST, committed and pushed before any of its confirmatory data): what does a question state carry to another image: an address, a value, a position or a name? (P23)
**Why.** P12/P16/P17/P19 interpret interchange at the question tokens as transferring an *address*: which original
entry to read. Every one of those tests patched between grids with the **same layout and the same cell names**, so a
pointer to a position, a pointer to a name and an abstract address were never separated. The 11 Oct upgrade plan asked
whether P19's frozen configuration transfers to rendered scenes (E2). P23 asks two questions with P19's layers frozen
(InternVL 22, 7B 22, Gemma 37, 32B 51; neighbours reported only). (C) In CLEVR scene pairs with different layouts, what
does the question state carry? (G) In tagged grids with the same layout, when the tags are deranged, does the transferred
state follow the source's **position** or the **name** (tag)?
**Development and the change of design (disclosed).** Arm C was first built as E2. Its development gate (24
development pairs; `analysis/p23_gate.py`, which printed only competence, identity and the positive control) gave:

| arm C development (24 pairs) | readback colour / shape | swapped-tag readback | no image (chance 0.125 / 0.33) | S0 copy colour / shape | valid | identity | positive control at L* (95%) | gate |
|---|---|---|---|---|---|---|---|---|
| InternVL3.5-8B | 0.910 / 0.951 | 0.889 / 0.951 | 0.097 / 0.326 | 0.896 / 0.979 | 0.996 | exact (288) | +0.000 [−0.17, +0.17] | FAIL (positive control) |
| Gemma-3-27B (4-bit) | 0.903 / 0.965 | 0.882 / 0.979 | 0.104 / 0.340 | 0.875 / 0.896 | 1.000 | exact (288) | +0.083 [−0.06, +0.23] | PASS (point rule) |
| Qwen2.5-VL-7B | 0.924 / 0.951 | 0.931 / 0.931 | 0.104 / 0.375 | 1.000 / 0.979 | 1.000 | exact (288) | +0.125 [−0.04, +0.31] | PASS (point rule) |
| Qwen2.5-VL-32B (4-bit) | recorded in an addendum before its confirmation data | | | | | | | |
Validators: 0 errors (InternVL, Gemma, 7B). The gate script crashed once on source rows (fixed; no data affected).
Control and positive-control rows were then inspected (development only; no split-copy, x1u or swapped-overlay
outcome was computed). Even the control source (same question, unrelated update, other scene) changed most target
answers: accuracy 0.85 → 0.19 (InternVL), 0.875 → 0.19 (Gemma). In Gemma the patched answer was mostly the source's
own answer (0.54); in InternVL it was more often the colour of the target object at the source's addressed location
(0.36, against 0.14 for any other colour; n = 44). The 7B's control and positive-control rows were not inspected. For comparison, in P19's grids (confirmation data, already
published in this log) the same control patch cost less (0.78–0.89 → 0.36–0.64) and carried the source's answer
0.18–0.39 of the time. These development observations motivate the hypotheses below. The confirmation scenes and grids
are disjoint from them. Arm G was designed after the arm C development gate, to separate position from name with the
layout held fixed. Its development gate: 
| arm G development (grids 2560–2599, 20 pairs) | tag readback colour aligned / deranged | shape aligned / deranged | valid | unpatched s0 source colour / shape | identity | aligned positive control at L* (95%) | gate |
|---|---|---|---|---|---|---|---|
| InternVL3.5-8B | 1.000 / 1.000 | 0.996 / 0.992 | 0.998 | 1.000 / 0.988 | exact (320) | +0.400 [+0.32, +0.49] | PASS |
| Gemma-3-27B (4-bit) | 0.983 / 0.996 | 1.000 / 1.000 | 1.000 | 0.975 / 0.975 | exact (320) | +0.119 [+0.01, +0.24] | PASS |
| Qwen2.5-VL-7B, Qwen2.5-VL-32B (4-bit) | recorded in an addendum before their confirmation data | | | | | | |
The gate script prints only these numbers. No deranged-overlay patched outcome (the position-or-name contrast) was
computed on development data. Validator (`analysis/p23g_validate.py`): 0 errors (InternVL, Gemma).
**Arm C design** (`tools/p23_select.py`, frozen before any model output on these scenes; `data/clevr/p23_pairs.json`,
sha256 7998776a…). Fresh CLEVR v1.0 validation scenes, disjoint from every P21-selected or P21-fetched scene; 48
development and 320 confirmation scenes; **158 confirmation pairs** formed by metadata only. In each pair the q/b/c
colours of the two scenes are six different colours, S.shape[c] = T.shape[q] and T.shape[c] = S.shape[q], roles carry
the same tag numbers, and colour code books make the address, content, letter, stale and other-source predictions five
different colours. `experiments/transfer/p23_scene_routes.py`. Behaviour (each scene; image A and no image N):
readback of q, b, c; S0; S2cs/S2sc; X1u (the other feature of q and b exchanged; the asked one untouched); M1 (q and b
mentioned, nothing changes); W (unrelated update); readback on the swapped-tag overlay. Interchange: targets after W
ask feature f of q; question positions ("After the change" … answer) replaced at one layer by a source on the partner
scene: s2cs, s2sc, s0, sf (W on the source scene), x1u, self (identity at 0 and L*); the swapped-tag overlay (tags of b
and c exchanged in the target image) at L*.
**Arm G design** (`experiments/escape/p23_tagged_grid.py`; fresh feature grids **2600–2759**, 80 disjoint pairs
g ↔ g + 80; development grids 2560–2599). P17 feature grids shown only as an image, each tile carrying a number tag
1–9; operations and questions name tags only ("Tile 4 takes the color of tile 7 and the shape of tile 2."). Per pair
one tag arrangement for the source (seed `p23gtag-<pair>`); the target is rendered with the same arrangement
(**aligned**: position and name agree) and with a derangement of it (**deranged**, seed `p23gperm-<pair>-<dir>`: every
tag moves to another tile); the target text is identical in both. Targets: unrelated update W (two fixed non-role
tags), question about the tile carrying q's tag. Sources on the partner grid: s2cs, s2sc, s0, sf, self. Two triples per
target grid, both features, both directions: 640 target groups per model.
**Hypotheses** (`analysis/p23_analysis.py`; pair-cluster bootstrap, 4000 resamples; InternVL and Gemma primary at
97.5%, the 7B and the 32B secondary at 95%; "general" = the same verdict in both primary models and in at least three of
the four):
- **H34a** (arm C, colour; address across layouts) A0 = share at b | s0 − share at b | sf: ADDRESS TRANSFERS if lower > 0
  and A0 ≥ 0.05; NO TRANSFER if the upper bound is below 0.10, i.e. under a third of every model's P19 grid positive
  control (+0.31 to +0.51); otherwise INCONCLUSIVE. (A ±0.05 equivalence band was considered and rejected: the
  development between-pair SD of 0.37–0.44, with two colour rows per pair, projects a half-width of about 0.07 at 158
  pairs, so that band could never be reached.)
- **H34b** (arm C, colour) P19's E with D_c and D_l: measured only where H34a is ADDRESS TRANSFERS.
- **H34c** (arm C) value carried: share at the source's answer | sf − share at that value | unpatched. CONTENT CARRIED if
  lower > 0.
- **H34d** (arm C) control damage: accuracy unpatched − accuracy | sf. DAMAGE if lower > 0.
- **H34e** (arm C, secondary 95%) location: share at the colour of the target object nearest the source's addressed
  object (q for sf, b for s0), minus the mean share over the other colours in the target scene, on rows where that
  colour is none of the correct value, the addressed role's colour, the source's answer and the letter's value.
  LOCATION-FOLLOWING if lower > 0.
- **H34f** (arm G, primary) position or name, s0 source, deranged overlay: PN = [share at the source's addressed
  position − share at the tile carrying the addressed tag] patched − the same unpatched. POSITION if lower > 0; NAME if
  upper < 0; otherwise MIXED. NOT MEASURABLE where the aligned positive control (share at b, s0 − sf) is below 0.05.
- **H34g** (arm G, secondary 95%) the control source in the deranged overlay: PN with sf, and accuracy damage
  (deranged; aligned reported alongside). A position pointer predicts damage and answers at the source's q position.
- **H34h** (behaviour, arm C) identifiable intrusion, colour asked after q and b swap shapes: I = [P(b) − P(c)] | X1u
  − [P(b) − P(c)] | M1. INTRUSION if lower > 0; NONE if inside [−0.05, +0.05]; otherwise INCONCLUSIVE.
**Reported, not tested.** Arm C: per-layer profiles, shape questions, x1u route, swapped-overlay tag-following, profiles
of every source (correct, at b, at c, content, letter); split following in behaviour (P21 H32a replication on fresh
scenes); no-image chance. Arm G: aligned-overlay E (P19 with tags), s2 PN, per feature.
**Measurability.** Arm C: colour readback ≥ 0.80 on the confirmation scenes. Arm G: tag readback ≥ 0.80 per feature in
both overlays (behaviour items run first).
Jobs: the same `18x_conf_p22p23_<model>.sh` files (P23 steps run before P22 in each job).
**Kill / narrow.** No layer search, no model or rule change after the data. If H34a is NO TRANSFER in both primary
models, the paper reports that P19's address-like effect did not transfer to rendered scenes at the frozen
configuration and describes what the state carried (H34c–e). If H34f is POSITION, the paper's "address" is described
as a position-bound pointer; if NAME, as a reference resolved through the image's labels; if MIXED, both. Validators
`analysis/p23_validate.py` (arm C) and `analysis/p23g_validate.py` (arm G) recompute every target and prediction from
the prompt text, the metadata and the drawn tag arrangement; exit status 1 on any error.

**Addendum 34a (Sun 11 Oct 2026, 16:56 IST, before any Qwen2.5-VL-7B confirmatory data of P22 or P23): the 7B's
development gates.** P22 (grids 2300–2319): minimum validity 0.986 (L) / 0.989 (A); two-field readback 0.975 / 0.942;
stated combination 0.975 / 0.967: PASS in both conditions. P23 arm C: see the table in amendment 34 (PASS on the point
rule, +0.125 [−0.04, +0.31]). P23 arm G (grids 2560–2599): tag readback 1.000 for both features in both overlays; valid
1.000; unpatched s0 source 0.988 / 1.000; identity exact (320); aligned positive control at L* = 22: +0.562 [+0.44,
+0.69] (layer 20 +0.600, layer 25 +0.219): PASS. Validators: 0 errors (P22, P23 arm C, arm G). The 7B therefore enters
every registered test as a secondary model. Its confirmation job (`182_conf_p22p23_qwen2.5-vl-7b.sh`) is released to
the queue after this addendum is pushed.

**Addendum 34b (Sun 11 Oct 2026, 17:28 IST; registered before any Gemma, 7B or 32B P23 confirmatory data): three
hypotheses discovered in InternVL's arm C confirmation data.** InternVL's registered arm C results (158 pairs) were
computed at 17:33 IST (the analysis run also printed the registered arm G block for the first 2 of 80 InternVL arm G
pairs, which were being generated; that partial output is disregarded and none of the measures below were computed
on arm G data). Post hoc inspection of InternVL's arm C rows (exploratory) found three patterns, which are registered
here as prospective tests on data that do not yet exist. (1) **Instruction-role pointer.** Under patches from sources
whose instruction copies from an object (s0, s2cs, s2sc, x1u), the target answers the colour of the object its *own*
instruction copies from (e, in "Object D takes the color and the shape of object E.") far more often than under the
control source. InternVL: IR_C (s0 − sf) = +0.484 [+0.37, +0.59] (s2cs +0.60, s2sc +0.55, x1u +0.40). The target's
tagged b, the registered address prediction, gets no more answers than objects of another shape. (2) **Shape-keyed
retrieval.** The pairing rule of `tools/p23_select.py` makes the source's queried object share its shape with the
target's c, and the source's b share its shape with the target's b. This was introduced to separate content for shape
questions and was not foreseen as a confound for colour. It confounds the registered A0 and E with retrieval by
shape. Under the control patch, target objects sharing the source q's shape are answered more often than other objects:
InternVL +0.098 [+0.04, +0.16]. H34a/H34b are therefore reported with this confound. (3) In P19's grids (confirmation
data, post hoc) the whole-copy patch also sends answers to the objects of the target's own instruction (d or e: 0.12–0.27
vs 0.10–0.17 under the control), alongside the address at b.
Registered tests (`analysis/p23_addendum.py`, written and run on InternVL's arm C before this addendum; Gemma 97.5%, 7B
and 32B 95%; InternVL reported as the discovery sample for H34i/H34j):
- **H34i** IR_C = P(answer = colour of the target's e | s0) − P(same | sf), on colour rows where e's colour is unique in the
  scene and is not the correct answer. ROLE POINTER if lower > 0.
- **H34j** with the sf patch: per-object answer rate for target objects sharing the source q's shape minus that for
  objects of another shape (colour-unique objects other than the correct one). SHAPE-KEYED if lower > 0.
- **H34k** (arm G, all four models including InternVL) IR_G = P(answer = value of the target tile carrying the target
  instruction's copied-from tag | s0) − P(same | sf), both overlays pooled. ROLE POINTER if lower > 0.

**Addendum 34c (Mon 12 Oct 2026, 01:55 IST, before any Qwen2.5-VL-32B (4-bit) confirmatory data of P22 or P23): the
32B's development gates.** P23 arm C (24 pairs): readback 0.938 (colour) / 0.958 (shape); swapped-tag readback 0.965 /
0.979; no image 0.090 / 0.285 (chance 0.125 / 0.33); S0 copy 0.979 / 1.000; valid 1.000; identity exact (288
self-patches); positive control at L* = 51: +0.146 [−0.02, +0.31] (layer 45 +0.083, layer 58 −0.021): PASS on the point
rule, as for the 7B. P23 arm G (grids 2560–2599, 20 pairs): tag readback 1.000 for both features in both overlays; valid
1.000; unpatched s0 source 1.000 / 1.000; identity exact (320); aligned positive control at L* = 51: +0.269 [+0.13,
+0.40] (layer 45 +0.169, layer 58 +0.075): PASS. P22 (grids 2300–2319): **FAIL in both conditions.** Labelled text:
validity 0.744 (C), 0.828 (S), 0.489 (J9), 1.000 on every two-field interface; two-field readback 1.000; stated
combination 1.000. Image: validity 0.933 (C), 0.953 (J9), 0.972 (TFsc), at least 0.994 elsewhere; readback 1.000; stated
combination 1.000. The failure lies only in letter mass on the single-field interfaces (below 0.5 in up to half the
rows). Validators: 0 errors (P22 5,040 rows; arm C 2,016 behaviour and 2,880 route rows; arm G 960 behaviour and 3,200
route rows).
Consequences, decided from the gate output alone: under amendment 33's kill rule the 32B is reported descriptively for
P22, from its development rows. Its P22 confirmation is not run: Δ2 and Δ1 would rest on single-field interfaces whose
probability lies mostly outside the listed letters, so 4 GPU hours would buy no interpretable estimate. No rule,
prompt or threshold is changed. The 32B enters every registered P23 test (H34a–k) as a secondary model; its
confirmation job (`183_conf_p22p23_qwen2.5-vl-32b-4bit.sh`, P22 steps removed) and the P24 secondary job
(`186_p24_secondary.sh`, which runs the 32B's own P24 development gate as registered in amendment 35) are released to
the queue after this addendum is pushed.

**Note 34d (Mon 12 Oct 2026, 06:24 IST; integrity note, no rule changed): a validator false alarm stopped the 7B's job.**
The 7B's arm C confirmation rows were complete (13,272 behaviour, 18,960 route rows) when `analysis/p23_validate.py`
reported 6 errors, all "identity patch not exact" in 2 of 632 groups (shape questions; layers 0 and 22), and the job
stopped before arm G and P22. In each case the self-patched row has exactly the unpatched scores (largest difference
0.0) and the same prediction. The generator's `same_as_none` flag compared the row's prediction (argmax over the
item's listed options) with the scorer's argmax over every scored letter, which includes off-book code letters
recorded for the letter-route measure ("x:" keys); where an off-book letter scores highest (here the 7B's "S"), the flag
is False although nothing differs. The validator now recomputes identity from the stored rows (same prediction, same
scored options, scores within 1e-3 of the unpatched row) instead of trusting the flag; with it, the 7B, InternVL and
Gemma confirmation files and the 32B development file have 0 errors. The generator is unchanged (it is running for the
32B and produced every registered file); its flag is used by no registered analysis, only by the arm C development gate, which passed in every model (the same
flag issue was found and handled in P19's analysis on 10 Oct; P23's generator reused P19's flag). The 7B's remaining steps (arm G, P22)
run as job 184 after the 32B's P23 job; its arm C rows are kept and were not analysed before this note.

## Amendment 35 (Mon 12 Oct 2026, 00:06 IST, committed and pushed before any of its confirmatory data): do over-updates belong to single-feature questions? (P24)
**Why.** P15 (amendment 27) found the over-update with single-feature questions after one-feature exchanges: asked about
the feature that did not move, all four models often answer with the partner's value. P22 (amendment 33) found, for
one-feature *copies*, that InternVL's over-update (the unchanged shape asked alone: 0.63 correct) disappears when the
same feature is a field of a two-field response (0.99). Gemma does not over-update after copies, but it does after
exchanges (P15). If over-updates are produced by questions that name one feature, a two-field response should remove
them after exchanges too. If they reflect the state the model holds, both interfaces should show them.
**Development (grids 2880–2899, never used before; InternVL and Gemma; `results/<model>/p24_dev.jsonl`).**
`analysis/p24_gate.py` printed only validity and the RB and M2 controls of the two-field interface:
| development (grids 2880–2899) | min. validity L / A | two-field RB L / A | two-field M2 L / A | gate L / A |
|---|---|---|---|---|
| InternVL3.5-8B | 0.987 / 0.997 | 0.992 / 0.917 | 0.967 / 0.725 | PASS / **FAIL** (image arm described, not tested) |
| Gemma-3-27B (4-bit) | 0.997 / 0.993 | 1.000 / 0.992 | 1.000 / 0.967 | PASS / PASS |
Validator (`analysis/p24_validate.py`): 0 errors on 3,000 rows per model. The analysis script was run on the
development rows with its output discarded (exit status only). Qwen2.5-VL-7B and -32B: their development run and gate
are part of their job; their confirmation runs only if their labelled-text gate passes (same thresholds), and the
image arm is tested only where the image gate passes.
No exchange or whole-swap outcome was computed on development data.
**Design** (`experiments/escape/p24_exchange_fields.py`; fresh grids **2760–2879**, never used; 120 grids). P17 feature
grids; labelled lines (L, primary) and image (A, secondary); per grid three pairs (q, b) with a bystander c for the code
books (seed `p24pair-<grid>`); sequences RB, X1c (colours of q and b exchanged; P15 sentence), X1s (shapes exchanged),
W (whole tiles swapped), M2 (q and b named, nothing changes); interfaces C, S, TFcs, TFsc and J9 as in P22 (shared code
books, "<Field> code:" prefills, constrained greedy decoding; forced arm on every sequence). Models: InternVL3.5-8B,
Gemma-3-27B (4-bit) (primary), Qwen2.5-VL-7B, Qwen2.5-VL-32B (4-bit) (secondary). 18,000 item rows per model.
Jobs `jobs/queue/179_conf_p24_primary.sh`, `jobs/queue/186_p24_secondary.sh`.
**Estimands** (`analysis/p24_analysis.py`; X1c and X1s pooled; the untouched feature u of q, whose correct value is q's
own; grid-cluster bootstrap, 4000 resamples):
- OU_single = P(single question about u answered with b's value); OU_field = the same for u as a field of a two-field
  response, averaged over the two field orders.
- **H35a** D = OU_single − OU_field (minus the same on M2): FIELD REMOVES if lower > 0; NO DIFFERENCE if inside
  [−0.05, +0.05]; otherwise INCONCLUSIVE. Primary models 97.5%, secondary 95%.
- **H35b** (secondary, 95%) the moved feature: P(moved feature right) single vs field (a two-field response must not trade
  the moved feature for the untouched one). Reported with the field-order split (u first vs u second).
**Reported, not tested.** Over-update per field order; J9 on exchanges (original tile among wrong answers); W and RB
controls; forced arm (u after the moved field is forced to q's or b's value).
**Kill / narrow.** No model, rule or parser changed after the data. Independent validator `analysis/p24_validate.py`
(targets and options recomputed from the prompt text with `analysis/provenance.py`).

## Amendment 36 (Mon 23 Nov 2026, 00:38 IST = commit 3648984; committed before any confirmation data): tag, position, shape or role across scene layouts? (P25)
*Note, 25 Dec 2026: the messages of the six commits from 22 November to 21 December were shortened before they were first pushed. Their
contents and times are unchanged, but their ids are new. This commit was 0b3c0dc before.*

**Why.** Review of the WACV submission (reviewer ue25, weakness 4): P23's cross-layout scene test was confounded,
because the pairing rule of `tools/p23_select.py` gave the source's addressed object the same shape as the target
object carrying its tag (addendum 34b). The registered address test (H34a) passed, but it could not separate a tag
reference from shape-keyed retrieval. The reviewer asked for "a redesigned scene-pairing experiment that independently
varies tag, position, shape, and role". P25 is that experiment. It uses P19's frozen layers (InternVL 22, 7B 22,
Gemma 37, 32B 51) and P23's prompts, rendering and interchange code, restricted to the whole-copy source (s0) and the
control source (sf).
**Design** (`tools/p25_select.py`, frozen before any model output; `data/clevr/p25_pairs.json`, sha256 2c1a8437…).
Fresh CLEVR v1.0 validation scenes, disjoint from every P21 and P23 scene (selected, reserve or fetched); 16
development and **200 confirmation pairs** (100 congruent, 100 incongruent), formed from metadata only. In each
direction of a pair, three different target objects have unique colours: the object carrying the source's addressed
tag (NAME = the target's b), the object nearest in the image to the source's addressed object (POSITION, at least 20 px
nearer than the next object) and the object the target's own instruction copies from (ROLE = the target's e). The
target's q (the correct answer) is a fourth. The source's two answers (s0: its b's colour; sf: its q's colour) are none
of these four colours, and code books make each source letter name a fifth colour in the target's book. **Shape is
varied by design:** in congruent pairs the NAME object has the source object's shape (as in P23); in incongruent pairs
it does not. Generator `experiments/transfer/p25_factorial.py`: behaviour (readback of q, b, d, e; S0; W) and routes
(targets ask the colour of q after W; patched at L* from s0 or sf on the partner scene; identity at L*). 400 target
groups per model.
**Estimands and tests** (`analysis/p25_analysis.py`, written and committed with this amendment; pair-cluster
bootstrap, 4000 resamples; each model tested on its own, with no primary/secondary split):
- **H36a** (NAME, de-confounded; incongruent pairs): N0 = share at the target's b | s0 − the same | sf, 95%. NAME
  TRANSFERS if lower > 0 and N0 ≥ 0.05; NO NAME TRANSFER if upper < 0.05; otherwise INCONCLUSIVE.
- **H36b** (SHAPE at the tagged object): N0(congruent) − N0(incongruent), 95%. SHAPE CARRIED if lower > 0.
- **H36c** (independent effects): per eligible target object, D = [answer = its colour | s0] − [same | sf], regressed
  (OLS) on NAME, POSITION, ROLE and SHAPE (same shape as the source's b), with covariates size, material, tagged, and
  the sf source's own position and shape. 98.75% intervals for the four effects (Bonferroni over four); PRESENT if
  lower > 0. Eligible objects: unique colour; not the target's q or d; colour none of the source answers or of the
  colours their letters name.
**Predictions from P23** (stated before data): NAME: no transfer in any model; POSITION present in all four (H34e);
SHAPE present in Gemma, the 7B and the 32B (H34j); ROLE present in InternVL and the 7B (H34i).
**Development gate** (16 pairs; `analysis/p25_analysis.py <model> gate` prints only colour readback, median option mass,
identity and the s0 source's accuracy): readback ≥ 0.80, median option mass ≥ 0.80 and every identity patch exact. A
model that fails is reported descriptively from its development rows and is not run on the confirmation pairs.
Validator `analysis/p25_validate.py` (targets, books, letters and identity recomputed from the metadata; exit status 1
on any error). Measurability on the confirmation scenes: colour readback ≥ 0.80. Before this commit, a smoke test on
InternVL (two development target groups of pair 0, six behaviour items; `results/internvl3.5-8b/p25_*_smoke.jsonl`)
checked only that the code runs, the option mass and that identity patches are exact; no candidate share was computed.
**Kill / narrow.** No model, layer, rule or eligibility change after the data. Whatever the verdicts, P25 replaces
P23's confounded scene test in the paper's cross-layout claim; P23 arm C stays in the supplement.

## Kill / narrow rules
- **M1 fails** (the 32B gap disappears under format-robust scoring): the 32B is dropped. The paper rests on 7B + non-Qwen at u ≤ 2 if H1 holds there; otherwise stop.
- **H1 fails in the 32B** at 60 grids: stop the archival paper. The fallback (user's decision) is the non-archival 4-page track.
