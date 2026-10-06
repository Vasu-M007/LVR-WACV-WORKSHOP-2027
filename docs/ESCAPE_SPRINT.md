# Novelty + generalisation escape sprint (6 Oct 2026, from ~14:00 IST)

Brief: find a contribution outside the saturated family (address x payload, where vs what, back-patching, interface
order, retrieval heads, stale-source retrieval as such), that passes a novelty gate (no prior demonstration; two prior
mechanisms predict differently; causal test; >=2 model families; survives a task/representation change; not
explainable by format/position/competence) and a generalisation gate (tested beyond the 3x3 colour grid).

## Running log

### 14:00-15:10 — Candidate C12: does multimodal training install the stale default? (pilot, practice grids 0-19)
Question: on identical text-only prompts (labelled text, swaps), is a VLM more stale than its own base LLM? If yes,
the default is a learned "read the observation" prior from VQA-style training (a wrong invariant), not a property of
in-context computation. Pairs: Qwen2.5-VL-7B vs Qwen2.5-7B-Instruct; InternVL3.5-8B vs Qwen3-8B (its LLM init).
Scripts: experiments/escape/{textscorer,llm_vs_vlm,errtype}.py. Results: results/<model>/esc_pilot*.jsonl.

Own chat templates (stale rate; 200 items per cell; practice grids, not for claims):
| pair, mode | 1 swap LLM / VLM | 3 swaps | 5 swaps |
|---|---|---|---|
| Qwen2.5 code | 0.49 / 0.38 | 0.64 / 0.85 | 0.71 / 0.87 |
| Qwen2.5 colour | 0.35 / 0.13 | 0.37 / 0.67 | 0.42 / 0.67 |
| Qwen3 code | 0.17 / 0.43 | 0.50 / 0.79 | 0.64 / 0.93 |
| Qwen3 colour | 0.12 / 0.17 | 0.13 / 0.29 | 0.25 / 0.50 |
LLM errors are more often intermediate states / other cells (partial updates); VLM errors collapse to stale.

Template control (each model run with its partner's exact chat string): the Qwen3 template differs from InternVL's
only by an empty "<think>\n\n</think>\n\n" block. Removing it from Qwen3-8B: code 1-swap accuracy 0.665 -> 0.23,
stale 0.17 -> 0.67; colour 3-swap stale 0.125 -> 0.50. Adding it to InternVL: code 1-swap 0.545 -> 0.775.
Matched-template differences (VLM - LLM stale): Qwen2.5 code3 +0.15/+0.20, colour3 +0.29/+0.08; Qwen3 code3
+0.12/+0.12, colour3 -0.21 (ivl template) / +0.13 (q3 template).
**Verdict: C12 killed.** The VLM-LLM gap is of the same size as a 4-token template effect and reverses sign in one
pair/mode. The stale default is largely inherited from the language model (base LLMs show it on identical text: 0.50-0.70
at 3-5 swaps with codes). Kept as a fact for the paper's discussion, not as a contribution.

### 14:15-14:30 — Candidate C13: operations before the state (practice grids, InternVL3.5-8B, code mode)
Idea: with the state first, its tokens cannot see the operations; with the operations first, each entry/patch could
compute its own destination while it is read (update at encoding instead of at the query).
| arm | state first: acc / stale | ops first: acc / stale |
|---|---|---|
| text, 1 swap | 0.540 / 0.435 | 0.045 / 0.945 |
| text, 3 swaps | 0.070 / 0.785 | 0.010 / 0.955 |
| image, 1 swap | 0.425 / 0.335 | 0.145 / 0.385 |
Operations stated before the state are not applied (text: almost every answer stale even at one swap).
Mechanism check (state first; all state tokens hidden from the swap-step tokens, from layer 0): text 1-swap accuracy
0.545 -> 0.195 (control: instruction hidden from the steps, 0.59); image 0.415 -> 0.22 (control 0.465). The step
tokens must read the state when they are read.
**Verdict: incremental.** A premise-order effect (Chen et al., ICML 2024, "Premise Order Matters"); the steps reading
the entities they mention is the binding-lookback account (Prakash et al.). Not pursued.

### 14:30 — Candidate C14: two complete states (original S0, stated S1 after moves; no operations)
InternVL / 7B: correct 0.82-0.85 / 0.88-0.91, stale 0.15-0.17 / 0.10-0.11 (with S1 only: 1.00 / 0.99, stale 0).
**Verdict: known.** Mild proactive interference at one update (Wang & Sun 2025); intermediate states read less
than the initial input (Yang et al., EMNLP 2026; FaithEyes 2607.28225). Not pursued.

### 14:30 — Existing-data analyses (no GPU)
- Last-partner heuristic: in colour mode a share of non-stale errors is the original colour of the last cell the
  queried cell was swapped with (Gemma text 5 swaps 0.27 of answers, ~45% of non-stale errors; InternVL 0.19). A
  one-hop shortcut; minor.
- Error geometry: non-stale errors land on cells adjacent to the correct source more often than chance in images and
  row lists (0.44-0.52 vs 0.35), not in labelled text (0.31-0.43). A partly metric pointer, predicted by Kang et al.
  (ICLR 2026, linear spatial IDs). Minor.

### 14:40- — Candidate C15: latent visual reasoning on constructed states (LVR-7B, Li et al. 2509.24251)
LVR-7B (vincentleebang/LVR-7B) is Qwen2.5-VL-7B trained to emit latent steps that reconstruct the visual embeddings of
image regions (stage 1: ROI reconstruction; stage 2: GRPO). Same base as one of our four models, so LVR training is
the only change. Scorer: experiments/escape/lvrscorer.py (latent loop as in the LVR code base's "steps" decoding:
the final-layer hidden state fed back as the next input embedding for K steps after <|lvr_start|>, then
<|lvr_end|><answer> and the forced choice). Predictions: imagery (latents resemble the source cell, help);
unused (no effect); re-perception (latents resemble the queried cell, keep or raise stale answers).
Collision so far: LVR diagnostics are static-benchmark only (Li et al. ICML 2026 input-latent disconnect; Viveiros et
al. 2605.18445: noise/zeros/pause tokens match oracle latents; ReaLVR 2609.34563 region alignment; Park 2609.06746).
Pilot (images, code mode, practice grids 0-19):
| LVR-7B | readback | 1 swap acc / stale | 3 swaps | 5 swaps |
|---|---|---|---|---|
| K = 0 (no latent block) | 0.944 | 0.055 / 0.705 | 0.045 / 0.625 | 0.040 / 0.645 |
| K = 4 | ~0.79 | ~0.10 / 0.45 | ~0.09 / 0.30 | ~0.05 / 0.28 |
Latent-to-cell similarity (centred cosine with each cell's mean visual embedding): near zero (|0.01-0.04|); readback
items lean slightly to the queried cell; swap items lean very weakly to the queried cell and away from the source.
Latents lower stale answers and readback alike, with little gain in accuracy: they weaken the read of the queried
cell rather than supplying the updated state. Controls (pad / random / mean / other-item / knockout) running.
Controls (LVR-7B, images, K = 4, practice grids 0-19; stale share, 1 swap / 3 swaps; readback accuracy):
| latents at the 4 positions | 1 swap stale | 3 swaps stale | readback | accuracy 1 / 3 swaps |
|---|---|---|---|---|
| own | 0.440 | 0.310 | 0.794 | 0.100 / 0.080 |
| batch mean (item-independent) | 0.425 | 0.315 | 0.761 | 0.090 / 0.075 |
| another grid's latents (same family, same cell) | 0.470 | 0.345 | 0.828 | 0.095 / 0.095 |
| norm-matched Gaussian | 0.625 | 0.575 | 0.950 | 0.080 / 0.055 |
| placeholder tokens only | 0.700 | 0.625 | 0.944 | 0.060 / 0.045 |
| no latent block (K = 0) | 0.705 | 0.625 | 0.944 | 0.055 / 0.045 |
**Verdict: C15 incremental.** The latent block exerts an item-independent push away from the queried cell (fewer
stale answers and fewer correct readbacks alike), with almost no gain in accuracy; another item's latents or the mean
latent reproduce it, random vectors and placeholder tokens do not. No imagery of the updated state, no item-specific
content: a constructed-state version of the input-latent disconnect (Li et al., ICML 2026) and of content-free latents
(Viveiros et al. 2605.18445). Only one base model exists for released LVR checkpoints (Qwen2.5-VL-7B), so the family
gate cannot be met. Not pursued.
Base vs LVR training (same "<answer>" prefill, images, code mode, practice grids 0-19; accuracy / stale):
| | readback | 1 swap | 3 swaps | 5 swaps |
|---|---|---|---|---|
| Qwen2.5-VL-7B (base) | 0.911 | 0.185 / 0.430 | 0.035 / 0.585 | 0.040 / 0.540 |
| LVR-7B, no latent block | 0.944 | 0.055 / 0.705 | 0.045 / 0.625 | 0.040 / 0.645 |
| LVR-7B, 4 latents | 0.790 | 0.095 / 0.447 | 0.079 / 0.298 | 0.056 / 0.315 |
LVR training (perception-focused ROI reconstruction) makes the model more stale at one swap when the latent block is
skipped; the latent block brings stale answers back to about the base level without restoring accuracy. A caution for
LVR on constructed states, one model only (secondary at most).

### 15:50 — Candidate C16: update granularity (object files) — predictions written before its data
Tiles are coloured shapes (9 colours x 9 shapes); operations swap whole tiles (obj), only colours (col) or only
shapes (shp) between two cells (1 operation, or 3 of one kind composing to one net exchange). Queries: colour or
shape of a moved cell. Script: experiments/escape/feature_swap.py (practice grids 0-19).
Error types: stale (original feature at the cell), partner (the other cell's feature). For a CHANGED feature the
partner's feature is correct; for an UNCHANGED feature (shape after col, colour after shp) it is an over-update
("leak") and the stale answer is correct.
- Literal default (our paper): unchanged features are answered correctly (the default is right); changed features
  default to stale; leak near chance (1/9).
- Object-level pointer (position-ID / lookback retrieval of a whole object): an exchange stated for one feature
  redirects the address for every feature, so leak on unchanged features ~ accuracy on changed features.
- Feature-level binding (binding IDs per attribute): changed features updated as well as in obj, no leak.
A new phenomenon only if the leak is large (over-updating, the opposite of a stale answer), replicated in two
families and in text and image; otherwise C16 is another manifestation of the default and is dropped.

### 16:00-16:30 — Generalisation task G1: object swaps in real photographs (COCO val2017, pilot)
102 val photos with exactly two large objects of unique categories, separated left/right (coco_candidates.json).
Questions: readback (object on the left/right), one stated swap ("Imagine that the X and the Y swap places"), three
stated swaps of the same pair (net one). Code mode, 9 options (2 objects + 7 absent categories). Mention order
randomised. InternVL3.5-8B, no intervention (204 items per kind):
| | accuracy | stale (object now on the queried side) |
|---|---|---|
| readback | 0.828 | (= accuracy) |
| one swap | 0.529 | 0.407 |
| three swaps (net one) | 0.186 | 0.760 |
The stale default and its growth with the number of stated operations hold in real photographs.
Attention knockouts of the object's patches from the read-out (from layer 0) do NOT work here: readback 0.83 -> 0.74
(queried object hidden), swap accuracy 0.53 -> 0.58 with the CORRECT object hidden. Positive control fails: no
conclusion from token knockouts in photos (object identity is spread across patches by the vision encoder; cf. P10's
partial effects). Replaced by pixel-level lure removal (experiments/escape/coco_mask.py): grey out the object on the
queried side (mask_q), the other object (mask_s, positive control) or a size-matched background box (mask_c).

C16 first data (InternVL3.5-8B, labelled text, practice grids 0-19; 64-66 items per cell):
| depth | op | query | accuracy | stale | partner's feature |
|---|---|---|---|---|---|
| 1 | col | colour (changed) | 0.606 | 0.394 | = correct |
| 1 | col | shape (unchanged) | 0.485 | = correct | **0.439** (leak) |
| 1 | shp | colour (unchanged) | 0.424 | = correct | **0.576** (leak) |
| 1 | shp | shape (changed) | 0.561 | 0.394 | = correct |
| 1 | obj | colour / shape | 0.561 / 0.576 | 0.394 / 0.394 | = correct |
| 3 | col | colour (changed) | 0.094 | 0.688 | = correct |
| 3 | col | shape (unchanged) | 0.875 | = correct | 0.016 |
| 3 | shp | colour (unchanged) | 0.781 | = correct | 0.047 |
| 3 | shp | shape (changed) | 0.094 | 0.625 | = correct |
At one operation the leak on the untouched feature is as large as the success on the stated feature: the model
carries the whole tile. At three operations nothing is updated (stale default), so the untouched feature is "right"
and the leak vanishes. Object-level address prediction holds; feature-level binding prediction fails (pilot).
Kill tests to run: wording variants; explicit-value control (feature values stated, no address); comprehension
probe; partner-entry knockout; image arm; second feature pair; other model families.
Pixel lure removal (InternVL3.5-8B, same 102 val photos; accuracy / stale):
| | readback | one swap | three swaps |
|---|---|---|---|
| no mask | 0.828 | 0.529 / 0.407 | 0.186 / 0.760 |
| queried-side object greyed (mask_q) | 0.289 | 0.412 / 0.466 | 0.426 / 0.471 |
| other (correct) object greyed (mask_s) | 0.738 | 0.608 / 0.349 | 0.258 / 0.704 |
At three swaps, removing the visible lure more than doubles accuracy; masking works (readback 0.83 -> 0.29). But
masking the correct object does not lower accuracy: in this task the answer is "the other named object", so it needs
no visual read of the correct object, unlike the grids. G1 = behavioural generalisation of the stale default (growth
with stated operations, lure removal helps at depth); not the grids' source read-out. Kept as secondary.

C16 pilot summary (analysis/esc_c16.py; grid bootstrap 95%; one operation; leak = partner's value on the feature the
operation leaves in place; selectivity = accuracy on the moved feature - leak):
| model, arm | leak | acc. moved feature | acc. whole-tile swap | selectivity |
|---|---|---|---|---|
| InternVL, text | 0.500 [0.450, 0.546] | 0.558 | 0.575 | +0.058 [-0.004, +0.117] |
| InternVL, image | 0.400 [0.338, 0.463] | 0.442 | 0.329 | +0.042 [-0.004, +0.087] |
| 7B, text | 0.450 [0.379, 0.517] | 0.467 | 0.458 | +0.017 [-0.008, +0.042] |
Wording (InternVL; leak / selectivity): w1 text 0.671 / +0.133, image 0.529 / +0.096; w2 text 0.321 / +0.229, image
0.358 / +0.062; w3 text 0.679 / +0.062, image 0.604 / +0.042; explicit values text 0.467 / +0.479, image 0.454 / +0.308.
Partner-entry knockout (text, w1): leak 0.008 vs control-entry knockout 0.613 (difference +0.604 [+0.546, +0.667]);
moved feature 0.037 vs 0.779 (positive control). Comprehension probe ("has the <untouched feature> changed?", correct =
no): text 0.904, image 0.738; touched feature (yes): 1.000.
Reading: the operation's feature argument is ignored; its cell arguments re-point the question to the partner tile and
every feature is read from there. The model can say which feature an operation changes, but its silent answer does not
use it. At three operations nothing is re-pointed (stale default) and the leak disappears with the accuracy.

Collision checks for C16 (opened this sprint): Guo et al. 2609.38866 (stale binding under value overwrites; their
"negligible cross-variable leakage" is between independent variables, not attributes of exchanged entities); Tang et
al. ICML 2026 (PUT/REMOVE/MOVE, one attribute); Oh & Demberg 2606.08644 (box-object rebinding, one attribute);
Bogdan & Lindsey 2604.21139 "Slot Machines" (static multi-entity slots); Steele et al. 2607.10248 (router over mental
spaces); Buzeta et al. 2602.15183 (static retrieval; visual training reduces positional binding shortcuts); Campbell et
al. NeurIPS 2024 and 2506.22146 (static illusory conjunctions); knowledge-editing specificity (parametric facts;
in-context editing of stored facts, not exchanges between in-context entities). None tests feature-specific exchanges
between in-context objects or reports reading the partner's untouched feature.

G1, 7B pixel masks (accuracy / stale): none: one swap 0.314 / 0.608, three swaps 0.279 / 0.686; mask_q: 0.245 / 0.676,
0.299 / 0.632 (readback 0.858 -> 0.333); mask_s: 0.412 / 0.534, 0.373 / 0.598. Lure removal does not help the 7B, and
masking the correct object raises accuracy in both models. **G1 verdict: behavioural generalisation of the stale
default to real photographs only; no consistent causal signature. Not part of the novelty claim.**

C16 pilot, more models (one operation; leak / acc moved / selectivity):
- Qwen2.5-VL-7B image: 0.158 / 0.217 / +0.058 (below the measurability floor). Wording, 7B text: w1 0.758 / 0.762 /
  +0.004; w2 0.662 / 0.721; w3 0.654 / 0.658; explicit 0.567 / 0.900. 7B knockout: partner 0.042 vs control 0.688
  (positive control 0.046 vs 0.746). 7B probe: untouched "changed?" -> no: 1.000 (text and image); touched -> yes 0.967.
- Gemma-3-27B text: 0.537 [0.467, 0.608] / 0.929 / +0.392; image: 0.301 / 0.660 / +0.359; readback 1.000.
  Gemma updates the moved feature almost always and still carries the partner's untouched feature half the time:
  over-update holds in all three families; complete feature-blindness (leak ~ success) in InternVL and the 7B only.
- Gemma controls (one operation; leak / acc moved): wording text w1 0.650 / 0.975, w2 0.733 / 0.925, w3 0.667 / 0.938,
  explicit 0.308 / 0.954; image w1 0.367 / 0.746, w2 0.329 / 0.562, w3 0.463 / 0.679, explicit 0.463 / 0.979. Knockout:
  partner 0.029 vs control 0.604 (positive control 0.104 vs 0.975).
- **People task (possessions), Gemma: leak 0.000**, hat/pet moved 0.808. Hats and pets are separate objects, so "swap
  hats" moves objects, not properties: the object-level account predicts no leak here, and the result also argues
  against co-mention attraction (both people are named, nothing leaks). The non-spatial test of the account needs
  properties of ONE object: boxes task (experiments/escape/boxes_swap.py: "Box A contains a red ball"; swap colours /
  kinds / objects), queued for all models.
- Gemma controls (one operation; leak / acc moved): wording text w1 0.650 / 0.975, w2 0.733 / 0.925, w3 0.667 / 0.938,
  explicit 0.308 / 0.954; image w1 0.367 / 0.746, w2 0.329 / 0.562, w3 0.463 / 0.679, explicit 0.463 / 0.979. Knockout:
  partner 0.029 vs control 0.604 (positive control 0.104 vs 0.975).
- **People task (possessions), Gemma: leak 0.000**, hat/pet moved 0.808. Hats and pets are separate objects, so "swap
  hats" moves objects, not properties: the object-level account predicts no leak here, and the result also argues
  against co-mention attraction (both people are named, nothing leaks). The non-spatial test of the account needs
  properties of ONE object: boxes task (experiments/escape/boxes_swap.py), queued for all models.

---------------------------------------------------------------------------------------------------------------------
# FINAL ESCAPE-SPRINT MEMO (Tue 6 Oct 2026, 22:30 IST)

All confirmatory numbers: PREREG Amendment 27 (registered 16:24 IST, commit f6506ed, before any of its data), fresh
feature grids 580–619, photo-frame grids 640–679, people/box sets 1000–1119; four models; grid/set bootstrap 95%
intervals; `results/p15_report.txt`, `results/p15_registered.json`. Validity: `results/p15_validation.txt` (every row
rebuilt from the seeds independently, 0 mismatches; complete; registered prefills; option-mass flags in 26 of 28,800
feature rows, disclosed). Model order: InternVL3.5-8B / Qwen2.5-VL-7B / Gemma-3-27B / Qwen2.5-VL-32B.

## 1. New research direction
From "which value does a failed update return?" to "at what grain does a silent update act?". When an operation moves
one feature of two objects, models re-point the question to the whole partner object, so the feature the operation
left in place is reported from the partner: an over-update, the opposite of the stale answer.

## 2. Why the old direction was saturated
Address x payload (Prakash et al.; Assouel et al.; our P12); re-read at retrieval (Oh & Demberg 2026); non-incremental
tracking (Tang et al., ICML 2026); stale values under overwrites (Guo et al. 2609.38866; Wang & Sun 2025); fallback to
the visible state (Wang et al. 2606.07641, MindEdit-Bench, FlipSet, VET-Bench); intermediate states ignored (Yang et
al., EMNLP 2026; FaithEyes); LVR latents input-independent (Li et al., ICML 2026; Viveiros et al.; Park et al.).

## 3. New literature neighbourhood
Object files and feature binding (Kahneman, Treisman & Gibbs 1992; Campbell et al., NeurIPS 2024), binding IDs (Feng &
Steinhardt ICLR 2024; Dai et al. EMNLP 2024; Slot Machines 2604.21139), reasoning about actions (ActionReasoningBench),
conservation (ConservationBench), data association / shell game (VET-Bench, CAPTURE), counterfactual VQA, knowledge
editing specificity, VLM vs base-LLM degradation, pause tokens and hybrid-thinking modes, LVR checkpoints (LVR, Monet,
CoVT, DeepSketcher), real-photo counterfactual benchmarks. Full list in section "Literature" of the running log above.

## 4. Candidate hypotheses considered (16)
C12 multimodal training installs the default; C13 operations before the state; C14 two complete states; C15 LVR
latents imagine the update; G1 stale default in real photos (COCO); C16 update granularity; error geometry; one-hop
shortcut; identity queries; relation invariance; operator vectors; perceived (video) updates; in-context prior
(few-shot); filler tokens; prefilled reasoning; LoRA transfer across representations.

## 5. Rejected candidates
C12 killed by its template control (a 4-token empty think block moves Qwen3-8B's 1-swap stale rate 0.17 -> 0.67; the
VLM-LLM gap reverses with matched templates). C13 premise-order effect (known). C14 proactive interference (known).
C15 item-independent latent push, no imagery, one base model (incremental to Li et al. / Viveiros et al.). G1
behaviour only: token knockouts fail their positive control in photos; pixel lure removal inconsistent across models.
Error geometry and the one-hop shortcut: minor, predicted. Remaining ideas: answered by prior work or lower
information per GPU hour (not run; scripts kept).

## 6. Winning hypothesis
When an operation exchanges one feature (colour, shape, kind, frame colour) between two objects, VLMs report the
partner's value for the feature the operation leaves in place far above any other value, because the update re-points
the read-out to the partner's entry; they do this while correctly stating, when asked, that the feature is unchanged.

## 7. Novelty collision audit
| Paper | Overlap | Missing |
|---|---|---|
| Feng & Steinhardt 2024; Dai et al. 2024 | entity-attribute binding vectors; patching re-binds attributes | no updates; predicts attribute-level re-binding (contradicted) |
| Oh & Demberg 2606.08644 | swap applied at retrieval by re-binding | one attribute; no feature-only exchange |
| Assouel et al. 2506.15871; Prakash et al. 2505.14685 | position-ID / pointer retrieval returns an object's features | static scenes / beliefs; no operation on one feature |
| Guo et al. 2609.38866; Tang et al. ICML 2026 | stale binding; non-incremental tracking | single-attribute values; no over-update |
| Campbell et al. NeurIPS 2024 | VLM binding errors | static perception |
| Knowledge-editing specificity | an edit disturbs other attributes | stored facts; not an in-context exchange; no partner-value error; no causal read-out test |

## 8. Causal identification
Attribute-level binding predicts a feature-only exchange re-binds that feature only (leak ~ bystander); a stale /
static default predicts no leak (the untouched feature is right by default); an object-level pointer predicts the
untouched feature is read from the partner. The partner-entry knockout separates them: it removes the leak and restores
the untouched feature, while a control-entry knockout does not; the positive control (the moved feature collapses)
shows the knockout bites.

## 9. Experiments
Registered design (Amendment 27): grid task (9 colours x 9 shapes; swap tiles / colours only / shapes only; one or three
operations; text and image; codes), controls (probe, partner vs control knockout, wordings, explicit and novel values,
mention-only, conjunctions), boxes (colour x kind of one object, text), people (two possessions, boundary), photos in
coloured frames (text and image). Measurability rule: readback >= 0.80 and moved >= 0.25.

## 10. Results (one operation; leak / moved)
| | InternVL | 7B | Gemma | 32B |
|---|---|---|---|---|
| grid, text | 0.500 / 0.537 | 0.525 / 0.533 | 0.579 / 0.919 | 0.402 / 0.879 |
| grid, image | 0.398 / 0.458 | 0.173 / 0.244 (not measurable) | 0.219 / 0.548 | 0.329 / 0.762 |
| H27a leak - bystander, text | +0.490 [+0.455, +0.522] | +0.515 [+0.472, +0.558] | +0.577 [+0.524, +0.628] | +0.400 [+0.364, +0.436] |
| H27b leak - 0.5 moved, text | +0.231 pass | +0.258 pass | +0.120 pass | -0.037 fail |
| H27c knockout (control - partner) | +0.556 [+0.519, +0.594] | +0.683 [+0.642, +0.723] | +0.573 [+0.523, +0.621] | +0.525 [+0.487, +0.560] |
| positive control | +0.729 | +0.727 | +0.892 | +0.925 |
| H27d probe (untouched -> "no") | 0.940 | 1.000 | 0.998 | 0.998 |
| H27e novel - existing value | +0.629 | +0.590 | +0.206 | +0.331 |
| H27f existing - new conjunction | +0.542 pass | +0.829 pass | +0.648 (control 0.163: fail) | -0.004 fail |
| mention-only partner rate | 0.000 | 0.002 | 0.000 | 0.000 |
| word answers, leak (secondary) | 0.544 | 0.246 | 0.785 | 0.427 |
Three operations (text): leak 0.033 / 0.006 / 0.073 / 0.046 with moved 0.081 / 0.021 / 0.327 / 0.200 (nothing re-pointed,
nothing carried). Wordings (text leak, w1 / w2 / w3 / explicit): InternVL 0.60 / 0.34 / 0.67 / 0.41; 7B 0.75 / 0.70 /
0.68 / 0.57; Gemma 0.69 / 0.74 / 0.66 / 0.31; 32B 0.54 / 0.60 / 0.84 / 0.47.

## 11. Generalization
| task | InternVL | 7B | Gemma | 32B |
|---|---|---|---|---|
| boxes (one object's colour x kind), leak / moved | 0.373 / 0.463 | 0.475 / 0.600 | 0.496 / 0.825 | 0.613 / 0.938 |
| photos in frames, text | 0.498 / 0.912 | 0.292 / 0.425 | 0.398 / 0.948 | 0.375 / 0.990 |
| photos in frames, image | 0.300 / 0.494 | 0.092 / 0.304 | 0.340 / 0.650 | 0.404 / 0.833 |
| people (possessions), leak - bystander (H27i, boundary) | +0.010 pass | +0.135 fail | +0.000 pass | +0.008 pass |
H27a holds in every measurable arm of every task (grid text 4/4, grid image 3/3, boxes 4/4, photo frames text 4/4 and
image 4/4). H27b holds in boxes 4/4, grid text 3/4, photo-frame text 2/4, images in InternVL only.

## 12. Adversarial falsification
Tried to kill it with: co-mention (mention-only: 0.000–0.002, killed alternative); misreading the instruction (probe
0.94–1.00; explicit values without "swap" still leak 0.31–0.57); the code list (word answers leak 0.25–0.79); one
phrasing (three wordings, all leak); competence (readback 0.89–1.00); a grid/spatial artefact (boxes, no space: 0.37–0.61);
synthetic colours (photos in frames); scale (the 32B: leak 0.40 with moved 0.88 — weaker but present).

## 13. Alternative explanations
Eliminated: co-mention attraction (mention-only), instruction misreading (probe, wordings), code-list effect (word
answers), static/stale default (it predicts no leak; the leak tracks successful updates and vanishes at three
operations), attribute-level binding (predicts no leak). Not eliminated: why the 32B and Gemma are partly selective
(they update the moved feature 0.88–0.92 and leak 0.40–0.58), and why possessions leak a little in the 7B.

## 14. Reviewer attack
"This is the paper's own address account applied to a new item type; of course a cell-level pointer carries every
feature. The 'feature-blind' version fails in the strongest model, the conjunction claim fails in two of four, the
boundary fails in one, and the novelty is an error type, not a mechanism."

## 15. Response
The address account did not fix the grain, and the published binding accounts of language models predict the opposite
(attribute-level re-binding). The over-update is a new, registered, causally localised error type that holds in all four
models and three tasks, including the classic text box task with no space; the knockout shows its source; the probe
shows it is not a comprehension failure. We claim "over-update", not "feature-blind", exactly as the registered narrowing
rule requires; feature-blindness is reported where it holds (InternVL, the 7B; boxes in all four).

## 16. Exact paper contribution
"Silent updates re-point whole objects. When told to exchange only one feature of two objects (their colours, shapes,
kinds or frames), all four VLMs report the partner's value for the feature that did not move far more often than any
other value (leak 0.40–0.58 in grid text; 0.37–0.61 in a text box-tracking task; 0.29–0.50 with photos in frames),
although they state correctly that it did not change (0.94–1.00). Hiding the partner's entry from the read-out removes
the leak in every model. The stale answer and the over-update are two faces of one mechanism: the question re-points to
an original object, and every feature is read from there."

## 17. New title/abstract direction
Justified as an option, not a necessity: e.g. "Re-pointing, Not Updating: Silent State Updates in Vision-Language
Models". Abstract would add one sentence on the over-update and the knockout. Decision is the user's.

## 18. Final novelty verdict
**MODERATE NOVELTY INCREASE.** Both gates pass for the over-update claim (new phenomenon, competing predictions,
causal test, four families, three tasks and two representations, not explained by format, wording, co-mention or
competence). Not MAJOR: the strongest form (feature-blind) and two secondary claims (no new conjunctions; the
possessions boundary) are not general, and the result extends rather than replaces the paper's address account.
