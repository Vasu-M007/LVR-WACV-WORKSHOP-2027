# Progress log

All times are IST (UTC+5:30). Newest entries first. Each experiment entry links to its results file and compute-log line.
Labels: **[Observed]** comes from a finished run · **[Decision]** is a choice made at a checkpoint · **[Plan]** is not yet run.

## Now running (updated 4 Oct ~00:45 IST)

**Repository restructured** (3 Oct): library in `gridsim/`, scripts in `experiments/` and `analysis/`, the GPU queue in
`jobs/`, documents in `docs/` (this file). Behaviour unchanged (identical prompt/image hashes; `verify_claims.py` 53/53;
reports regenerate byte-identically). Old → new file names: [README.md](README.md#old-file-names--new-locations-prereg-and-older-progress-entries-use-the-old-names).
Older entries below use the old file names.

GPU queue: **empty** (4 Oct ~22:20 IST; Amendment 21 done: P11a, P11b, P9c; the VM stopped once during the Gemma run,
which resumed from the written items, job 94). Next: review the evidence and the
figure proposal (`docs/PAPER_PLAN.md`), story freeze Tue 6 Oct 12:00 IST. Dropped before data: P2, P4, P6, Gemma on grids 100–159
(Amendment 6), the first Amendment 10 draft, the 7B image arm and Gemma colour mode (Amendment 11). On hold: P3a.

---

### 4 Oct ~22:20 IST: Amendment 21 results (read-out anatomy, colour-word timing, anchoring test) [Observed, registered]
Why: the paper review found that the "question" route of P3c/P3e/P3f includes the code list, and that with colour-word
answers the queried entry is still read after 3/4 depth (P3c colour mode), so "entries first" was a code-mode result.
Files: `results/<model>/p11_split.jsonl`, `p11_items.jsonl` (+ local `p11_attention_*.npy`), `p3f_pointer_colour.jsonl`,
`p9c_anchor.jsonl`; report sections P11a, P11b, P9c in `results/phase2_report.txt`.
- **P11a (code answers): the code list reads the original state, the question reads the moves.** Queried entry hidden
  from the code list alone: stale 0.80 → 0.03 (InternVL text), 0.40 → 0.03 (image), 0.82 → 0.13 (7B), 0.48 → 0.02 and
  0.58 → 0.11 (Gemma text, image); share of the whole read-out's effect 0.87–1.00. Correct entry hidden from the code
  list: accuracy ≤ 0.03. Code-list primary passes in all three models (general). From the question alone: small (≤ 0.22
  of the effect; passes in InternVL and the 7B, not in Gemma text, so not general). Steps hidden from the question:
  stale 0.85–1.00; from the code list: −0.08 to +0.02. The code-list fetch is mostly over by half depth.
- **P11b (colour words): primary holds** (InternVL +0.635, 7B +0.607). Steps from 3/4: +0.000 (InternVL), +0.007 (7B,
  CI just above 0); queried entry from 3/4 still +0.21 / +0.43. Ordering rule: entries after the move information in
  InternVL; no order claimed for the 7B.
- **P9c (anchoring): not an explanation.** Primary passes in InternVL image (+0.023; 31% of the after-naming increase)
  and the 7B image (+0.013; 4%), reverses in Gemma text (−0.073: blocking raises stale 0.38 → 0.45). The registered
  minimum (2 of 3) is met, but the paper does not attribute the order effect to an early fetch.
- **Attention by part (exploratory):** code list attends equally to queried, correct and control cells (0.98–1.01);
  the question's top heads prefer the queried/correct cells (1.4–1.9); P3e top-64 heads: code list 1.8–5.9× the
  question per token. This explains the non-specific P3e heads.
- **Paper:** mechanism rewritten around the read-out (code list = stage 1, question = stage 2), Figure 1(b) redrawn,
  timing figure gains colour-word panels, Table 1 gains the split, supplement Table S3 + P11b/P9c/attention paragraphs;
  order section reports the failed anchoring account. Also fixed: "fresh grids" claims (blocks), colour-mode scope of the
  sign flip, repaint and order wording, 7B below-chance interval, figure order. Verifier 208/208; main text ends on p. 8.

---

## Status board

| Item | State |
|---|---|
| CP2 idea decision | Approved 2 Oct with the external reviewer's required changes |
| Environment + harness | Done and verified (2 Oct) |
| E0 feasibility (Gate 1) | **FAILED** (2 Oct): rotations/flips are at chance silently for both models; fallback ladder exhausted |
| Pivot diagnostic: swap operations | Done: 1 swap solvable (img 0.50, txt 0.40), any extra clause collapses to ~chance |
| Direction after Gate 1 failure | User chose: bigger model (32B 4-bit) + fixed swap diagnostics (~18:05) |
| 32B / prefill batch | Done: rotations infeasible; swaps on 32B have range; image > text |
| Rethink + validation | Done: see RETHINK.md (recommend option 1: silent visual advantage + lexical capture) |
| M1 format check (32B) | Done: gap halves under format-robust scoring; 1-swap advantage gone vs H/E; H6 robust |
| Confirmatory runs (PREREG) | Done (32B, 7B, InternVL3.5-8B); H8 done (guarded); codebook control running |
| E1 headline ΔD (Gate 2) | Not started |
| E2 controls (Gate 3) | Not started |
| E4 probes / E5 back-patching | Not started |
| E6 Qwen3-VL-8B | Not started |
| Story freeze | Target Tue 6 Oct 12:00 |
| Submission | Target Fri 9 Oct 18:00 (hard deadline Sun 11 Oct 17:29:59) |

---

## Sun 4 Oct 2026

### ~05:45 IST: exploratory dose check (Amendment 20): the 32B's photo lookup is mostly not in its colour-chosen heads [Observed, exploratory]
32B, photo grids, image arm, 3 swaps, queried photo hidden in 256 colour-chosen heads (10% of 2560): image-arm heads
+0.028 vs random −0.012 (difference +0.040 [+0.017, +0.063], about 30% of the all-heads +0.133); text-arm heads − random
+0.013 [−0.007, +0.033]. **Reading:** in the 32B the photo lookup is not carried by the heads that read colour grids,
even at 10% of heads; in Gemma it largely is (89% with 64 heads). Head sharing across *formats* (text vs image, same
tiles) is robust (ρ 0.85–0.90, causal transfer in InternVL and Gemma); sharing across *stimuli* (colour → photo) is
model-specific. GPU work for the night ends here (queue empty).

### ~05:30 IST: P10h (Amendment 19, 32B): registered primary FAILS; head sharing across formats replicates [Observed, pre-registered]
- **Colour-grid head overlap in the 32B (secondary):** Spearman ρ of head lookup scores, text vs image, 0.877; top-16
  overlap 8 of 16 (2560 heads; chance 0.10). Cross-format head sharing now holds in three models with both arms (InternVL ρ 0.85, Gemma 0.90, 32B 0.877).
- **Primary (both parts): fails.** Photo grids, image arm, 3 swaps, queried photo hidden in 64 heads chosen on the
  colour grids: image-arm heads − random +0.017 [+0.002, +0.033] (passes, but 13% of the all-heads +0.133); text-arm
  heads − random +0.003 [−0.010, +0.017] (fails).
- **Reading:** colour-chosen heads carry most of the photo lookup in Gemma (0.335 of 0.377, exploratory), a small part
  in InternVL (0.045 vs 0.015 random, of 0.152, exploratory), and very little in the 32B with 64 of 2560 heads
  (registered). The claim "the same heads read photos" is narrowed to Gemma; the open question is whether the 32B's
  lookup is spread over more heads (64 is 2.5% of its heads vs 3.2% Gemma, 5.6% InternVL). Exploratory dose check
  below (k = 256).

### ~05:10 IST: P10 InternVL and 7B (exploratory); photo test complete in all four models [Observed, exploratory]
Excluded from the registered test by the pilot rules (InternVL recognition 0.848 here, 0.844 in the pilot; the 7B
below-chance accuracy); identical design and analysis.
- **InternVL:** image-arm stale at 3 swaps 0.333 (accuracy 0.207). Queried photo hidden: stale −0.152 [0.117, 0.188],
  accuracy +0.037; correct photo hidden: accuracy −0.087; untouched photo +0.017 (n.s.). Steps hidden: stale 0.833
  (pooled; − instruction +0.505), still needed from half depth (+0.205). Photo entries fetched by half depth (queried
  photo from ℓ ≥ 18: +0.043). **Colour-chosen heads transfer weakly here:** image-arm top-64 +0.045 vs random +0.015
  (difference +0.030 [+0.010, +0.052]), text-arm top-64 +0.053, of the all-heads +0.152 (Gemma: 0.335 of 0.377).
- **7B:** image-arm stale 0.748 (accuracy 0.035); labelled object names 0.873; behaviour only.
- **Summary across the four models (photos, image arm, 3 swaps):** stale 0.29 (32B), 0.33 (InternVL), 0.75 (7B), 0.63
  (Gemma), all far above 1/9. The two-stage signature (queried photo hidden → fewer stale answers; steps hidden → mostly
  stale; photo entries fetched by half depth while the steps are still needed) holds in all three knockout models.

### ~04:50 IST: P10 Gemma (exploratory): colour-selected lookup heads carry the stale lookup for photos [Observed, exploratory]
Excluded from the registered test by the pilot range rule (accuracy below chance because stale answers dominate);
identical design and analysis. Image readback 0.857; image-arm stale at 3 swaps 0.625 (accuracy 0.072).
- Queried photo hidden from the question: stale 0.625 → 0.248 (+0.377 [+0.337, +0.418]), accuracy +0.065; correct
  photo hidden: accuracy −0.027 (floor; `minimal` −0.178); untouched photo: −0.017.
- Swap steps hidden: stale 0.759, accuracy 0.023 (pooled; − instruction +0.254).
- **Heads chosen on the colour grids** (P3e lists), queried photo hidden in 64 heads only: colour image-arm heads
  +0.335 [+0.288, +0.383] (89% of all heads' +0.377), colour text-arm heads +0.238 [+0.198, +0.280], random −0.000.
  The lookup heads transfer across stimuli (colour → photo) and modalities (text → photo).
- Timing: the queried photo's effect from half depth is +0.067 (vs +0.377 from layer 0); steps from half depth +0.052.

### ~03:40 IST: P10 registered (32B): the stale lookup holds with natural photos; all three primaries pass [Observed, pre-registered]
Amendment 18, fresh grids 400–459, Qwen2.5-VL-32B (image readback 0.956).
- **P10a passes:** image-arm stale share at 3 swaps 0.293 [0.265, 0.323] (chance 0.111); it grows with swaps
  (+0.208 from 1 to 3). Labelled object names 0.575.
- **P10b passes (both parts):** hiding the queried photo from the question cuts stale answers 0.293 → 0.160 (+0.133
  [+0.107, +0.162]) and raises accuracy +0.058; hiding the correct photo drops accuracy 0.335 → 0.178 (+0.157 [+0.127,
  +0.188]); hiding an untouched photo: −0.028. The photo effects are **partial** (colour InternVL text: 0.80 → 0.02):
  object identity likely also reaches the question through other image tokens (global attention in the vision encoder).
- **P10c passes:** without the swap steps the answer is the original object: stale 0.772, accuracy 0.027 (pooled);
  stale(steps) − stale(instruction) +0.588 [+0.533, +0.639].
- **Timing (secondary):** from half depth (ℓ ≥ 32 of 64) the steps are still needed (+0.458 [+0.408, +0.508]) while the
  queried photo's effect halves (+0.068 vs +0.133): the entries are fetched before the move information arrives.
- Text arm (object names): queried line hidden stale 0.575 → 0.078, accuracy +0.242. **First mechanism result for the
  32B** (no colour-grid mechanism runs): the two-stage question-time lookup now holds in four models.
- Per-class: stale 0.21 (gas pump) to 0.42 (cassette player); no class drives the effect. Weakest recognition: chainsaw 0.88.

### ~02:40 IST: P10 pilot outcome and decision; Amendment 18 registered [Observed (pilot) + Decision]
Pilot, practice grids 900–919 (image readback / image `noncancel3` accuracy / stale): 32B 0.956 / 0.365 / 0.305;
InternVL 0.844 / 0.220 / 0.345; 7B 0.922 / 0.040 / 0.730; Gemma 0.856 / 0.050 / 0.660. Stale answers with photos are
far above chance (1/9) in all four. By the rules written before the pilot, only the 32B passes (InternVL misses
recognition by 0.006; the 7B and Gemma fall below chance accuracy, because stale answers dominate). **Rules kept as
written:** registered photo test = the 32B (behaviour + knockout battery); InternVL, Gemma and the 7B run the identical
design as **exploratory**. The range rule was mis-specified (it treats the effect itself as a floor); stated in
Amendment 18, not changed. Weakest classes for recognition: horn (InternVL 0.65), chainsaw (Gemma 0.74), gas pump.

### ~02:30 IST: P9b: where the queried cell is named matters; naming it after the state anchors the stale value [Observed, pre-registered]
Amendment 17. benefit = stale(neutral) − stale(query_first) at a position; primary = benefit(before the state) −
benefit(after), text arm, `noncancel3`. **Passes in 3 of 4 models:** 32B +0.060 [+0.022, +0.098], InternVL +0.320
[+0.263, +0.377], Gemma +0.333 [+0.287, +0.380]; 7B +0.030 [−0.003, +0.062] (not shown; its text arm is at 0.93 stale
with the neutral preface, little room).
- **Image arm (secondary), all four:** before − after +0.212, +0.092, +0.317, +0.098 (`noncancel3`); `minimal` +0.027
  (n.s.), +0.162, +0.430, +0.147.
- **Anchoring:** naming the cell after the state *raises* stale answers in InternVL (text `minimal` −0.120; image
  −0.082 / −0.213), the 7B (image −0.285 / −0.365) and Gemma (text −0.063; image `minimal` −0.037).
- **Format residue:** named before the state, images gain less than text, except the 32B (+0.227).
- **Precedent:** Abhinandan et al. 2026 (static VQA): echoing the question around the image helps; our image-arm
  "before" condition is such an echo and gives at most small gains for state tracking (InternVL +0.010, 7B +0.032,
  Gemma +0.062, 32B +0.227).
- Figure: `fig_order`.

### ~02:30 IST: P10 photo-grid pilot: go/no-go rules, written before any pilot data [Plan]
`gridsim/objects.py`: Imagenette photos (10 classes, 9 per grid, seeded per grid) in the colour grid's exact tile geometry;
object codebook over the grid's 9 objects (chance 1/9); `experiments/phase2/p10_objects.py`. Pilot: practice grids
900–919 (never used before), behaviour stage (readback + minimal + noncancel3, arms A and L), all four models; knockout
smoke on InternVL and Gemma. **Go/no-go, per model:** (1) recognition: image-arm readback accuracy ≥ 0.85; (2) range:
image-arm `noncancel3` accuracy above 1/9 and below 0.90. A model failing (1) or (2) is left out of the registered photo
test; if two or more fail (1), the photo test is stopped and reported, not tuned. Registered test (if go): fresh grids
400–459, Amendment 18.

### ~01:50 IST: P9 ask-first; position follow-up registered (Amendment 17) [Observed, pre-registered + Decision]
**P9 (Amendment 16) primary passes in all four models:** naming the queried cell before the text state reduces stale
answers (neutral − query_first, `noncancel3`): 32B +0.303 [+0.263, +0.347], InternVL +0.442 [+0.398, +0.483], 7B +0.047
[+0.015, +0.077], Gemma +0.270 [+0.232, +0.310]; accuracy rises in all four.
- **Image arm (secondary) is mixed:** InternVL −0.082 and the 7B −0.285 (more stale answers; the 7B with one swap:
  0.44 → 0.80), Gemma null, the 32B +0.198 with one swap only.
- **Confound found:** the image comes first in every chat template, so in the image arm the cell was named *after* the
  state; in the text arm, before it. Amendment 17 (P9b) adds the other position in each arm.

**Gap review (decision):** a photo version of the task (Imagenette objects in the same cells) is planned behind a
recognition pilot on practice grids; a fifth model (Pixtral-12B) was considered and dropped (no new insight; Gemma
already replicates the core non-Qwen); latent-visual-reasoning checkpoints (LVR-7B, Monet-7B) rejected: their latent
mode needs custom decoding, and our silent scoring would not engage it; MET-Bench has no public data.

### ~01:20 IST: P8 repaint vs swap: stale answers are specific to traced (moved) updates [Observed, pre-registered]
Amendment 15; fresh grids 280–339; code mode; the same number of operation sentences (3), the same net change of the
queried cell. **Primary passes in all four models** (stale(3 swaps) − stale(3 repaints, one of the queried cell), L arm):

| Model | L: swaps → repaints (stale) | primary | A: swaps → repaints (stale) | repaint accuracy L / A |
|---|---|---|---|---|
| Qwen2.5-VL-32B | 0.52 → 0.02 | +0.500 [+0.455, +0.545] | 0.44 → 0.00 | 0.98 / 1.00 |
| InternVL3.5-8B | 0.83 → 0.06 | +0.763 [+0.722, +0.802] | 0.36 → 0.05 | 0.92 / 0.92 |
| Qwen2.5-VL-7B | 0.83 → 0.19 | +0.640 [+0.575, +0.702] | 0.56 → 0.02 | 0.79 / 0.97 |
| Gemma-3-27B | 0.42 → 0.06 | +0.358 [+0.313, +0.402] | 0.56 → 0.02 | 0.94 / 0.98 |

- When the new value is **stated** in the steps, models read it (accuracy 0.79–1.00); when it must be **traced** through a
  move, they fall back to the original colour. So the failure is not the number of operations, not ignoring the steps,
  and not the update itself; it is the address step (which original entry the queried cell now holds), the step the
  mechanism results locate late in the network.
- Same-cell repaints (3 repaints of the queried cell, `paint3_same`): accuracy 0.75–0.99; errors are mostly an earlier
  repaint (proactive interference, as in PI-LLM), largest in the 7B (0.15), not the original colour.
- Image vs labelled text under repaints: no difference in 3 models; the 7B image is better (−0.123).
- Figure: `fig_paint`.

### ~00:45 IST: Gemma P3e/P3f and transfer: the two-stage lookup holds outside the Qwen family [Observed, pre-registered]
**Gemma-3-27B, P3f (Amendment 13, primary passes in both arms):** without the swap steps the question answers with the
queried cell's original colour: stale 1.000 (text) / 0.842 (image), accuracy 0.000 / 0.022; stale(steps) −
stale(instruction) +0.723 [+0.699, +0.747] (text), +0.427 [+0.392, +0.464] (image). The steps are still needed until
ℓ ≥ 31 of 62 (text stale 1.00 when hidden from ℓ ≥ 16, 0.51 from ℓ ≥ 31).
- **Same relative timing in all three models:** the move information must reach the question until about half depth
  (InternVL 18/36, 7B 14/28, Gemma 31/62), later than the entries themselves (`fig_timing`, black vs green/red curves).

**Gemma P3e (Amendment 13):** text and image use the same heads: ρ = 0.90, top-16 overlap 11 (p 4e-22). Attention
balance predicts the answer in both arms (AUC 0.695 text, primary passes; 0.692 image). Head knockout: image top-64
remove 0.487 of 0.517 (nearly all; random −0.007); text top-16 remove 0.020 (primary: not shown) and top-64 only 0.077
of 0.453; Gemma's text lookup is spread over many more heads.

**Gemma transfer (Amendment 14, secondary):** text-chosen heads remove image stale answers as well as the image's own
heads at k = 16 (+0.257 vs +0.253; − random +0.333 [+0.277, +0.393]) and most of it at k = 64 (+0.390 vs +0.487);
image-chosen heads in the text arm +0.113 at k = 64 (own +0.077; − random +0.157 [+0.113, +0.207]); k = 16 null in
both directions for text, as for its own heads. **Causal cross-modal transfer now holds in two families (InternVL,
Gemma).**

**Figures:** `fig_timing` adds Gemma's steps curve; `fig_heads_gemma3` added; head figures re-laid out (legend below,
one tick per decade). `table_summary.tex` regenerated.

**Running:** P8 repaint vs swap (Amendment 15), then P9 ask-first (Amendment 16), four models each.

## Sat 3 Oct 2026

### ~23:30 IST: the lookup at head level, and where the move information comes in (Amendments 13–15) [Observed + Plan]
**Starting point (P3c secondary contrasts, free):** hiding the *correct* entry from the question drops accuracy to about
0 in every model and arm, while hiding it from the swap steps costs little; correct and stale values are fetched in the
same layers. So the answer is read at question time from the **original** state (text or image), at an address set by
the move information. Text-only precedent: Oh & Demberg 2026 (swaps applied as a remapping at answer retrieval), Tang et
al. 2026, Prakash et al. 2024 (value-fetcher heads); VLM binding by spatial index: Assouel et al. 2025.

**InternVL (registered):**
- **Shared lookup heads across modalities.** Per-head attention to the queried + source entries correlates ρ = 0.85
  between labelled text and image; 11 of the two top-16 sets are shared (chance 0.22, p ≈ 1e-19). **Causal transfer
  (Amendment 14, primary passes both ways):** hiding the queried entry in the 64 heads chosen on text removes image
  stale answers by +0.253 [+0.213, +0.290] (image's own heads +0.217; random −0.007); image-chosen heads in the text arm
  +0.283 (own +0.310; random −0.010).
- **Distributed but specific:** top-16 heads remove 0.15 of the 0.76 stale reduction (primary: not shown); top-64
  remove 0.31 (text) / 0.22 (image); random heads remove nothing at any k.
- **Attention balance predicts the answer:** AUC 0.64 [0.59, 0.69] in text (primary passes), but 0.37 in the image arm.
- **Without the swap steps (P3f):** stale 0.99 (text) / 0.88 (image); the move information is still needed after layer
  18 (stale 0.94 when hidden from ℓ ≥ 18), while the original entries are fetched by layer 18.

**Qwen2.5-VL-7B (registered):** without the steps stale 0.99, move information needed until ℓ ≥ 14 of 28; top-64 heads
(8%) remove 0.44 of 0.72 stale (> half; random nothing); attention-balance AUC 0.43 (not shown; this claim is dropped).

**Reading (inferred from the timing):** the question first fetches entries of the original state through heads shared
by text and image (layers ~¼–½), then the move information from the steps decides which entry wins (~½–¾); when it
fails, the queried cell's own entry wins.

**Running:** Gemma P3e/P3f and transfer; **P8 (Amendment 15)**: repaints vs swaps on fresh grids 280–339, four models.
**Figures:** `figures/` now has `fig_mechanism` (overview), `fig_heads_internvl35`, and `fig_timing` with the
move-information curve.

### ~22:30 IST: P5′ on the 7B and Gemma (Amendment 12) [Observed, pre-registered + exploratory]
`results/{qwen2.5-vl-7b,gemma3-27b-4bit}/p5b_cot_labelled.jsonl`, same 40 + 40 items as InternVL; silent = each model's
P1 answers. Labelled text, `noncancel3`, silent → written reasoning:

| Model | Accuracy | Stale answers | Primary: stale silent − stale CoT | Parsed |
|---|---|---|---|---|
| InternVL (reference) | 0.125 → 0.850 | 0.85 → 0.15 | +0.700 [+0.525, +0.850] | 1.00 |
| 7B | 0.000 → 0.400 | 0.85 → 0.35 | **+0.500 [+0.325, +0.650]** | 0.95 |
| Gemma | 0.400 → 0.575 | 0.43 → 0.23 | **+0.200 [+0.000, +0.400]: no reduction shown** | 1.00 |

Image arm: 7B +0.400 [+0.225, +0.575]; Gemma +0.175 [−0.025, +0.375]. With written reasoning Gemma gets *worse* on one
swap (labelled 0.962 → 0.625; stale 0.025 → 0.325).
- **Exploratory (`analysis/cot_written_grid.py`):** in 21 of Gemma's 22 stale written answers its own final written grid
  shows the correct value at the queried cell; it then answers with the cell's original value (e.g. it writes
  bottom-right = K, then "bottom-right is black, which has the code V"). InternVL 2 of 9, 7B 5 of 28.
- **Claim update:** "stale answers are specific to silent computation" holds for InternVL and the 7B, not for Gemma.
  Gemma shows the same override explicitly: retrieval of the original value at the answer step can beat a correct,
  written update.

### ~22:15 IST: external review checked claim by claim; Amendment 12 [Decision]
An external reviewer's assessment (≈7.5/10, "submit with disciplined claims") was checked against our data and sources.
- **Correct and adopted:** all cited literature exists as described (Tang et al. ICML 2026; MET-Bench ICML 2026;
  Kaduri et al. CVPR 2025; Reason Through the Latent!, Sep 2026; NoLiMa ICML 2025); our numbers were quoted correctly.
  Wording changes: "computed but overridden" is described as "information sufficient for the correct answer is present;
  a stale source-state route wins at the question" (no claim of a complete updated grid); "depth" → number of
  operations; the title drops "not modality" (working title: *From State Update to Stale Lookup: Diagnosing Silent
  State Tracking in Vision-Language Models*); pre-registration is described as internal (git, not an external registry).
- **Already satisfied:** the bootstrap is paired by grid (one shared set of resampling weights for every condition).
- **Not adopted:** "query-state addressability" as the paper's central explanation. Stale share among errors at
  3 swaps is highest for labelled text in only 3 of 8 model × mode cells (InternVL code; 7B code and colour); Gemma
  reverses it, and images are fetched stale through the question with no word key. Reported as a model-specific
  amplifier. The proposed alias test was rejected before data (Amendment 12) as answered by existing data and
  confounded; the inverse-query test was rejected as non-discriminating.
- **Missed by the review, now cited:** Oh & Demberg (2026), a causal "retrieval-conditioned rebinding" circuit in
  text LMs: the closest mechanistic precedent; our failure is that retrieval returning the original value.
- **Run (Amendment 12):** P5′ chain-of-thought on the 7B and Gemma (same items as InternVL), because the
  silent-only claim rested on one model. Primary: stale(silent) − stale(CoT), labelled arm, `noncancel3`.

### ~21:25 IST: P3c extension done: the question route delivers the stale answer in every model [Observed, pre-registered]
`results/{internvl3.5-8b,qwen2.5-vl-7b,gemma3-27b-4bit}/p3c_knockout[_colour].jsonl` (fresh grids 220–279). 3 swaps
(`noncancel3`), knockout from layer 0; accuracy / stale answers:

| Model, mode, arm | No knockout | Hidden from the question | Hidden from the swap steps | Hidden from all later tokens | Gate | Registered primary (all route) |
|---|---|---|---|---|---|---|
| InternVL, code, labelled | 0.068 / 0.803 | **0.352 / 0.023** | 0.062 / 0.782 | 0.328 / 0.002 | pass | computed but overridden |
| InternVL, colour, labelled | 0.285 / 0.285 | **0.408 / 0.000** | 0.220 / 0.362 | 0.370 / 0.000 | pass | computed but overridden |
| 7B, code, labelled | 0.053 / 0.823 | **0.177 / 0.070** | 0.040 / 0.838 | 0.178 / 0.013 | pass | computed but overridden |
| 7B, colour, labelled | 0.070 / 0.715 | **0.168 / 0.000** | 0.055 / 0.773 | 0.162 / 0.000 | pass | computed but overridden (U lower bound 0.132) |
| Gemma, code, labelled | 0.283 / 0.480 | **0.372 / 0.003** | 0.162 / 0.665 | 0.213 / 0.000 | pass | **not computed** (Δacc −0.083) |
| Gemma, code, image | 0.133 / 0.577 | **0.242 / 0.042** | 0.137 / 0.567 | 0.238 / 0.140 | pass | (secondary) computed but overridden |

- **Cross-model rule (Amendment 11):** "computed but overridden" with the question route carrying it in InternVL and
  the 7B, not in Gemma → **2 of 3 → reported as general**, with Gemma's exception stated.
- **Why Gemma's registered primary fails:** in Gemma, hiding the queried cell's own line from the **swap steps** lowers
  accuracy (0.283 → 0.162) and raises stale answers (0.48 → 0.67): its update computation reads that line. The
  all-route knockout therefore removes the stale value **and** disrupts the computation. The question-route knockout
  alone (secondary) gives the same pattern as the other models: stale 0.48 → 0.003, accuracy +0.105 [+0.072, +0.140]
  vs control, non-stale answers correct 0.373 (chance 1/8). Reading: the stale answer is delivered by the question in
  all three models; whether the update is computed without the queried cell's own line differs (InternVL and the 7B:
  yes; Gemma: no).
- **Gemma's image arm** matches InternVL: the question route carries the stale answer (0.577 → 0.042) and accuracy
  rises (0.133 → 0.242); the steps route does nothing.
- **Timing:** at half depth (Gemma layer 31 of 62) no route matters any more: the question fetches the old label in
  the first half of the network in every model (InternVL code: layers 9–18 of 36; 7B code: spread over 7–21 of 28).
  In colour mode the question-route knockout still works late (InternVL ℓ ≥ 27, 7B ℓ ≥ 21): when the answer is the
  colour word itself it is copied late; when it must be translated to a code it is fetched earlier.
- Gemma's fresh-grid H10c line (−0.097) matches its P1 result: Gemma's labelled text gives fewer stale answers than its
  image.

### ~18:55 IST: P3c extension registered (Amendment 11) and running [Decision]
InternVL's gate passed, which triggers the extension. Each run was checked against the P1 data and kept only if it can
change a claim: **Gemma-27B** code mode, L + A, layers {0, 31} (only non-Qwen model; stale at depth from both formats);
**7B** code mode, L only (its image arm is near chance: 0.23 at 1 swap, 0.05 at 3), prefill `Answer:`; **colour mode**,
L only, for the **7B** (stale 0.69) and **InternVL** (stale 0.29), to test that the override does not depend on the
codebook. Dropped: the 32B (cost), Gemma colour mode (stale 0.05). Cross-model rule fixed in advance: "general" if ≥ 2
of the 3 code-mode models give "computed but overridden" with the question route carrying it.

### ~18:40 IST: P7 shapes and P5′ chain-of-thought [Observed, pre-registered]
- **P7** (`results/{qwen2.5-vl-32b-4bit,internvl3.5-8b}/p7_shapes.jsonl`, nine black shapes, code mode): image − row
  list +0.288 [+0.258, +0.317] (32B), +0.093 [+0.062, +0.125] (InternVL); image − labelled −0.008 [−0.041, +0.023],
  −0.090 [−0.123, −0.060]. The registered "image beats both" holds only against row lists, exactly as with colours.
  Labelled-shape stale answers at 3 swaps: 32B 0.56, InternVL 0.67 (image 0.40, 0.39).
- **P5′** (`results/internvl3.5-8b/p5b_cot_labelled.jsonl`, 40 paired items per family): with written reasoning,
  labelled text at 3 swaps goes from 0.125 (silent) to 0.850, stale answers 0.85 → 0.15; image 0.300 → 0.575.
  **Primary** (silent [A − L]) − (CoT [A − L]) on `noncancel3`: **+0.450 [+0.250, +0.650]** → the labelled-text depth
  collapse is specific to silent computation.
- **P3b, InternVL:** updated colour decodable on stale answers for labelled text (0.207 vs shuffled 0.157), not for
  the image (0.133 vs 0.158) or row list (0.118 vs 0.155).

### ~18:15 IST: P3c attention knockout, InternVL: computed but overridden [Observed, pre-registered]
`results/internvl3.5-8b/p3c_knockout.jsonl` (fresh grids 220–279, code mode). 3 swaps (`noncancel3`), knockout from layer 0:

| Labelled text | Accuracy | Stale answers |
|---|---|---|
| no knockout | 0.068 | 0.803 |
| queried cell hidden from the swap steps | 0.062 | 0.782 |
| queried cell hidden from the question (+ codebook, prefill, answer) | **0.352** | **0.023** |
| queried cell hidden from everything after it | 0.328 | 0.002 |
| cell holding the correct colour hidden from everything (positive control) | 0.000 | 0.837 |

- **Gate** passes in both arms (L +0.306 [+0.282, +0.329]; A +0.280). **Primary** (L): acc(source) − acc(control)
  +0.218 [+0.180, +0.260]; share of non-stale answers that are correct 0.329 [0.287, 0.372] > 1/8 → **computed but
  overridden**. The question route carries it (+0.288; stale −0.798); the steps route does not (−0.002).
- **Timing:** hiding the line from the question from layer 0 / 9 / 18 / 27 gives accuracy 0.352 / 0.305 / 0.095 / 0.067:
  the question fetches the old label between layers 9 and 18 of 36.
- **Image arm** (secondary): same route, smaller (accuracy 0.225 → 0.323; stale 0.395 → 0.017 under the question
  knockout).
- **Replication (confirmatory):** capture(L) − capture(A) +0.408 [+0.365, +0.453]; labelled accuracy 0.068, upper 95%
  bound 0.085 < 1/9.
- Exploratory: on stale-answer items the correct colour is the model's next choice 0.355 of the time (chance 1/8).

### ~17:10 IST: P3a′ fails its positive control; P3c registered (Amendment 10) [Observed + Decision]
**P3a′, labelled-text arm** (`results/internvl3.5-8b/p3_line_mask.jsonl`, grids 160–219, code mode). Hiding ONE cell's
line from the answer position changes nothing, even for the line holding the correct colour:

| Mask at ℓ ≥ 0 | 1 swap: accuracy / capture | 3 swaps: accuracy / capture |
|---|---|---|
| none | 0.557 / 0.427 | 0.060 / 0.817 |
| source (queried cell's line) | 0.590 / 0.385 | 0.065 / 0.805 |
| target (correct colour's line) | 0.552 / 0.428 | 0.053 / 0.820 |
| control (untouched cell) | 0.550 / 0.430 | 0.058 / 0.818 |

The positive control fails, so per Amendment 8 **no mechanistic conclusion** is drawn. Cell information reaches the
answer through earlier tokens (most likely the question), as Zhang et al. (CVPR 2025) report for VQA.

**Validity checks behind the next step (all on existing data):**
- Capture is not a scoring artefact: median option mass is 0.95–1.00 in every model, condition and depth.
- Capture does not grow with how many times the answer tile moved (InternVL labelled, `noncancel3`+`5`: 0.86 / 0.88 /
  0.92 for 1 / 2 / 3 moves), unlike same-key proactive interference (Wang & Sun 2025, arXiv 2506.08184).
- The `noop3` rise in capture holds even when the real swap is the last step (not recency), but the no-op sentence
  ("Keep all the tiles exactly where they are.") may be read as cancelling the swap, so inert-step claims stay descriptive.

**P3b probes, 32B (CPU, in progress):** image arm, on stale answers the updated colour is decodable at 0.281 vs a
shuffled-label 97.5th percentile of 0.167 ("computed but not used"); row-list arm 0.152 vs 0.154 (not decodable).
Caveat: decodable is not the same as used; the probe could read the colour of a cell named in a swap.

**Decision:** the earlier Amendment 10 draft (separate replication, image + labelled redundancy, coordinate keys, no-op
wording control) was rejected before any data. **P3c attention knockout** was registered instead (PREREG Amendment 10,
commit 5bdeb30): hide one cell (source / target / control) from every later token, only the swap steps, or only the
question, at layers ≥ 0 / 9 / 18 / 27, on fresh grids 220–279. If removing the stale colour lets the correct one surface
(above 1/8 among the other answers), the model computes the update and the given label overrides it; if not, the
label is a fallback when the update fails. Its unmasked pass doubles as a confirmatory replication of the collapse.

### ~16:40 IST: Gemma-3-27B P1, the confirmatory test of H10 [Observed, pre-registered]
`results/gemma3-27b-4bit/p1_labelled.jsonl` (35,520 passes, prefill `Answer: **`, grids 160–219). Its data did not
exist when Amendments 5, 7 and 9 were pushed, so every test below is confirmatory for this model.

| Code mode | 1 swap | noop3 | chain2 | 3 swaps | 5 swaps |
|---|---|---|---|---|---|
| A image | 0.683 | 0.380 | 0.272 | 0.180 | 0.077 |
| B row list | 0.467 | 0.202 | 0.210 | 0.077 | 0.042 |
| L labelled | 0.950 | 0.657 | 0.491 | 0.332 | 0.143 |
| L2 labelled, shuffled | 0.980 | 0.802 | 0.501 | 0.435 | 0.175 |

Colour mode: A 0.757 / 0.252 / 0.153 and L 0.998 / 0.562 / 0.340 at 1 / 3 / 5 swaps.

| Test (registered rule) | Result | Verdict |
|---|---|---|
| P1a code: image − labelled | −0.209 [−0.243, −0.174] (image − row list +0.160) | indexing explains it |
| P1b colour: image − labelled | −0.276 [−0.304, −0.247] (image − row list −0.010) | indexing explains it |
| H10a code: change of (image − labelled), 3 swaps vs 1 | +0.115 [+0.070, +0.162] | holds |
| H10b colour: same | −0.068 [−0.113, −0.022] | fails (reversed) |
| H10c code: capture(labelled) − capture(image), 3 swaps | −0.130 [−0.172, −0.088] | fails (reversed) |

- **P1 replicates in a non-Qwen language model:** the image advantage over row lists (+0.160) becomes a large
  disadvantage against labelled lines. The artefact now holds in 4 of 4 models.
- **H10 is not general.** Only the absolute-difference test in code mode holds. Gemma's labelled text does not fall
  back to the original colour more than its image does (code capture at 3 swaps: labelled 0.44, image 0.57; colour:
  labelled 0.05, image 0.36).
- **Exploratory scale check (not registered; in `analysis/analyse_phase2.py`).** An absolute-difference interaction
  can come from the starting level alone: labelled text starts near ceiling, so it has more to lose. Measured as the
  share of above-chance accuracy (chance 1/9) kept from 1 to 3 swaps, R_A − R_L is: InternVL +0.444 [+0.328, +0.578]
  (code) and +0.243 (colour); 32B +0.013 [−0.048, +0.079] (code) and −0.006 (colour); Gemma −0.143 [−0.200, −0.080]
  (code) and −0.290 (colour). The 7B is too close to chance at 1 swap for this ratio to be stable.
- **Reading:** the image holding up better at depth than labelled text is a property of InternVL (and plausibly the 7B,
  through its labelled-text capture 0.40 → 0.87), not of VLMs in general. In the 32B the two formats lose the same share;
  in Gemma labelled text holds up better. The 32B's and Gemma's positive H10a mostly reflect the starting level.
- Capture at depth is common to every model in code mode for **both** formats (image 0.39–0.66 at 5 swaps). Only in
  InternVL and the 7B does labelled text capture far more than the image.

### ~15:10 IST: P1 on InternVL and the 7B; the depth crossover (H10, discovered) [Observed]
`results/{internvl3.5-8b,qwen2.5-vl-7b}/p1_labelled.jsonl` (35,520 passes each). Full tables: `results/phase2_report.txt`.

| | 32B | InternVL | 7B |
|---|---|---|---|
| P1a code: image − labelled | −0.072 [−0.100, −0.042] | +0.010 [−0.016, +0.036] | −0.057 [−0.082, −0.032] |
| P1b colour: image − labelled | −0.062 [−0.086, −0.036] | −0.188 [−0.220, −0.157] | −0.109 [−0.136, −0.085] |
| Registered verdict | indexing explains it | indexing explains it | indexing explains it |
| H10 code: change of (image − labelled) at 3 / 5 swaps vs 1 swap | +0.113 / +0.105 | +0.287 / +0.227 | +0.143 / +0.178 |
| H10 colour: same | +0.053 (n.s.) / +0.017 (n.s.) | +0.332 / +0.373 | +0.262 / +0.285 |
| Labelled-text source-colour answers, code, 1 / 3 / 5 swaps | 0.21 / 0.49 / 0.49 | 0.43 / 0.82 / 0.92 | 0.40 / 0.80 / 0.87 |

- **Indexing explains the image advantage in all three models.** Labelled text beats or equals the image.
- **The read-vs-update crossover holds in all three:** labelled text leads at 1 swap but loses ground as genuine silent
  updates accumulate; in InternVL and the 7B it falls below chance (code: InternVL 0.060 / 0.025; 7B 0.032 / 0.012 at
  3 / 5 swaps), with most answers being the original colour. The image degrades without this copying.
- Status: discovery for 32B and InternVL; registered before analysis (not before generation) for the 7B (Amendment 7);
  Gemma-27B is the clean pre-registered test (pilot running). Caveat: the 7B image is near chance at depth too.
- Shuffled labels (L2 − L): +0.048 (32B), −0.045 (InternVL), +0.049 (7B), code mode: model-specific.

### ~14:25 IST: P1 on the 32B (fresh grids 160–219): the image advantage is a text-indexing artefact [Observed, pre-registered]
`results/qwen2.5-vl-32b-4bit/p1_labelled.jsonl` (35,520 passes). Conditions A image, B row list, L labelled lines
(`middle-right: black`), L2 labelled lines in shuffled order. PREREG amendment 5 (pushed before the data).

| Code mode | 1 swap | noop3 | chain2 | 3 swaps | 5 swaps |
|---|---|---|---|---|---|
| A image | 0.632 | 0.330 | 0.419 | 0.207 | 0.135 |
| B row list | 0.307 | 0.100 | 0.224 | 0.108 | 0.108 |
| L labelled | **0.760** | 0.455 | 0.396 | 0.222 | 0.158 |
| L2 labelled, shuffled | **0.863** | 0.527 | 0.394 | 0.215 | 0.175 |

| Colour mode | 1 swap | noop3 | chain2 | 3 swaps | 5 swaps |
|---|---|---|---|---|---|
| A image | 0.867 | 0.583 | 0.518 | 0.365 | 0.233 |
| B row list | 0.760 | 0.358 | 0.451 | 0.277 | 0.208 |
| L labelled | **0.955** | **0.792** | 0.532 | 0.400 | 0.305 |
| L2 labelled, shuffled | **0.977** | **0.870** | 0.557 | 0.458 | 0.290 |

- **P1a (primary, code):** A − L **−0.072 [−0.100, −0.042]**; A − B +0.212 [+0.185, +0.238] → by the registered rule,
  **indexing explains the composition deficit**. Labelled text beats the image.
- **P1b (colour):** A − L **−0.062 [−0.086, −0.036]**; A − B +0.098 [+0.073, +0.123] → **indexing explains it**.
- **P1c:** L2 − L +0.048 (code), +0.040 (colour), both CIs > 0: shuffled line order *helps*.
- **P1d:** A − B replicates on fresh grids (colour +0.098, code +0.212).
- The inert-step effect (H6) is also a row-list failure: noop3 colour L 0.792 vs B 0.358.
- **Depth (original question) against the best text format:** image − L at 1 swap −0.088 (colour) / −0.128 (code);
  change at 3 swaps +0.053 (n.s.) / **+0.113 [+0.058, +0.168]**; at 5 swaps +0.017 (n.s.) / **+0.105 [+0.057, +0.155]**.
  The image gains ground with depth: **no visual depth tax against any text format**. Against the row list the gap
  shrinks at depth while both approach chance (floor compression).
- [Interpretation] At 32B, "images are tracked better than text" is a property of the row-list serialisation. The
  format of the text state (indexable by label vs by position) matters more than image vs text.

## Fri 2 Oct 2026

### ~22:25: H8 causal test, Qwen2.5-VL-7B (answer-position attention masking; PREREG Amendment 2) [Observed]
`results/qwen2.5-vl-7b/h8_mask.jsonl` (46,800 passes), `analyse_h8.py`. Masking verified first on the 3B (CPU): empty
mask bit-identical to no mask; only text-decoder layers ≥ ℓ touched; the state span decodes exactly to the row list.

- **Primary (text arm, ℓ = 14):** capture(control) − capture(state) **+0.262 [+0.232, +0.291]**; accuracy state − control
  −0.032 [−0.058, −0.005]. **The pre-registered guard is triggered** (state-mask accuracy 0.149 ≤ 0.15), so by the rule
  this is reported as *"the answer position's direct access to the state tokens is necessary for the answer (correct or
  captured)"*, **not** as capture-specific re-reading. [Post hoc note: the unmasked pooled accuracy is itself only 0.181,
  so the guard threshold was close to baseline; the wording follows the rule regardless.]
- **Layer sweep:** masking from layer ≥ 21 has the full effect; from ≥ 24 almost none. The answer position reads the
  state directly in **layers ~21–23 of 28**, in both modalities.
- **Text, minimal (1 swap):** state mask at ≥ 14 → accuracy 0.342 → 0.220, capture 0.302 → 0.132, other colours
  0.357 → 0.648. Text answers (right or captured) are late direct reads of state words.
- **Image arm (exploratory):** masking the 324 image tokens at ≥ 14 → minimal accuracy 0.587 → 0.332, but capture does
  **not** fall (0.257 → 0.298). [Interpretation] In text, the source-state answers ride on the late direct read; in images
  they do not. Dissociation; 7B only; colour mode only.
- Not yet tested where the headline effect lives (update + lookup, code mode, 32B / InternVL): AUDIT W3.

### ~22:05: CONFIRMATORY RESULTS, InternVL3.5-8B (non-Qwen family; grids 100–159) [Observed]
`results/internvl3.5-8b/swap_confirm.jsonl` (31,080 passes, 1,030 s). Passed the PREREG competence rule on the pilot
(text u = 1 accuracy 0.44 ≥ 0.40); prefill "Answer: \*\*" by rule (min mass 0.986 vs 0.516). One 448-px tile, 256 visual tokens.

| Colour accuracy | minimal | filler3 | noop3 | chain2 | noncancel3 | noncancel5 |
|---|---|---|---|---|---|---|
| A image | 0.363 | 0.393 | 0.325 | 0.268 | 0.220 | 0.148 |
| B text rows | 0.380 | 0.390 | 0.305 | 0.350 | 0.192 | 0.113 |
| G rendered rows | 0.432 | 0.440 | 0.368 | 0.281 | 0.208 | 0.155 |

- **No plain image advantage outside Qwen:** H1 A − B **+0.006 [−0.018, +0.030]**; readback-filtered +0.000 [−0.032, +0.031].
  H4 reverses (capture given error B − A −0.063 [−0.109, −0.018]: *image* errors are more often the source colour).
  H6 +0.037 [+0.000, +0.073] (borderline). H3 G − B +0.034 [+0.008, +0.060].
- **No depth tax here either:** gap(noncancel3) − gap(minimal) +0.045 [−0.005, +0.090]; gap(noncancel5) − gap(minimal)
  **+0.052 [+0.007, +0.097]** (if anything the image's standing *improves* with more genuine updates).
- **The codebook effect generalises:** code-mode A − B pooled **+0.157 [+0.132, +0.184]** (text 0.380 → 0.220 at 1 swap
  with the extra lookup; image 0.363 → 0.417). The capture-difference part does not (B − A +0.005, n.s.).

**Codebook effect, readback-filtered (drops items whose cells were misread at zero-operation readback in code mode),
A − B pooled minimal + noncancel3:** 32B **+0.216 [+0.188, +0.243]**; InternVL **+0.156 [+0.124, +0.190]**; 7B
+0.048 [+0.025, +0.071] (near floor). So the text deficit under an extra output lookup is not explained by a harder
zero-operation lookup.

**Cross-model summary [Interpretation]:**
| Finding | Qwen-7B | Qwen-32B | InternVL-8B |
|---|---|---|---|
| No depth tax (H5) | floor (n/a) | ✔ | ✔ |
| Extra lookup hurts text states more (codebook A − B) | ✔ (small) | ✔ large | ✔ large |
| Plain image > text (H1) | ✔ large | ✔ small | ✘ null |
| Inert steps amplify the gap (H6) | floor | ✔ large | borderline |
| Text errors more often the source colour (H4) | ✘ | ✔ fragile | ✘ reversed |

### ~21:55: Stale-operand errors on multi-hop items (exploratory, post hoc) [Observed]
`stale_operand.py` on the confirmatory files. For a query whose tile moved ≥ 2 times, a *stale-operand* answer is the
colour the partner cell had in the **given** state (the last swap applied to the source state instead of the updated one).
- **32B:** the dominant error on multi-hop items in every condition. On `chain2` 2-hop items, text answers it 65% (ASCII
  69%) vs image 42% and rendered rows 39%; text accuracy there is 0.110 vs image 0.353. Pooled over chain2/noncancel3/
  noncancel5: stale-operand rate B − A **+0.102 [+0.059, +0.143]**, B − G +0.115 [+0.081, +0.149].
- **7B:** the reverse (B − A −0.078 [−0.114, −0.044]); 7B errors are mostly full capture of the source colour.
- [Interpretation] At 32B, text-state failures on multi-step histories look like operands being read from the given
  state; this is a finer-grained form of source-state reading. Not pre-registered: report as exploratory only.

### ~21:50: CONFIRMATORY RESULTS, Qwen2.5-VL-32B and -7B (PREREG, fresh grids 100–159) [Observed]
Files: `results/{qwen2.5-vl-32b-4bit,qwen2.5-vl-7b}/swap_confirm.jsonl` (31,080 passes each; explog.jsonl). Prefill by
rule: 32B "Answer: \*\*", 7B "Answer:"; option mass ≥ 0.97 everywhere. Analysis: `analyse_swap.py` (60 grids, 4,000
cluster-bootstrap resamples). ✔ = supported by the pre-registered rule, ✘ = falsified, ~ = inconclusive.

Colour accuracy, 32B:

| | minimal | filler3 | noop3 | chain2 | noncancel3 | noncancel5 |
|---|---|---|---|---|---|---|
| A image | 0.832 | 0.800 | 0.612 | 0.506 | 0.333 | 0.217 |
| B text rows | 0.810 | 0.777 | 0.385 | 0.454 | 0.267 | 0.183 |
| H ASCII | 0.825 | 0.793 | 0.427 | 0.452 | 0.277 | 0.205 |
| E padded | 0.823 | 0.792 | 0.460 | 0.447 | 0.255 | 0.177 |
| G rendered rows | 0.767 | 0.715 | 0.407 | 0.460 | 0.335 | 0.230 |

Colour accuracy, 7B: A 0.590 / 0.600 / 0.183 / 0.254 / 0.095 / 0.085; B 0.335 / 0.277 / 0.130 / 0.147 / 0.077 / 0.067
(same column order).

| Hyp. | Contrast | 32B | 7B | Verdict |
|---|---|---|---|---|
| H1 | A − B, pooled minimal + noncancel3 | +0.044 [+0.016, +0.072] | +0.137 [+0.110, +0.163] | **✔** (small at 32B) |
| H2 | A − H / A − E (32B) | +0.032 [+0.002, +0.060] / +0.043 [+0.013, +0.073] | +0.157 / +0.123 (both CIs > 0) | **✔** (A − H barely) |
| H3 | G − B (32B) | +0.012 [−0.013, +0.037] | +0.063 [+0.032, +0.096] | **✘ at 32B** (the channel claim is dropped) |
| H4 | capture given error, B − A (32B) | +0.049 [+0.005, +0.090] | −0.032 [−0.075, +0.012] | **✔ at 32B, fragile** (readback filter: +0.046 [−0.001, +0.092]) |
| H5 | gap(noncancel3) − gap(minimal) | +0.045 [−0.007, +0.097]; noncancel5: +0.012 [−0.035, +0.058] | −0.237 (floor compression) | no growth: **depth tax falsified** |
| H6 | gap(noop3) − gap(minimal) (32B) | **+0.205 [+0.167, +0.245]** | −0.202 (floor) | **✔** |
| H7 | CoT on noncancel5, 40 paired items (32B) | CoT A 0.95 / B 1.00; silent on the same items A 0.20 / B 0.20 | n/a | **~ inconclusive** (CoT at ceiling; text ≥ image under CoT) |
| H9 | codebook: A − B pooled; capture given error B − A (32B) | **+0.212 [+0.186, +0.238]**; **+0.103 [+0.058, +0.148]** | +0.047 [+0.029, +0.063]; −0.033 (n.s.) | **✔** (pilot-derived) |

- **Readback-filtered sensitivity (M4):** H1, H2 and H6 unchanged at both scales; H4 at 32B loses significance (above).
- **Where the 32B advantage lives:** ≈ 0 at 1 swap vs every token condition; +0.15 to +0.23 under inert steps (noop3);
  +0.05 to +0.08 on chain2 / noncancel3; +0.01 to +0.04 at noncancel5 (both near floor). At 7B it is at 1 swap (+0.23 to +0.29).
- **Codebook (32B):** text at 1 swap drops 0.810 → 0.298 with an extra lookup (image 0.832 → 0.635); text answers the
  code of the original colour 54–79% of the time.
- H7 note: the first parse of the CoT outputs scored text at 0.475 because of a parser bug ("### Answer:\n\*\*Answer: blue\*\*");
  fixed in `swap_cot_confirm.py` and re-parsed from the saved generations (all 80 parse).

### ~20:05: 7B pilot with all controls, and codebook mode under format-robust scoring [Observed]
Files: `results/qwen2.5-vl-7b/swap_pilot{,_boldprefix}.jsonl`, `results/qwen2.5-vl-32b-4bit/swap_pilot_boldprefix.jsonl`
(code mode). Pilot grids 0–19.

**7B format check:** "Answer:" min option mass 0.989 (vs 0.975 for "Answer: \*\*"), so the 7B keeps "Answer:"; both
prefills give the same picture. 7B colour accuracy ("Answer:"):

| | minimal | filler3 | noop3 | chain2 | noncancel3 |
|---|---|---|---|---|---|
| A image | 0.555 | 0.615 | 0.185 | 0.247 | 0.130 |
| B text rows | 0.325 | 0.265 | 0.140 | 0.157 | 0.085 |
| H ASCII | 0.245 | 0.190 | 0.100 | 0.120 | 0.100 |
| E padded | 0.350 | 0.420 | 0.180 | 0.267 | 0.090 |
| G rendered rows | 0.370 | 0.445 | 0.205 | 0.213 | 0.150 |

- 7B PREREG contrasts (pilot): H1 +0.138 [+0.108, +0.167]; H2a A − H +0.170 [+0.122, +0.218]; H2b A − E +0.123
  [+0.092, +0.155]; H3 G − B +0.055 [+0.007, +0.100]; H4 −0.023 (n.s.); H5 −0.185 and H6 −0.185 (floor compression).
- **At 7B the image advantage is at 1 swap and survives layout and length controls; at 32B it is at multi-step histories.**
  [Interpretation, untested] The advantage sits where the task is at the edge of the model's competence.

**Codebook mode (32B, "Answer: \*\*"):** option mass is now 0.97–0.998 (was ~0.06), so the earlier codebook caveat is gone.

| | minimal | filler3 | noop3 | chain2 | noncancel3 |
|---|---|---|---|---|---|
| A image | 0.645 | 0.585 | 0.335 | 0.350 | 0.195 |
| B text rows | 0.310 | 0.205 | 0.085 | 0.203 | 0.090 |
| capture, A / B | 0.22 / 0.55 | 0.29 / 0.67 | 0.51 / 0.80 | 0.20 / 0.40 | 0.42 / 0.55 |

- A − B pooled **+0.220 [+0.158, +0.283]**; capture given error B − A **+0.137 [+0.046, +0.224]**. An extra output lookup hurts
  text states far more than image states (text 0.770 → 0.310 at 1 swap; image 0.835 → 0.645), and text errors are mostly
  the code of the *original* colour. Registered as **H9** (PREREG Amendment 3, pilot-derived) before the confirmatory codebook data.
- 7B codebook mode is at floor for both modalities (0.165 / 0.085).

### ~19:45: M1 format check on the 32B: format compliance was depressing text accuracy [Observed]
`results/qwen2.5-vl-32b-4bit/swap_pilot_boldprefix.jsonl` (pilot grids 0–19, same items as `swap_pilot.jsonl`), prefill
"Answer: \*\*". Option mass is now 0.994–0.998 in **every** condition (was 0.06–0.44). Predictions agree with the old
prefill on only 83–89% of items. Analysis: `analyse_swap.py` (95% cluster bootstrap, 4,000 resamples).

| Accuracy | minimal | filler3 | noop3 | chain2 | noncancel3 |
|---|---|---|---|---|---|
| A image | 0.835 | 0.785 | 0.590 | 0.493 | 0.385 |
| B text rows | 0.770 | 0.745 | 0.385 | 0.390 | 0.315 |
| H ASCII | 0.835 | 0.805 | 0.380 | 0.437 | 0.310 |
| E padded | 0.860 | 0.795 | 0.430 | 0.417 | 0.285 |
| G rendered rows | 0.740 | 0.680 | 0.410 | 0.417 | 0.350 |

| PREREG contrast (pilot) | Old prefill "Answer:" | **Format-robust "Answer: \*\*"** |
|---|---|---|
| H1 A − B, pooled minimal + noncancel3 | +0.115 [+0.073, +0.160] | **+0.068 [+0.022, +0.117]** |
| H2a A − H | +0.095 [+0.055, +0.140] | +0.037 [−0.015, +0.093] |
| H2b A − E | +0.075 [+0.035, +0.120] | +0.037 [−0.005, +0.085] |
| H3 G − B | +0.055 [+0.015, +0.093] | **+0.003 [−0.037, +0.040]** |
| H4 capture given error, B − A | +0.093 [−0.036, +0.211] | +0.067 [−0.015, +0.152] |
| H5 gap(noncancel3) − gap(minimal) | +0.010 [−0.100, +0.130] | +0.005 [−0.090, +0.105] |
| H6 gap(noop3) − gap(minimal) | +0.160 [+0.095, +0.225] | **+0.140 [+0.060, +0.210]** |

- **The M1 kill rule is not triggered** (the A − B gap does not disappear), but the old prefill **inflated it about 2×**.
- **At 1 swap the image advantage is gone** once format is fixed: A − H = 0.000 [−0.050, +0.050], A − E = −0.025 [−0.070, +0.020].
  The image advantage that survives is on **multi-step histories**: noop3 (+0.16 to +0.21 vs every token condition), chain2
  (+0.06 to +0.10), noncancel3 (+0.07 to +0.10).
- **The "channel" claim (H3) is not supported in the pilot:** rendered rows ≈ text rows.
- **Inert-step amplification (H6) is the most robust effect** in the pilot.
- **Readback errors are all at one cell** (middle-left, q = 3) and only in the row-list formats (B 7/20 grids, G 13/20);
  the grid image and ASCII have none. With the paired readback filter (M4): H1 +0.057 [+0.003, +0.114]; H6 +0.190 [+0.098, +0.278].
- [Interpretation] Expect H2 and H3 to fail in the confirmatory run, and H1 to be small. The confirmatory run decides; no
  hypothesis was changed (see PREREG Amendment 1).

### ~19:20: Rethink validation: channel controls + CoT on 32B swaps [Observed]
- `swap_pilot.py` (32B, 20 grids; conditions A/B/H/G/E colour + A/B codebook) and `swap_cot.py` (CoT, 30 per cell).
- On 3 genuine swaps, image beats every token condition by ≈0.12 (CIs exclude 0), while text rendered as pixels matches the image
  (+0.020 [−0.040, +0.075]). ASCII layout ≈ text rows. Padding closes only the 1-swap gap.
- Codebook: text at chance (0.110) with 70–87% capture; image 0.620 (weak answer mass, ~6%).
- CoT: both modalities 0.93–1.00, gap ≈ 0 (after fixing a parser bug on "Answer: Answer: X").
- Full analysis and options: [RETHINK.md](reviews/RETHINK.md).

### ~18:45: Qwen2.5-VL-7B re-run with the "Answer:" prefill (protocol parity) [Observed]
- **Rotation/flip task (E0p):** unchanged from E0. Image 0.011–0.062, text 0.132–0.139 (chance 0.111); readback 0.983 / 1.000;
  forced-choice mass now 0.98 in both modalities. The 7B's failure is not a formatting artefact.
- **Swap task:** `results/qwen2.5-vl-7b/diag_swap_v2_prefix.jsonl`

| Family | Image | Text | Capture img / txt |
|---|---|---|---|
| minimal (1 swap) | 0.560 | 0.335 | 0.23 / 0.32 |
| filler3 | 0.620 | 0.260 | 0.21 / 0.41 |
| pause3 | 0.240 | 0.215 | 0.58 / 0.53 |
| noop3 | 0.185 | 0.155 | 0.66 / 0.55 |
| chain2 (2 swaps) | 0.270 | 0.170 | 0.34 / 0.38 |
| noncancel3 (3 swaps) | 0.135 | 0.105 | 0.40 / 0.37 |

- **Image > text on swaps replicates at 7B** (as at 32B). At 7B, numbered inert steps hurt both modalities; at 32B only text is hurt.

### Summary at the Gate 1 re-check (2 Oct ~18:45) [Interpretation]
- The **rotation/flip task is infeasible silently** at 7B, 8B and 32B (u ≥ 3 at floor everywhere).
- The **swap task on the 32B** gives dynamic range (u = 1 → 3: image 0.84 → 0.39; text 0.72 → 0.24).
- The **visual-depth-tax hypothesis is not supported on this platform:** images are tracked *better* than text at both scales,
  and the gap does not grow with genuine updates.
- The **robust observed pattern** is an image advantage plus text-specific capture under inert steps. Candidate reframe
  (hypothesis): textual states invite lexical copying of the original token, while perceptual states do not.

### ~18:33: Swap diagnostic v2, Qwen2.5-VL-32B (4-bit, "Answer:" prefill) [Observed]
`results/qwen2.5-vl-32b-4bit/diag_swap_v2_prefix.jsonl` (chance 0.111):

| Family | Image | Text | D = text − image | Capture img / txt |
|---|---|---|---|---|
| minimal (1 swap) | **0.835** | 0.720 | −0.115 | 0.08 / 0.21 |
| filler3 (1 swap + non-step filler) | 0.800 | 0.695 | −0.105 | 0.11 / 0.20 |
| pause3 (1 swap + "Do nothing in this step." ×2) | 0.810 | 0.620 | −0.190 | 0.09 / 0.25 |
| noop3 (1 swap + original NOOP ×2) | 0.585 | 0.305 | −0.280 | 0.26 / **0.57** |
| chain2 (2 swaps) | 0.507 | 0.383 | −0.124 | 0.09 / 0.14 |
| noncancel3 (3 swaps) | 0.385 | 0.240 | −0.145 | 0.20 / 0.32 |

By hops (swaps that moved the answer tile): 1 hop image 0.699 / text 0.537; 2 hops 0.276 / 0.149.

- **First setting with dynamic range:** accuracy falls from ~0.8 (1 swap) to ~0.5 (2) to ~0.4 (3) for images.
- **The sign is the opposite of the visual-depth-tax hypothesis:** image > text at every level, by 0.10–0.15 for genuine
  updates. With the endpoint fixed, the gap does **not** grow with genuine updates (D(noncancel3) − D(minimal) = −0.03).
- **Text is far more vulnerable to inert steps**, and the failure is capture (text capture 0.57 at noop3 vs image 0.26).
  Hypothesis (untested): in text, the original colour word sits at the queried cell's position and can be copied, so
  inert steps trigger lexical copying. The shared-codebook answer mode and the ASCII/rendered-text controls can test this.

### ~18:25: E0p, Qwen2.5-VL-32B (4-bit) rotation/flip task [Observed]
`results/qwen2.5-vl-32b-4bit/E0p/results.jsonl`; 8,360 passes, 818 s, 10.2 items/s, 23.7 GB peak. "Answer:" prefill.

| Family | Image | Text | Capture img / txt |
|---|---|---|---|
| minimal (u = 1) | 0.299 | 0.329 | 0.03 / 0.12 |
| noop3 (u = 1) | 0.244 | 0.224 | 0.14 / 0.28 |
| noncancel3 (u = 3) | 0.132 | 0.157 | 0.06 / 0.06 |
| noop5 (u = 1) | 0.203 | 0.178 | 0.22 / 0.40 |
| noncancel5 (u = 5) | 0.136 | 0.150 | 0.05 / 0.06 |

- Readback: image 1.000, text 0.989. The 32B is above chance on a single operation (FLR 0.575 and R180 0.469 from images),
  but u ≥ 3 is near chance (0.13–0.16) for **both** modalities. **Gate 1 still fails** (image u = 1 needs ≥ 0.43; text u = 5 needs ≥ 0.26).
- Length-matched ΔD₃ = +0.046 [+0.003, +0.087]; ΔD₅ = +0.039 [−0.004, +0.081]. This is **not** evidence for a visual depth tax:
  it comes from *text* being hurt more by inert NOOP steps (text capture rises to 0.40 at noop5), while noncancel accuracy is at floor for both modalities.
- Format: after the prefill, only 0.44 (image) and 0.10 (text) of next-token mass falls on colour words. The model prefers " **"
  (markdown bold). A re-score check with an "Answer: **" prefill is pending.

### ~18:10: Swap diagnostic v2, Qwen2.5-VL-7B [Observed]
User decision (~18:05): run bigger-model + fixed-swap diagnostics tonight; Gate 1 re-check Sat 09:00.
`diag_swap.py` v2, results in `results/qwen2.5-vl-7b/diag_swap_v2.jsonl` (chance 0.111):

| Family | Image | Text | Capture img / txt |
|---|---|---|---|
| minimal (1 swap) | 0.485 | 0.390 | 0.31 / 0.35 |
| filler3 (1 swap + 2 non-step filler sentences) | **0.565** | 0.295 | 0.25 / 0.46 |
| pause3 (1 swap + 2 × "Do nothing in this step.") | 0.260 | 0.195 | 0.61 / 0.50 |
| noop3 (1 swap + 2 × original NOOP wording) | 0.155 | 0.160 | 0.68 / 0.48 |
| chain2 (2 swaps sharing a cell) | 0.277 | 0.173 | 0.37 / 0.36 |
| noncancel3 (3 swaps) | 0.080 | 0.110 | 0.44 / 0.32 |

- **Numbered inert steps hurt and raise capture, especially for images.** Non-step filler does not hurt images.
  So the length-matched control has to use non-step filler, or the inert-step effect becomes its own variable.
- **Image > text** at every above-chance level of the swap task: the *opposite* sign from the visual-depth-tax hypothesis.
- The usable range is u = 1 (≈0.4–0.5), u = 2 (≈0.2–0.3); u = 3 is at chance.

### ~18:00: Swap-operation diagnostic, Qwen2.5-VL-7B [Observed]
`diag_swap.py`, 20 grids × 5 net swaps × 5 families × the 2 moved cells; colour answers; chance 0.111.
Results in `results/qwen2.5-vl-7b/diag_swap.jsonl`.

| | minimal (1 swap) | noop3 | noncancel3 | noop5 | noncancel5 |
|---|---|---|---|---|---|
| Image (A) | **0.500** | 0.175 | 0.150 | 0.165 | 0.065 |
| Text (B) | **0.395** | 0.155 | 0.085 | 0.175 | 0.090 |
| Capture share, image | 0.31 | 0.66 | 0.46 | 0.66 | 0.50 |
| Capture share, text | 0.35 | 0.48 | 0.30 | 0.46 | 0.34 |

- A single swap is solved well above chance silently, and **image > text** at u = 1.
- Adding inert NOOP clauses ("Keep all the tiles exactly where they are.") collapses accuracy to ~0.16 **regardless of the
  swap's position** (0.10–0.25 at every position from the end) and doubles capture for images. Either the NOOP wording is
  read as "restore", or any extra clause pushes the model back to the given state. This is untested.
- Three or more genuine swaps are at chance.

### ~17:55: Gate 1 FAILED; pivot diagnostic (tile swaps) started
Gate 1 required readback ≥95%, image single-update accuracy ≥ chance + 30 pts, and text u = 5 accuracy ≥ chance + 15 pts.
It fails on the second and third criteria for every variant tried (the plan's fallback ladder):

| Variant | Text, u = 1 | Image, u = 1 | Chance |
|---|---|---|---|
| Qwen2.5-VL-7B, 3×3, colour answer | 0.146 | 0.061 | 0.111 |
| Qwen2.5-VL-7B, 2×2, colour answer (`E0b_2x2`) | 0.228 | 0.108 | 0.250 |
| Qwen3-VL-8B, 3×3, colour answer | 0.099 | 0.097 | 0.111 |
| Rotation-only nets (subset of the 7B 3×3 data) | R90 0.150 / R270 0.069 / R180 0.150 | 0.044 / 0.025 / 0.100 | 0.111 |

Next step under test: replace D4 operations with **tile swaps** ("Swap the tiles in the top-left and bottom-right
cells"), keeping the endpoint-fixed, length-matched, image-vs-text design (`diag_swap.py`).

### ~17:50: Qwen3-VL-8B support and E0 [Observed]
- Harness extended: 576-px images (32 px per token → 324 visual tokens, verified). The vision cache includes the DeepStack
  features (cached = uncached exactly).
- E0 (A, B × 5 families, colour mode, 20 grids): readback A 0.939 / B 0.994; task accuracy 0.06–0.16 everywhere,
  i.e. at chance. Text forced-choice mass is only 0.197 (the model wants to reason first).

### ~17:30: E0 results, Qwen2.5-VL-7B [Observed]
Files: `results/qwen2.5-vl-7b/E0/results.jsonl`; compute log in `explog.jsonl` (25,080 passes, 819 s, 30.6 items/s, 22.3 GB peak).

- **Readback (no operations):** colour mode A 0.983 / B 1.000 / D 1.000; code mode A 0.911 / B 0.872 / D 0.872.
- **Task accuracy (non-fixed cells, chance 0.111), colour mode:** text B 0.136–0.151 for every family; image A
  0.012–0.061. Code mode is lower still (A 0.006–0.032; B 0.075–0.128).
- **Capture dominates:** the share of answers equal to the *original* colour at the queried cell is 0.53–0.83 for
  image and 0.24–0.49 for text. The model largely does not apply the operations, and capture is stronger for images.
- **Code mode with text input is ill-posed:** only 0.063 of the next-token probability falls on the codes, because
  the model wants to start with "To"/"Let" (it tries to reason). The image and blank-image conditions put 0.88–0.97
  of the mass on the codes.
- Length-matched ΔD (reported only for completeness; the task is at floor, so this is not interpretable):
  colour mode B−A ΔD₅ = −0.036 [−0.054, −0.017]; code mode B−A ΔD₅ = +0.026 [−0.003, +0.054].
- **Chain-of-thought check** (`diag_cot.py`, 40 items per cell, diagnostic only): with step-by-step reasoning,
  single-operation text accuracy is 12/40, and rotations are correct 2/28 vs flips 10/15. The traces show wrong
  rotation rules and invented extra steps. **Qwen2.5-VL-7B does not reliably know how to rotate a 3×3 grid even
  explicitly**, so silent D4 tracking is outside its competence.

### ~17:15: E0 launched
- `run.py --exp E0 --grids 0-19`: conditions A/B/D × families minimal/noop3/noncancel3/noop5/noncancel5 ×
  answer modes colour/code × 5 nets × 8 outer-cell queries, plus readback of all 9 cells. **25,080 forward passes.**
- Throughput ~24–27 items/s on average (images ~22/s, text ~55/s).

### ~17:00: Harness verified [Observed]
- `check_harness.py`: 324 visual tokens per grid image (81 for the low-token grid). Batched vs single
  scoring differs by ≤0.02 in probability (bf16). Greedy generation matches the forced choice 48/48.
  `noop5` and `noncancel5` chat inputs have identical token counts.
- The per-image vision-feature cache gives bit-identical outputs and ~3.5× higher image throughput.

### ~16:50: Design decisions (CP2) [Decision]
Adopted from the plan review and an independent external review:
1. **Length-matched primary contrast:** `noopK` vs `noncancelK` (K = 3, 5). The six operation sentences were
   rewritten to be exactly 11 tokens each, so the paired prompts are identical in length.
2. **Shared output codebook** answer mode in both modalities, against the copy-vs-perceive confound
   (this replaces a symbol-key text-only control, which would have added a lookup only on the text side).
3. **Primary statistic:** ΔD = D(noncancelK) − D(noopK), with 95% cluster-bootstrap CIs. Mixed / GEE models
   are secondary.
4. **Corrupted-text baseline** planned. The analytic readout null is kept as a formal check only.
5. Channel/layout conditions (G, H) are robustness controls, not a novelty claim. 3B vs 7B is correlational only.
6. **Scope cut:** no interchange patching, no cascade-equivalence claim, no LVR-checkpoint audit. One causal
   test (back-patching = same-model extra depth). One second model (Qwen3-VL-8B).
7. Hardware correction: the GPU is an A100 **40 GB** (`a2-highgpu-1g`), not 80 GB. Models run one at a time.

### ~16:45: Project started from scratch
- Previous planning folder discarded at the user's request. All code was written fresh in this repository.

## 5 Oct ~00:05 IST: P12 (amendment 22) running; interim look recorded
- Registration 22f129b and analysis code 52c1a78 were pushed before any P12 data.
- A wait condition matched a smoke-test line, so the analysis was run once on an incomplete file (InternVL, code
  answers, labelled text, 304 of 600 groups). Nothing in the design, the decision rules or the analysis has changed
  since; the only later edit is a descriptive line (source accuracy) that ignored the source rows.

## 5 Oct ~01:45 IST: P12 status and overnight queue (handoff)
**Investigation (4–5 Oct):** literature re-audit (docs/INVESTIGATION.md, _claims.md, _experiments.md). Closest work:
Oh & Demberg 2026 (text, one swap: original bindings kept, swap applied at retrieval) — the paper now cites it as the
starting point and claims what it lacks: images, multi-swap failures, what the update is, why stale.
**P12 (amendment 22, fresh grids 340–399), registered decisions so far:**
- InternVL: H12a address passes in all 4 arms (code text/image, colour text/image); H12b own-cell → stale passes in all
  4; H12c rescue passes in all 4; H12d cross-format passes in 3 of 4 (fails text→image with codes); H12e (colour words:
  address before colour) passes in both arms.
- 7B: code text: H12a/b/c pass, H12d fails. Code image (1-swap accuracy 0.22): H12a FAILS (the source's colour
  transfers, +0.18 vs address −0.10 at 0.8 depth; correct sources only, exploratory: address leads), H12b and H12c pass.
  Colour text: all pass (address +0.85 at 0.8 depth, then colour +0.74 at 0.9; H12d +0.50; H12e passes).
- Registered "address shared across formats" (codes, both directions in ≥2 models) fails.
**Queue (runner in tmux `runner`; jobs/STOP present so it exits when empty):** 96 7B (colour image arm) → 97 Gemma
(code, text+image, ~3.5 h) → 98 report (all analyses → results/phase2_report.txt, results/p12_summary.json,
logs/p12_decisions.txt, figures/fig_p12_*.pdf, figures/table_p12.tex) → 99 32B labelled text (amendment 23) → 99_zz
report again. Expected end ≈ 06:50 IST. Nothing is committed automatically: after the queue, commit results/*/p12_address.jsonl,
results/phase2_report.txt, results/p12_summary.json, figures; copy figures/fig_p12_*.pdf and table_p12.tex into paper/.
**Paper:** restructured (main.tex): §4 stale first, format second; §5 knockouts → address (P12) → default address;
heads/timing/photo figures moved to the supplement; Gemma numbers marked with \gem{} (red) — fill from
logs/p12_decisions.txt and remove the \gem macro; then add P12 checks to paper/verify_paper.py (helpers p12, p12_best exist).

## 5 Oct ~05:05 IST: overnight queue finished
- P12 complete in four models (InternVL, 7B, Gemma: 10 arms; 32B: labelled text, amendment 23). Registered outcomes:
  address (H12a) holds in the labelled-text arm of all four models and in InternVL's image arm; fails in the 7B and Gemma
  image arms (the source's colour also transfers). Own-cell → stale (H12b) and rescue (H12c) hold in all eleven arms.
  Cross-format with codes: image→text in InternVL, Gemma, 32B; text→image in Gemma only (registered claim fails); with
  colour words both ways in InternVL and the 7B. Address before colour (H12e) in all four colour-word arms.
- Paper updated throughout (no placeholders left); main text ends on page 8; verifier 272/272; results, report,
  figures and tables committed. GPU idle, runner stopped.
- Morning to-do: read §5.2–5.3 and Figure 1(b); the P12 table is dense at column width (consider moving it to full
  width or the supplement if space is needed); co-author read before the freeze.

## 6 Oct ~01:15 IST: clean-room sprint closed; P13 in four models; paper updated
- Clean-room sprint (docs/CLEANROOM.md): best new idea was "visible-state fallback, causally, across transformations";
  run as P13 (Amendment 24, fresh grids 460–519) and extended to the 32B with a stricter computed-address test H13f
  (Amendment 25, committed before its data). Decision: CURRENT PAPER, extended by P13 (go/no-go A).
- P13 registered outcomes: H13a–d hold in the labelled-text arm of all four models (and every image arm); H13e/H13f hold
  in InternVL, Gemma and the 32B, fail in the 7B (not general). Images: the read-out knockout is only partial in the 7B
  and 32B. Colour-word answers: Gemma (text) and the 32B mostly do not fall back (stale 0.07–0.17). Inverse task: negative
  pilot, not run. Interchange: not run (too few correct sources).
- Paper: §5.4 + Table 3 (full width, page 8), abstract and intro sentences, related-work paragraph (Wang et al.
  2606.07641; MindEdit-Bench 2607.00491, both checked on arXiv), limitations; small wording cuts to keep the body on
  page 8 (P9c percentages now only in the supplement). Supplement: P13 paragraph, per-operation table, registration rows
  24–25, dropped-experiment notes; fixed a pre-existing \cref error in the supplement build. Verifier 311/311.
- GPU idle, runner stopped (jobs/STOP present).

## 6 Oct ~05:15 IST: novelty breakthrough sprint (P14) closed
- Amendment 26 (P14): source-cell task vs colour task on the same items, stated correct/wrong source, readback, knockouts
  under the stated source, code-list position; fresh grids 520–579; four models. Integrity note: three generated jobs
  had a corrupted prefill (shell glob); rerun unchanged; bad outputs kept unused. Independent validator: all rows
  re-scored from rebuilt answers, ALL CHECKS PASS; paper verifier 311/311.
- Outcome (docs/NOVELTY_SPRINT.md, final memo): where > what only slightly in text (+0.06 to +0.14); identity default in
  source answers (3 of 4); stated source helps everywhere, much less with images (3 of 4); queried patches compete under
  the stated source (3 of 4); interface timing inconsistent; back-patching not run (gate). Verdict: NO NOVELTY INCREASE —
  KEEP CURRENT PAPER (optional supplement paragraph proposed, not applied).
