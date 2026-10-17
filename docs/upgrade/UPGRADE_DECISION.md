# Upgrade decision (11 Oct 2026)

Inputs: the 11 Oct research upgrade plan (`docs/*RESEARCH_UPGRADE_PLAN_2026_10_11.md`), `docs/RESEARCH_UPGRADE_EXPERIMENTS_2026_10_11.md`,
`docs/RESEARCH_UPGRADE_SCORECARD_2026_10_11.md`, the 11 Oct post-implementation review, PREREG amendments 30–32, the review's
independent audit (`docs/reviews/validation_2026_10_11/`), and my own memo `docs/upgrade/DIRECTIONS_MEMO_2026_10_11.md`
(written before re-reading the old brainstorming files).
Starting state: HEAD `6640eaf`; dirty files present at start, left untouched: `figures/table_p15.tex`, `paper/main.bbl`,
`results/gemma3-27b-4bit/esc_featnovel_pilot.jsonl` (modified), plus untracked review documents and smoke files.
GPU: A100 40 GB, idle and working at 14:28 IST (the review session could not reach the driver; now verified). Disk: 24 GB free.
Runner: stopped; `jobs/STOP` (created 4 Oct) makes the runner exit when its queue is empty. It is a stop marker, not a lock.
No competing runner or tmux session exists.

## 1. Portfolio

| Plan label | Study ID | Decision | Why |
|---|---|---|---|
| E2 scene transfer of the frozen P19 interchange | **P23** | **Main bet** | The only mechanism-level generalization test available this week. In grids, the cell name, location and label coincide. Tagged CLEVR pairs with different layouts can separate a tag-resolved reference from a location or content copy (§2). |
| E1 one-response two-field interface | **P22** | **Run** | It resolves the review's first must-fix ambiguity. The added decomposition G = Δ2 + Δ1 and the forced-first-field test discriminate better than the plan's instruction contrast, which is kept as a secondary estimand (§3). |
| E3 feature-separated querying with external assembly | — | **Dropped as a separate study** | Low novelty: decomposition and external execution predate us (VISPROG, ViperGPT), and Wang et al. 2026 ("Seeing and Solving Are Not Enough", arXiv 2609.33694) already report composition failures that "state realization" repairs. P22 already measures the cheap one-call alternative (two fields in one response) against two calls, with token counts. A practical claim, if any, comes from P22 and is labelled as an interface finding, not a method. |
| D3 composed histories / held-out program length | — | Deferred to the next paper | P20b development (silent 3-step joint accuracy 0.12–0.15) predicts mostly stale answers, which would add a length boundary rather than a new mechanism. |
| Tag-permutation (reference-frame) test | part of P23 | Run in development; admitted to confirmation only if the swapped-overlay readback gate passes and the base positive control works | Costs about +25% of P23 compute. It is the only arm with a prediction that no copying account makes (the answer follows the tag to another object). |

## 2. P23 design (E2)

Data: `tools/p23_select.py` (frozen 11 Oct, before any model output on these scenes; metadata only). It excludes all
270 P21-selected scenes and all 189 images fetched for P21. Scenes are ordered by hash; usable scenes have ≥ 5
labellable objects and roles (q, b, c, d, e) with q, b, c of three colours and three shapes. Partition first (48
development scenes, 320 confirmation scenes, 80 reserve), then pair within each partition. Each pair satisfies, in both
directions: the six q/b/c colours are all different; S.shape[c] = T.shape[q] and T.shape[c] = S.shape[q].
Yield: **24 development pairs, 158 confirmation pairs** (4 confirmation scenes unpaired). Roles carry the same tag
numbers in both scenes of a pair. Colour code books are drawn so that the **address, content, letter, stale and
other-source predictions are five different colours by construction**. Shape uses disjoint letter sets.
Images: the 364 selected images were range-read from the official archive (`tools/clevr_fetch.py`, which now checks
HTTP 206, Content-Range and length) into `data_ext/clevr_p23/` (git-ignored; CC BY 4.0).
Overlap audit: no P23 scene was selected or fetched by P21 (enforced in the tool).

Script: `experiments/transfer/p23_scene_routes.py`. Behaviour arm: readback, S0, S2cs, S2sc, X1u, M1 (mention), W
(unrelated update), each for colour and shape; with image (A) and without (N); readback on the swapped-tag overlay.
Interchange arm: P19's configuration. Targets: W history, question about q. Sources: s2cs, s2sc, s0, sf, x1u, self.
The patch replaces the question positions, from "After the change" to the answer position. Layers are frozen to
P19's L* (InternVL 22, 7B 22, Gemma 37, 32B 51), with P19's two neighbours reported only. Identity is checked at 0 and
L*. The swapped overlay is patched at L* only.

Engineering check (development pairs 0–1, InternVL): every self-patch reproduces the unpatched scores exactly
(max |Δ| = 0.0) at layers 0 and 22 on both overlays. Rendering was audited on development pair 0: tags sit on their
metadata objects, and the swapped overlay exchanges only b's and c's numbers. Runtime: 4 target groups in 7 s.

**Development gate (frozen before any development output; `analysis/p23_gate.py` prints only these numbers):**
image readback ≥ 0.80 per feature; S0 whole-copy ≥ 0.50 per feature; valid answers ≥ 0.95. Swapped-overlay
readback ≥ 0.80 per feature, required for the reference-frame extension only. Identity: every self-patch gives the
same prediction, with max |Δscore| ≤ 1e-3. **Positive control:** colour b-share, s0 patched minus sf patched, at the
frozen L*, ≥ 0.05. A failing positive control makes P23 a non-transferring configuration for that model: it is
reported, with no layer search. The gate script also prints the between-pair SD of the positive-control effect for
the sample-size projection. Development outputs for split-copy, x1u and swapped-overlay patches are written to disk
but not computed or looked at before registration.

## 3. P22 design (E1)

Script: `experiments/escape/p22_fields.py`. P17 feature grids, labelled text (L) and image (A); three triples per grid;
sequences RB, E2, S0, S1c, S2cs, S2sc. One colour code book and one shape code book per item context are shared by every
non-J9 interface. Interfaces: C, S (separate questions); TFcs/TFsc (neutral two-field, both orders); TXcs/TXsc
(feature-explicit two-field); J9 (nine-way tile code). Every interface answers in the form "<Field> code: <letter>"
with that prefill, and each pair of interfaces differs only in the question sentence. Two-field answers use
constrained greedy decoding. In the forced arm, the second field is scored after each possible first-field letter.

Format engineering (development grid 2300 only; validity measured, correctness not inspected): the first format,
"<model prefix>color=K, shape=M", had InternVL image letter mass as low as 0.001 (median 0.84; 54% of rows ≥ 0.5). The
model mixed the two code books. "Color code: K. Shape code: M." gave InternVL L/A median letter mass 1.00 and minimum
0.93 (100% ≥ 0.5). That format is now used for every interface. Gemma format check: see §6.

Estimands (split items: S2cs and S2sc pooled; per model; grid-cluster bootstrap):
- B_sep = P(C right and S right), the two separate questions on the same item context (two calls).
- J2f = P(both fields right) in the neutral two-field response, averaged over field orders (one call).
- J9 = P(tile right), nine-way code (one call).
- **Δ2 = B_sep − J2f** (cost of producing both features in one response) and **Δ1 = J2f − J9** (cost of a single joint
  code). Δ1 + Δ2 = G, P20a's registered gap, here measured with a common response style.
- Control-adjusted versions subtract the same contrasts on E2, where the new combination is stated explicitly.
- **Carry-over K** (forced arm, split items): whether the second field follows the object named by the forced first
  field. K = ½[P(f2 = f2-value of b | f1 forced to b's f1-value) − P(same | f1 forced to c's)] +
  ½[P(f2 = f2-value of c | f1 forced to c's) − P(same | f1 forced to b's)], averaged over field orders. Independent
  fields predict K = 0; a response-level object pointer predicts K > 0. Control: the same K on E2.
- Secondary: D_split = J2f(explicit) − J2f(neutral); D_specific = D_split − the same on E2 (the plan's E1 primary).

**Development gate (frozen before development outputs are inspected):** labelled-text two-field readback (RB) J ≥ 0.80
and E2 J ≥ 0.80. Valid letters (mass ≥ 0.5) in ≥ 0.95 of rows for every field and interface. Images: the same gates
decide whether the image arm is tested or only described.

## 4. Novelty check (11 Oct; primary sources opened)

| Source | What it establishes | What P22/P23 add | Collision? |
|---|---|---|---|
| Oh & Demberg, arXiv 2606.08644 v2 (methods and limitations read via the HTML) | Text only; one swap; one attribute per entity; path patching; address- vs content-routing heads (Δlogit 6.79 vs 0.26); future work: multiple swaps, other operations | Images, multiple features and feature-specific addresses (already ours); P23: address transfer across scenes with different layouts | No |
| Cui et al., "The Dual Mechanisms of Spatial Variable Binding in VLMs", arXiv 2603.22278 v3 (HTML read) | **Static** scenes; interchange on last token and vision tokens; ordering IDs from the vision encoder and the LM; retrieved attribute follows the transferred ordinal position | P23 asks whether an **update-derived** address transfers to a scene with a **different layout**, i.e. is resolved through the target's own tag binding rather than as an ordinal or spatial position | No, but it is the closest visual-binding precedent for the reference-frame question: **cite** (not yet in refs.bib) |
| Assouel et al., arXiv 2506.15871 (cited) | Content-independent visual position IDs (static) | as above | No |
| Wang et al., "Seeing and Solving Are Not Enough", arXiv 2609.33694 (abstract) | "Composition failures": extraction and solving succeed separately while direct answering fails; LoRA "state realization" repairs them | P22 decomposes a joint-answer gap by **response interface** within single items, and tests object carry-over causally on the response | No; it is the reason E3 was dropped. **Cite** |
| Gandhi et al., COMPASS, arXiv 2609.31456 (abstract) | Composed versus decomposed caption gap (static captions) | — | No; optional cite |
| MET-Bench, Tang et al. 2605.30233 (both cited) | Behavioural multimodal tracking; text-only mechanism | — | No |

Precision sentence (P23): *Prior work establishes that update-time retrieval in text selects an address rather than
content (Oh & Demberg), and that static VLM binding uses content-independent ordering or position IDs (Assouel; Cui).
P23 distinguishes a tag-resolved reference from a source-layout location and from content or letter copying, under a
frozen intervention configured on grids and applied to fresh rendered scenes with different layouts.*
If P23 shows only a positive control and no split effect, the addition reduces to "the single-source address transfers
across layouts", which is still new relative to P12 (same-layout grids) but narrower.

Precision sentence (P22): *P20a establishes a joint-answer gap between two calls and one nine-way code. P22
distinguishes a single-code bottleneck (Δ1) from a within-response bottleneck (Δ2), and a response-level object
pointer (K > 0) from independent feature fields, under a common response style.*

## 5. Statistics (to be completed with development variances before registration)

Independent units: P23, disjoint scene pairs (clusters contain both directions, both features, all sources and both
overlays); P22, grids (three triples × sequences × interfaces). Primary models are InternVL and Gemma; the 7B and 32B
are secondary (run if time allows: they are cheap). Intervals: grid- or pair-cluster bootstrap, 4000 resamples.
Multiplicity is declared in the registration.

## 6. Log (development and engineering only)

- 14:40 IST: p23 smoke (InternVL, development pairs 0–1, 4 target groups): identity exact. Validity viewed for 3
  rows; no split, x1u or overlay outcome computed.
- 14:42 IST: p22 smoke (InternVL, development grid 2300, 42 items): option mass only (format problem found).
- 14:44 IST: p22 format test (InternVL, development grids 2300–2301, 24 two-field items per condition): mass only.
- 14:53 IST: first P23 development gate, InternVL (24 development pairs). Fails at the frozen L* = 22 on the
  positive control only (b-share, s0 − sf, = +0.000 [−0.17, +0.17]; layer 18 +0.06, layer 25 −0.02). Everything
  else passes: readback colour/shape 0.91/0.95, swapped-overlay readback 0.89/0.95, no-image 0.10/0.33 (chance),
  S0 copy 0.90/0.98, valid 0.996, identity exact in 288 self-patches. Validator: 0 errors. The gate script crashed on
  source rows the first time (KeyError; fixed), which stopped the job before its P22 step.
  Positive-control and control rows only (no split, x1u or overlay outcome computed): even the control source sf (same
  question, unrelated update, other scene) changes 79% of target answers, and accuracy drops from 0.85 unpatched to
  0.19. In P19's grids a control source left targets intact. A tag reference resolved in the target predicts sf
  patches change nothing. A **position-like pointer** carried from the source predicts exactly this damage when
  layouts differ (the D1 "location" account, written before any data).
  Diagnostic (development, small n): at L* the patched answer equals the colour of the target object nearest the
  source's addressed object 0.36 (sf, n = 44) / 0.28 (s0, n = 32), against 0.14 for any other colour in the scene and
  0.14 / 0.12 for the target's own tagged object.
  **Consequence (decided before any further data):** the frozen rule makes CLEVR "a non-transferring configuration"
  for InternVL, with no layer search. The scientifically decisive question becomes **position versus name**. CLEVR cannot
  answer it alone: layouts, rendering and tags all differ between scenes. Hence **arm G**: tagged feature grids
  (`experiments/escape/p23_tagged_grid.py`). The layout is identical; tiles carry number tags; the text names only
  tags; the target image is shown with tags aligned to the source's arrangement or deranged. Predictions in the
  deranged overlay: a position pointer answers the target's value at the source's addressed **position**; a name
  pointer answers the value of the tile carrying the addressed **tag**. With the control source: position → wrong
  (value at the source's q position); name → correct. Fresh grids: development 2560–2599, confirmation 2600–2759.
- 15:12 IST: P23 development gate, Gemma: PASS on the point rule only. Positive control at L* = 37: +0.083
  [−0.06, +0.23] (layer 31 +0.04, layer 43 +0.06). Readback 0.90/0.97, swapped 0.88/0.98, no-image 0.10/0.34,
  S0 copy 0.88/0.90, valid 1.000, identity exact (288). Control and positive-control rows only: sf also damages the
  target (accuracy 0.875 → 0.19, 77% of answers change), but here the patched answer is the **source's own answer**
  (content share 0.54 for sf, 0.42 for s0 at L*; letter 0.00). Location-following is absent (0.02 against 0.17 for
  other colours). So in scenes, at P19's layer, Gemma's question state already carries the retrieved value, as in
  Gemma's P12 image arm, while InternVL's carries a layout-bound signal. Neither carries an address that the target
  resolves through its own tags.
  **Reframing of the P23 scene arm (before any confirmation data):** the frozen-configuration question becomes
  "what does a scene question state carry to another scene at the grid-calibrated layer: an address, the value
  (content), the code letter, or a location?". Each is scored against its own baseline under sf and s0 patches. The
  split-source E remains registered but is measurable only where the positive control passes on confirmation data.
- 15:36 IST: P22 development gate, Gemma: PASS in L and A (validity ≥ 0.989 for every interface; two-field RB 1.000,
  E2 0.992 in both conditions). The independent validator first reported 60 label mismatches: **its** regular
  expression took the queried cell from the operation sentence ("…of the tile in the bottom-left cell") instead of the
  question line. Fixed in the validator (the question is the last line); the generator's labels were right: 0 errors on
  5,040 rows. P23 development validator, Gemma: 0 errors.
- 16:43 IST: amendments 33 and 34 registered (2f876b0); 7B addendum 34a (all its development gates pass; 7d4035c).
  Queue: InternVL and Gemma confirmations first, then the 32B's development jobs, then the 7B confirmation; the 32B
  confirmation waits in `jobs/hold/` for its addendum.
- 17:03 IST: a session restart killed only my waiting shell; the runner (tmux) and job 175 were unaffected.
- 17:33 IST: InternVL arm C confirmation (158 pairs) validated (0 errors) and analysed (registered): H34a ADDRESS
  TRANSFERS (+0.079 [+0.006, +0.155]), H34b MIXED (E +0.187, Dc +0.101, Dl +0.070 [−0.013, +0.155]), H34c CONTENT
  (+0.136), H34d DAMAGE (0.911 → 0.174), H34e LOCATION (+0.198 [+0.13, +0.26]), H34h INTRUSION (+0.627). The
  swapped-tag overlay gives tag-following −0.206: answers follow physical objects, not tags. The run also printed the
  registered arm G block for 2 of 80 InternVL pairs then being written (disregarded).
  Post hoc (exploratory): the pairing rule's shape correspondence (source q ↔ target c, source b ↔ target b) confounds
  A0 and E with shape-keyed retrieval. Per object, b itself is at the other-shape rate (0.12) under s0, while other
  same-shape objects get 0.27. Patches from sources whose instruction copies from an object send 0.47–0.72 of answers
  to the object the target's own instruction copies from (e), against 0.11–0.13 under the control. P19 grids show a
  smaller version (d/e 0.12–0.27 vs 0.10–0.17). These became addendum 34b (H34i–k), registered at 17:28 IST before any
  Gemma, 7B or 32B P23 data.
  Emerging account: the transplanted question state carries a bundle of position, role-in-the-instruction, feature and
  value cues that the target re-resolves in its own context. In grids with the same layout these agree with the address;
  across scenes they come apart. Arm G (tags deranged on a fixed layout) is the clean test of position against name.
- 17:43 IST: InternVL arm G confirmation (80 pairs; validator 0 errors; tag readback ≥ 0.995): aligned positive control
  +0.463; H34f **POSITION** (+0.280 [+0.203, +0.356]); with deranged tags the control patch sends 0.54 of answers to the
  tile at the source's position (0.08 stay correct; aligned: 0.61 correct); H34k ROLE POINTER (+0.173).
- 18:05 IST: InternVL P22 labelled text (160 grids; analysis of the complete L block while A was still running):
  split copies B_sep 0.594, J2f 0.842, JX 0.869, J9 0.252. H33a JOINT-CODE COST (+0.590 [+0.549, +0.631]). H33b is
  INCONCLUSIVE by the registered rule, but the estimate is −0.248 [−0.287, −0.209]: one two-field response beats two
  separate questions. K = −0.135: the second field takes the *other* source (complementary assignment), the opposite of
  a sticky object pointer. H33d +0.027 (an instruction effect, small). The one-feature copy (S1c): separate shape
  question 0.631 (over-update) against 0.99 for the shape field of a two-field response. The over-update depends on
  the question naming one feature.
- 18:58 IST: Gemma CLEVR behaviour (registered H34h, complete behaviour file; its interchange still running): readback
  0.900 / 0.964; identifiable intrusion +0.013 [−0.016, +0.041] → **NONE** (X1u: own colour 0.877, partner 0.032; M1
  0.019). InternVL: +0.627 (INTRUSION). In rendered scenes the over-update is model-specific.
- 19:00 IST: teaser panel (c) replaced (old file kept as `paper/figs/fig1_teaser_old.tex`): real tagged-grid stimuli
  (confirmation group 2600|01|0) and measured shares from `figures/make_teaser_c.py`. New figure `fig_where`.
  Restructured draft `paper/main_new.tex` (body ends on page 7 before the new figures).
- 19:52 IST: Gemma arm C confirmation (158 pairs; validator 0 errors). Registered: H34a ADDRESS TRANSFERS (+0.133
  [+0.073, +0.196]); H34b FEATURE-SPECIFIC (E +0.195, Dc +0.235, Dl +0.130); H34c CONTENT (+0.392; sf answers at the
  source's value 0.430); H34d DAMAGE (0.899 → 0.114); H34e LOCATION (+0.071 [+0.021, +0.123]); tag-following −0.158.
  Addendum 34b (prospective): H34i NOT SHOWN with s0 (+0.082 [−0.040, +0.200]; s2cs +0.139, x1u +0.090 at 95%);
  H34j SHAPE-KEYED (+0.085 [+0.027, +0.146]). Post hoc per object: under s0, Gemma's b 0.256 vs other same-shape
  objects 0.222 vs other shapes 0.128, so the registered address verdicts are carried by the pairing's shape
  correspondence, not by a tag reference (InternVL: b 0.122 vs same-shape others 0.273).
- 20:58 IST: Gemma arm G confirmation (80 pairs; validator 0 errors; tag readback ≥ 0.989). Aligned positive
  control +0.152 [+0.102, +0.205] (gate passes); H34f **MIXED** (PN −0.061 [−0.130, +0.012]); about 0.50 of patched
  answers are the source's own value in both overlays (s0: 0.528 aligned, 0.508 deranged); H34k ROLE POINTER (+0.055
  [+0.024, +0.087]). Consequence: "the address is a position" holds in InternVL (primary) and is **not general**. At
  the frozen layer Gemma's question state mainly carries the retrieved value (as in its P12 image arm and P23 scenes),
  with a weak address that the test cannot assign to position or name. The paper's framing changes accordingly:
  what a transplanted question state carries is model-dependent; where it carries an address (InternVL), it is a
  position and a role in the instruction, not a name. The 7B and 32B (secondary) remain to run.
  Note on H34g: with the control source, the PN contrast is dominated by the loss of the correct answer (the named tile
  is the correct one), so it is not a clean position measure; H34f (s0) is the registered primary.
- 21:35 IST: verifier extended with the review-correction numbers (P19 per-feature E, P20a marginal decoding, P20b
  tokens and truncation, P21 binary identity; raw recomputation) and its six reworded text checks updated:
  1326/1326 on the corrected pre-restructure paper. The 8 Oct co-author briefing page could not be read from this
  account (artifact not found or not shared); a new briefing will be built at the end instead.
- 21:20 IST: candidate **P24** (development only until registered): do over-updates after one-feature *exchanges*
  (P15's core paradigm) disappear when the untouched feature is asked as a field of a two-field response? P22 tested
  only copies (InternVL: one-feature-copy shape asked alone 0.63 correct vs 0.99 as a field). Behaviour only, P22's
  interfaces; development grids 2880–2899 (InternVL, Gemma; job `176z_dev_p24.sh`, gate prints only validity and the
  RB/M2 controls); confirmation would use grids 2760–2879 and run after the 32B confirmation, before the 14 Oct 18:00
  cutoff. Decision to register after Gemma's P22 and the development gates.
- 21:42 IST: Gemma P22 labelled text (complete L block; images running): B_sep 0.887, J2f 0.866, JX 0.867, J9 0.071.
  H33a JOINT-CODE COST (+0.795 [+0.764, +0.824]); H33b NO ONE-RESPONSE COST (+0.022 [−0.002, +0.046]); H33c
  INDEPENDENT FIELDS (K −0.033); H33d NO INSTRUCTION EFFECT. Both primary models: the deficit is the single joint code;
  one response naming both features costs nothing (Gemma) or helps (InternVL, −0.248).
- 23:46 IST: Gemma P22 images (validator 0 errors on 40,320 rows): B_sep 0.572, J2f 0.645, J9 0.070; H33a JOINT-CODE
  COST (+0.575 [+0.530, +0.618]); Δ2 −0.073 [−0.106, −0.042] (inconclusive by rule; two fields better); K −0.018.
  Both primary models, both conditions: the joint code fails; one response naming both features never costs accuracy.
- 23:58 IST: P24 development gate, InternVL: PASS in text (two-field RB 0.992, M2 0.967; validity ≥ 0.987); FAIL in
  images (M2 two-field 0.725), so a P24 image arm would be described, not tested, for InternVL.
- 00:05 IST (12 Oct): Gemma P24 development gate PASS (L and A). Raw P22/P23/P24 result files committed (they had not
  been, 36 files). **P24 registered as amendment 35** (00:06 IST, 3a9d102), before any of its confirmation data; jobs
  179 (InternVL, Gemma, after the 32B development jobs) and 186 (7B, 32B: own development gate decides; held with the
  32B confirmation until the 32B addendum). Waits on GPU jobs now run as background tasks (user request).
- 01:55 IST (12 Oct): 32B development gates. P23 arm C PASS (point rule; PC at L* +0.146 [−0.02, +0.31]); arm G PASS
  (PC +0.269 [+0.13, +0.40]); P22 FAIL in text and images: letter mass ≥ 0.5 in only 0.49 (J9), 0.74 (C), 0.83 (S) of
  text rows; every two-field interface valid (1.000). Under amendment 33 the 32B's P22 is descriptive (development rows);
  its P22 confirmation is dropped from job 183 (≈4 GPU h for no interpretable estimate). Validators 0 errors.
  **Addendum 34c** registered before any 32B confirmatory data; jobs 183 (P23 only) and 186 (P24 secondary) released.
- 03:38 IST (12 Oct): dirty files resolved. `figures/table_p15.tex` is the generator output that `paper/table_p15.tex`
  already matches (minus signs typeset); committed. `results/gemma3-27b-4bit/esc_featnovel_pilot.jsonl`: commit dfacaba
  (6 Oct 10:47 UTC) captured the pilot while it was still writing (843 rows, text, grids 0–17); the run finished at
  10:50 with 1,077 more rows (text grids 18–19, image condition). The committed prefix is unchanged; the full pilot file
  is committed. No registered analysis or paper number reads pilot files (they read `_conf`).
- 03:55 IST (12 Oct): **P24 confirmation, primary models** (job 179; validators 0 errors on 18,000 rows each). Text:
  H35a FIELD REMOVES in both (InternVL over-update 0.443 asked alone vs 0.244 as a field, D +0.187 [+0.144, +0.226];
  Gemma 0.143 vs 0.040, D +0.104 [+0.082, +0.126]); a reduction, not removal (InternVL 0.24 remains; mention control
  0.015). Images: Gemma NO DIFFERENCE (0.083 vs 0.093); InternVL described (image gate failed), D +0.010. Moved feature:
  InternVL better as a field (0.64 → 0.74), Gemma slightly worse (0.88 → 0.85). Paper: section 6 paragraph, intro (iv),
  discussion sentence (over-updates only partly an interface property), supplement `supp_p24.tex`, registration row 35.
  Verifier gains independent raw recomputation of P24 and of the arm G shares (1385/1385). P22/P23 registered outputs
  regenerated for the primary models (P23 identical; P22 adds Gemma's blocks). Supplement: P22 paragraph now reports
  the 32B's failed gate and descriptive development numbers; a stale cross-reference (sec:format) fixed.
- 04:10 IST (12 Oct): Table 3 regenerated: new row "asked as a field" (P24, alone → field, text) and the CLEVR
  block now shows P23's identifiable over-update (H34h) in place of P21's binary material spill (which could not
  identify the source of the errors; P21 remains in the supplement). Figure 6 (joint answers) regenerated with Gemma
  (it showed InternVL only; the figure script writes to figures/ and the copy to paper/figs had been missed); bars
  centred on the models present; caption notes the 32B's failed gate. Verifier: Table 3 checks for the new rows (P24
  from raw rows), a counter of pending \TBD markers (17); 1393/1393.
- 04:14 IST (12 Oct): submission checker run early. Two citations dropped in the restructure are restored in
  the main text: Osaka et al. (image information needed only up to a depth; relevant to the knockouts) and Imagenette
  as the source of the framed photographs (WACV: datasets in the supplement must be introduced in the main paper).
  The checker's abstract test assumed the old layout (Introduction on page 2); it now accepts the Introduction on page
  1. Only the paper-ID check fails (author-supplied). Body still ends on page 8.
- 04:36 IST (12 Oct): package trial in an isolated directory. The builder had started refusing to archive
  (it found its own list of forbidden strings in tools/make_package.py, now excluded). Inside the extracted package the
  verifier crashed on the local attention arrays (not distributed, 3.5 GB) and needed git for the row count: it now
  skips the 7 array checks with a printed note and counts the package's result files. Result inside the package:
  1386/1386 (7 skipped); P24 analysis reproduces. 597 files, 113 MB. Hash-like strings left in the packaged PREREG
  are model revisions and a data checksum, not commits. Rebuild at freeze.
- 04:46 IST (12 Oct): **rounding errors found and fixed.** New raw-row checks for P22 showed three numbers that
  had been rounded twice from the report's three-decimal print: Gemma Δ1 (text) is +0.79 (0.7948), not +0.80; Gemma's
  image two-field rate 0.64 (0.6448), not 0.65; Gemma's image Δ1 +0.57, not +0.58. Corrected in main text and
  supplement. The verifier now recomputes every P22 number in the text from the raw rows (plus intervals and verdicts
  from the registered JSON) and every P23 scene number (behaviour rates from raw rows; route estimates from the JSON);
  no other discrepancy. Supplement P22 table regenerated with Gemma. 1475/1475.
- 06:24 IST (12 Oct): **job 182 (7B) stopped** at the arm C validator: 6 "identity not exact" rows, all where the
  7B's top-scoring letter is off-book ("x:S"); scores identical (diff 0.0) and predictions equal. Cause: the generator's
  same_as_none flag (reused from P19, where the same issue had been handled in the analysis on 10 Oct) compares the
  in-book prediction with the scorer's argmax over all letters. Validator now recomputes identity from the rows; all
  arm C files 0 errors. Note 34d in PREREG. The 32B job (183, same generator) would have stopped the same way at its
  validator, so the fix had to land before 183 reached validation. The 7B's rest (arm G, P22) is job 184, after 183;
  arm C rows kept, not analysed yet.
- 12:46 IST (12 Oct): **32B P23 confirmation** (job 183; validators 0 errors, arm C and arm G). Secondary model,
  95%: H34f **POSITION** (+0.173 [+0.105, +0.244]; 0.39 at the source's position vs 0.09 at the named tag), H34h
  **INTRUSION** (scene over-update 0.32, contrast +0.326), H34j SHAPE-KEYED (+0.104), H34i and H34k NOT SHOWN, H34a
  passes (+0.136, confounded with shape), H34c/d/e as in the other models. Position is now shown in two of three
  models (InternVL, 32B), the scene over-update in two of three (InternVL, 32B); the role pointer stays InternVL's.
  Paper updated (abstract, intro (iii), contributions, sections 5 and 6, discussion, limitations, conclusion, teaser
  caption; supplement P23 paragraph, registration rows). The new verifier checks caught two more of my own double
  roundings (32B lower bound +0.10 not +0.11; control-patch accuracy 0.16 not 0.17), fixed before commit. 1512/1512.
- 15:41 IST (12 Oct): **7B confirmation complete** (job 184; validators 0 errors: arm C, arm G, P22). Secondary,
  95%: H34f **POSITION** (+0.294 [+0.222, +0.363]; 0.48 vs 0.08), H34i **ROLE POINTER confirmed prospectively**
  (+0.123 [+0.034, +0.212]), H34j SHAPE-KEYED (+0.121), H34k NOT SHOWN (−0.027), H34h INTRUSION but small (0.07 vs
  0.01; +0.057). P22: H33a JOINT-CODE COST (+0.571 [+0.539, +0.604]; images +0.427); Δ2 −0.428 (two fields far better
  than separate questions, like InternVL; inconclusive by rule); K −0.142. Position in 3 of 4 models — all three with a
  Qwen language model; Gemma, the one other lineage, carries the value. This lineage caveat is now stated in Section
  5 and the limitations. Scene paragraph rewritten with four-model ranges; the per-object sentence now says "about as
  often" (7B 0.33 vs 0.28, Gemma 0.26 vs 0.22; "no more often" was too strong). Figures: teaser axis raised (the 7B's
  aligned point 0.67 exceeded 0.62), Figure 6 legend moved above the bars. A wildcard git add had staged smoke files
  and the 7B's P24 files being written by job 186; unstaged before commit. Verifier 1572/1572; 5 markers left (P24).
- 16:31 IST (12 Oct): **P24 secondary (job 186) done; all GPU work for the upgrade finished; runner stopped.** 7B:
  development gates PASS (L validity ≥ 0.977, RB/M2 0.975; A PASS); confirmation 18,000 rows, validator 0 errors.
  H35a INCONCLUSIVE with the unforeseen sign: the field *raises* the over-update (text 0.131 alone vs 0.254 as a field,
  D −0.116 [−0.146, −0.086]; images 0.093 vs 0.161, D −0.047). 32B: development gate FAIL in text (single-field validity
  0.457–0.570, as in P22) and images → no confirmation (amendment 35 rule, applied by the job). Paper: the P24 paragraph
  now says the format changes the spill in a model-dependent direction (reduces in InternVL and Gemma, raises in the
  7B); intro (iv) and the discussion sentence updated accordingly.
- 17:11 IST (12 Oct): **freeze state.** Final refresh of all outputs (four models): verifier 1595/1595, 0 pending
  markers; Table 3 overfull (3.5 pt, the 7B's P24 cell) fixed with 5 pt column padding; caption explains n.c. Manifest
  regenerated (8f38114). Package rebuilt and tested unpacked in isolation: 610 files, 124 MB, verifier 1587/1587 inside
  (8 checks skipped: local arrays, local logs). Reassessment completed with HEAD and hashes.
- 18:24 IST (12 Oct): **figure redesign for the submission PDF** (user request: visually strong figures). Brief
  research (SIGGRAPH figure guide; Rougier et al. 2014, "Ten simple rules"; VLM interpretability papers that map effects
  onto image tokens) → rules: show the real stimuli, one message per figure, type at its printed size (7-8 pt, none
  below 6), colour with a purpose, colour-vision-safe palette. One visual grammar in `figures/style.py`: colour =
  meaning in every figure (aqua correct/named, blue address/position, yellow instruction's source, plum value, orange
  stale, grey other; checked with a protan/deutan/tritan simulation, OKLab distance ≥ 8.8 for pairs that share a plot);
  models = marker shapes. Changes: teaser recoloured (red/green pair replaced; position box blue, named tile aqua);
  the monospace prompt box (old Fig. 2) removed (the full prompt is in the supplement); accuracy-vs-swaps and the P12
  interchange figure redrawn at printed size (the latter had printed at about 3.8 pt); Figure 4 (where answers go)
  gains a row of real stimuli (tagged grids, CLEVR source/target) with the answer locations outlined in the bar colours;
  Figure 5 (joint answers) becomes a dot-and-line chart plus a forest plot with model shapes. Float order adjusted so
  each body page carries one visual. Numbers unchanged (verifier 1595/1595); body ends on page 8; submission.pdf 35 pages.
- 15 Oct 12:53 IST: **final-review pass** (docs/FINAL_SUBMISSION_REVIEW_FOR_CLAUDE_2026_10_15.md) and supplement rebuild
  (user request: shorter, relevant, more result figures). Supplement 25 → 14 pages, reorganised by the reader's question
  (S1 task/models/scoring, S2 retrieval, S3 position-name-content, S4 over-updates and interfaces, S5 statistics,
  ledger, integrity notes, stopped studies). New result figures, all generated from result files or the stimulus
  renderers (`figures/make_figures_supp.py`): stimulus gallery; knockout heatmap (replaces the routes figure, the routes
  table and the P11 table; values identical); P16 depth profile; P23 per-object plot (the shape confound); P24
  dumbbell. Removed: two head figures (compact table kept with its non-specificity caveat), timing, order, photo,
  written and repaint figures, the P13 per-operation table, the P20a and P21 tables (key numbers kept in text). The
  clipped registration table is split into three tables that fit; captions fixed; ledger rows corrected (H34c-e in all
  four models; H33c inconclusive by rule with negative carry-over). Scoring section states the two-field sequential
  decoding exception; counts table gains P24; option-mass summary scoped. Main text, per the review: position/name
  claims scoped to the tested layers ("does not act as a portable name", "does not reliably transfer a tag reference"),
  with one sentence that the intervention does not rule out object-name representations elsewhere; P22 wording ("the
  largest deficit occurs under the joint-code interface"; Fig. 5 "Joint-code answers understate feature-wise
  performance"; the sequential-decoding caveat); Gemma's K within the ±0.05 band (not "independent"); statistics and
  registration paragraph corrected (blocks, 20-160 clusters, P12/P16 target-grid analysis plus post hoc pair check;
  "confirmatory tests were internally registered; exploratory analyses and exceptions are disclosed"); denominators for
  the tagged-grid shares and the figure categories; the H34h estimator defined; P24 moved-feature wording; abstract
  boundary on image arms. Contributions list compressed to a paragraph to keep the body at 8 pages. Build runs BibTeX for
  the supplement; the checker now rejects floats taller than the page and overfull vertical boxes. Verifier 1590/1590
  (six text checks retargeted or retired with documented reasons; numeric checks unchanged). submission.pdf 24 pages.
- 18 Oct 01:28 IST: **pre-submission audit.** References: 43 arXiv entries matched against the arXiv API (titles,
  first authors; Osaka et al. deliberately cited as v1, title confirmed on the v1 page); seven venue claims confirmed
  (ICLR 2026 x2, ICML 2026, Findings of ACL 2026, COLM 2025, CVPR 2025 x2); Wong et al. title aligned with the ACL
  Anthology ("Question-Answering"). Text: no AI-style phrasing, placeholders or internal notes in the PDF; internal
  registration labels (addendum 34b/34c, note 34d) replaced by self-contained wording or ledger references; option-mass
  sentence scoped to the one-token studies; study codes defined; one dangling "the same" fixed; "locate such a failure"
  softened; Figure 1(c) caption clarified; P17 ledger row says "intrusion upper bound above 0.10"; unused \TBD macro
  and a stale source comment removed. Anonymity: no PDF metadata, no identifying strings, relative figure paths only.
  Checker passes except the paper ID; verifier 1590/1590; every page inspected.
