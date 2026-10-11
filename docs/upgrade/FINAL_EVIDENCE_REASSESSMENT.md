# Final evidence reassessment (DRAFT, 11 Oct 22:15 IST; to be completed when the 7B, the 32B and P24 are in)

Format follows `docs/RESEARCH_UPGRADE_SCORECARD_2026_10_11.md`. Ratings are judgements, not measurements. They were written
without aiming at the requested number and then compared with it.

## 1. State reviewed and scope

HEAD: (fill at freeze). Artifact hashes: `results/MANIFEST.json` (fill at freeze).
Scope in two sentences: In silent forced-choice state tracking, four VLMs answer by re-addressing the original entries
(stale answers are the default address; over-updates follow the partner's address). New registered tests show the
transplanted question state is never a portable name: in InternVL it is a position (tags moved over fixed tiles), in
Gemma mostly the retrieved value, and across rendered scenes with other layouts it selects the named object in no
model. Recombined tiles are reported correctly field by field but not through one joint code.

## 2. Axes (prior → proposed; evidence)

| Axis | Prior | Proposed | New evidence | Why not higher |
|---|---:|---:|---|---|
| Workshop relevance | 9.0 | 9.0 | Interventions on intermediate visual state; a test that separates position, name and value | Already high |
| Importance | 8.5 | 8.5 | Evaluation lessons: joint codes understate composition (P22); "address" interchange results need layout/label controls (P23) | Synthetic scope |
| Novelty | 7.5 | 8.0 (pending 7B/32B) | Tag-derangement test of what a transplanted state refers to (no precedent found); joint-code locus of composition failure within items; identifiable 3-D over-update | Position result in one primary model; the joint-code finding has a behavioural cousin (Wang et al. 2026) |
| Experimental design | 8.0 | 8.0 | Registered P22/P23 with development gates; prospective addendum; frozen layers | Our CLEVR pairing created a shape confound (disclosed, analysed); arm G uses one tag layout per pair |
| Numerical reliability | 9.0 | 9.0 | Independent validators 0 errors on every new file; verifier 1326/1326 incl. raw recomputation of the review's numbers | — |
| Mechanistic evidence | 7.5 | 8.0 | Position vs name separated causally in InternVL; value-carrying state in Gemma; scene failure modes (location, shape, role, value) | Whole-question patching; no subspace; Gemma unresolved |
| Statistical treatment | 8.0 | 8.0 | Pair/grid clusters; declared levels; equivalence band justified before data | Some verdicts inconclusive by rule design (H33b in InternVL) |
| Generalizability | 6.5 | 7.0 (pending) | Held-out naming scheme (tags), rendered scenes with free layouts, interface change; model differences reported | Synthetic only; two lineages; scene transfer is a boundary, not a success |
| Claim precision | 6.5 | 8.0 | All review corrections applied; model-dependent wording; confound stated where the result is reported | — |
| Clarity / visualization | 6.5 | 7.5 | New teaser panel with real stimuli; "where do answers go" figure; joint-answer figure | Dense main text |
| Reproducibility | 7.5 | 8.0 (pending package test) | Manifest categories, CLEVR provenance, utilities fixed, anonymous package builder | Package rebuild test pending |
| Transparency | 8.5 | 9.0 | Development exposure logged; post hoc vs registered separated; own design confound disclosed; interim peeks recorded | — |
| Practical usefulness | 6.5 | 7.0 | Concrete evaluation guidance (two-field interfaces; layout controls for interchange) | No repair method |

## 3. Strongest contributions / objections

Contributions: (1) causal re-addressing with stale default (existing, strong); (2) the transplanted state is not a portable
name (position in InternVL, value in Gemma; fails across layouts); (3) composition fails at the joint code, not in
reporting both features.
Objections: (1) model heterogeneity: position shown in one of two primary models; (2) synthetic stimuli and Qwen-heavy
lineage; (3) whole-question patching cannot isolate a pointer, and the CLEVR address tests are confounded by shape.

## 4. New experiments (registered outcomes)

P22 (amendment 33): InternVL / Gemma text: JOINT-CODE COST (+0.59, +0.79); one-response cost: none in Gemma, negative
(−0.25) in InternVL; K −0.14 (complementary) / −0.03 (independent). Images: same direction in both (Δ1 +0.32, +0.57). The 32B failed the
P22 development gate (single-field letter validity) and is described only (addendum 34c).
P23 (amendment 34, addenda 34a/34b): see `results/p23_report.txt` and `p23_addendum_report.txt`.
P24 (amendment 35): two-field answers reduce the over-update in text in both primary models (InternVL 0.44 → 0.24,
Gemma 0.14 → 0.04; FIELD REMOVES by the registered rule, i.e. lower bound > 0, not elimination) and not with images
(Gemma NO DIFFERENCE; InternVL image arm described after a failed gate). 7B/32B pending.

## 5. Not established

Natural scenes; additional language-model lineages (three failed the gate); subspace localization; a repair method;
position-based addressing in Gemma.

## 6. Holistic verdict (provisional)

Not yet decided: wait for the 7B and the 32B (arm G) and P24.

## 7. Next venue

DAS-style localization of the position pointer; natural-scene evaluation with independently annotated changes;
additional backbones; scene pairs without shape correspondence; multiple tag layouts per pair.
