# Final evidence reassessment (12 Oct 2026; all registered runs complete)

Format follows `docs/RESEARCH_UPGRADE_SCORECARD_2026_10_11.md`. Ratings are judgements, not measurements. They were
written from the evidence first and only then compared with the requested 8.5.

## 1. State reviewed and scope

HEAD reviewed: `8f38114` (12 Oct 2026). `results/MANIFEST.json` sha256 `d844255ee34841c6…` (310 result files, 2,812,281 rows);
anonymous package `package/lvr_repro.tar.gz` sha256 `d4cb5e7a6238c8a6…` (610 files, 124 MB; verifier 1587/1587 inside it,
8 checks skipped that need local arrays or logs). Repository verifier 1595/1595, 0 pending markers.

Scope in two sentences. In silent forced-choice state tracking, four VLMs answer by re-addressing the original entries
(a stale answer is the default address; an over-update is the partner's address), and registered tests show that the
transplanted question state is never a portable name: it follows the source's position in three models (InternVL, the
7B, the 32B, all with Qwen language models), mostly carries the retrieved value in Gemma, and selects the named object
in no model across scenes with other layouts. Recombined tiles are reported correctly field by field but fail through
one joint code, and the answer format changes over-updates in a model-dependent direction.

## 2. Axes (prior → proposed; evidence)

| Axis | Prior | Proposed | New evidence | Why not higher |
|---|---:|---:|---|---|
| Workshop relevance | 9.0 | 9.0 | Interventions on intermediate visual state; a test that separates position, name and value | Already high |
| Importance | 8.5 | 8.5 | Evaluation lessons: a single joint code understates composition (P22, three models); interchange "address" results need layout and label controls (P23) | Synthetic scope |
| Novelty | 7.5 | 8.0 | Tag-derangement test of what a transplanted state refers to (no precedent found): position in 3 of 4 models, value in Gemma, name in none; joint-code locus of composition failure within items; a role pointer found in one model and confirmed prospectively in another | Whole-question patching cannot isolate a pointer; the position result may follow lineage; the joint-code finding has a behavioural cousin (Wang et al. 2026) |
| Experimental design | 8.0 | 8.0 | P22/P23/P24 registered with development gates and frozen layers; prospective addendum 34b tested on unseen models; failed gates honoured (32B P22, InternVL P24 images) | Our CLEVR pairing created a shape confound (disclosed, analysed); one tag layout per pair; a generator flag reused from P19 caused a validator false alarm |
| Numerical reliability | 9.0 | 9.0 | Validators 0 errors on every new file; verifier 1572/1572 with raw-row recomputation of every new number in the text; it caught five numbers rounded twice by me (fixed before submission) | The errors show hand-transcription risk; the checks now cover it |
| Mechanistic evidence | 7.5 | 8.0 | Position vs name separated causally in three models; value-carrying state in Gemma; scene failure modes (location, shape, role, value) measured in all four | Whole-residual patching; no subspace; no circuit |
| Statistical treatment | 8.0 | 8.0 | Pair/grid clusters; declared levels and families; equivalence bands set before data; secondary models at 95% | Some verdicts inconclusive by rule design (H33b in InternVL and the 7B: the effect has the unanticipated sign) |
| Generalizability | 6.5 | 7.0 | Two held-out changes: a new naming scheme (tags; transfer holds as position) and rendered scenes with free layouts (transfer fails: a boundary, not scope); answer-interface change (P22, P24) | Synthetic only; one non-Qwen language model among four; three further lineages failed the competence gate |
| Claim precision | 6.5 | 8.0 | Every review correction applied; model-dependent wording; lineage caveat and confound stated where the results are reported; registered labels qualified where they overstate ("field removes" = a reduction) | — |
| Clarity / visualization | 6.5 | 7.5 | Teaser panel (c) with real stimuli and four models; "where do answers go" figure; joint-answer figure | Dense main text |
| Reproducibility | 7.5 | 8.0 | Manifest categories, CLEVR provenance, one refresh script for all upgrade outputs, anonymous package tested unpacked in isolation (verifier passes there, 7 array checks skipped) | Full reproduction needs a 40 GB GPU and the pinned checkpoints |
| Transparency | 8.5 | 9.0 | Development exposure logged; post hoc vs registered separated; own design confound disclosed; validator false alarm and rounding errors recorded (note 34d, decision log) | — |
| Practical usefulness | 6.5 | 7.0 | Concrete evaluation guidance: score composition with field answers, not one joint code; control layout and labels in interchange; two-field answers change over-updates, in a model-dependent direction | No repair method |

## 3. Strongest contributions / objections

Contributions:
1. Causal re-addressing of the original state with stale answers as the default address (existing, four models).
2. The transplanted question state is not a portable name: position in three models (tags moved over fixed tiles),
   value in Gemma, never the named object across layouts (registered; four models).
3. Composition fails at the joint code, not in reporting both features (registered; three models; the 32B described).

Objections:
1. The position result may be a lineage property: the three position models share a Qwen language model, and the only
   other lineage (Gemma) carries the value instead. Stated in Section 5 and the limitations.
2. Whole-question residual patching cannot isolate a pointer; the CLEVR address tests are confounded with shape by our
   own pairing (disclosed; shape-keyed retrieval confirmed prospectively in three models).
3. Synthetic stimuli throughout (grids, tagged grids, boxes, framed photographs, CLEVR); no natural scenes.

## 4. New experiments (registered outcomes)

| Study | Units | Outcome | Controls | Exclusions / gates | Transfer status |
|---|---|---|---|---|---|
| P22 (amendment 33) | 160 fresh grids; 40,320 rows per model; grid clusters | JOINT-CODE COST in InternVL (+0.59 [+0.55, +0.63]), Gemma (+0.79 [+0.76, +0.82]) and the 7B (+0.57 [+0.54, +0.60]); images +0.32, +0.57, +0.43. One-response cost: none in Gemma; negative (two fields better) in InternVL (−0.25) and the 7B (−0.43), inconclusive by rule | RB and E2 readback; forced arm (K); feature-explicit wording | 32B failed the development gate (single-field letter validity 0.49–0.83) → described (addendum 34c) | Holds across text and images |
| P23 arm G (amendment 34) | 80 tagged-grid pairs; pair clusters | H34f POSITION in InternVL (+0.28 [+0.20, +0.36], 97.5%), the 7B (+0.29) and the 32B (+0.17); MIXED in Gemma (−0.06 [−0.13, +0.01]) | Aligned-tag positive control (+0.15 to +0.62); identity self-patches; control source; tag readback ≥ 0.98 | none | Naming scheme held out: transfer holds as position |
| P23 arm C (amendment 34) | 158 CLEVR scene pairs; pair clusters | Address tests pass (+0.08 to +0.17) but are carried by shape; control patch destroys answers (0.90–0.94 → 0.11–0.17); location (+0.07 to +0.25), value, shape key; tag-following negative (−0.16 to −0.34) | Swapped-tag overlay; no-image readback at chance; identity | Shape confound from our pairing (disclosed) | Layout change: transfer fails (boundary) |
| Addendum 34b (H34i–k) | as above | Shape key confirmed prospectively in Gemma, the 7B, the 32B; role pointer confirmed in the 7B (+0.12 [+0.03, +0.21]), not in Gemma or the 32B; arm G role pointer in Gemma (+0.06), not in the secondary models | sf control source | InternVL is the discovery sample (reported, not tested) | — |
| H34h (scene over-update) | 158 pairs | INTRUSION in InternVL (0.64; +0.63), the 32B (0.32; +0.33), the 7B (0.07; +0.06); none in Gemma | mention-only control | — | Replaces P21's unidentifiable material test |
| P24 (amendment 35) | 120 fresh grids; 18,000 rows per model | Text: FIELD REMOVES in InternVL (0.44 → 0.24; D +0.19 [+0.14, +0.23]) and Gemma (0.14 → 0.04; +0.10); a reduction, not removal. Images: Gemma NO DIFFERENCE. 7B: the opposite sign (0.13 → 0.25; D −0.12 [−0.15, −0.09]), INCONCLUSIVE by rule | mention-only control; moved feature (H35b) | InternVL image arm described (gate failed); 32B failed the development gate (not confirmed) | The interface effect does not generalize in direction |

GPU cost (measured): P22+P23 confirmation InternVL 1.4 h, Gemma 5.4 h, 7B 5.4 h (two jobs), 32B 5.9 h (P23 only);
P24 primary 1.9 h, secondary 1.5 h; development and gates about 5 h in all.

## 5. Not established

Natural scenes; additional language-model lineages (three failed the competence gate; Gemma is the only non-Qwen
language model); subspace or circuit localization of the pointer; a repair method; position-based addressing in Gemma;
whether the position/value split is a lineage property; why two-field answers raise the over-update in the 7B.

## 6. Holistic verdict

The upgrade adds a genuine advance: a test that separates position, name and value in a transplanted state, with a
consistent registered result in three of four models and a clear boundary (no transfer across layouts), plus a
within-item locus for composition failures replicated in three models. Claim precision, transparency and
reproducibility improved substantially.

8.5 is **not yet justified**; 8.0 is the honest overall rating. Against the scorecard's gates: contribution — met;
communication/reproduction — met (pending the final package rebuild); validity — bounded rather than resolved (whole-
residual patching; our own CLEVR shape confound); generalization — two held-out changes were evaluated, but one is a
boundary (scenes) and the model set has a single non-Qwen language model; evidence strength — the central position
result is split between the two primary models (InternVL yes, Gemma mixed), and the replication comes from two more
Qwen-based models, which a fresh adversarial reader would read as possible lineage specificity. That objection is the
main barrier to 8.5.

## 7. Next venue

DAS-style localization of the position pointer; a second non-Qwen backbone that passes the competence gate (to test
the lineage reading of the position/value split); natural-scene evaluation with independently annotated changes; scene
pairs without shape correspondence; multiple tag layouts per pair.
