# Three candidate directions (11 Oct 2026, 14:45 IST; written before re-reading NOVELTY_SPRINT, ESCAPE_SPRINT, RETHINK)

Context used: the upgrade plan, its experiment specification and scorecard, the 11 Oct review, PREREG amendments 30–32,
the current main.tex and the review's independent audit numbers. No new data.

## D1. Does the per-feature address transfer to rendered scenes, and what does it refer to?

Run the P19 interchange on fresh tagged CLEVR scene pairs with P19's frozen layers (InternVL 22, Gemma 37; 7B 22 and
32B 51 secondary). Objects are named by tags only. Source and target scenes have different layouts, so the object that
carries tag *m* sits at a different image position in the two scenes.

| Account | Prediction |
|---|---|
| Address = symbolic reference resolved in the target (tag/binding ID) | The target answers its own value at the object tagged *m* (E > 0) whatever the distance between the two scenes' *m* positions. |
| Address = image location carried from the source | Transfer falls with source–target distance of the *m* objects; answers go to the target object nearest the source's *m* position. |
| Content / letter copy | The target answers the source's value or the source letter's value in its own code book. |
| Grid-specific route | Positive control works but E ≈ 0 in scenes (domain boundary). |

Negative-result reading: with a working whole-copy positive control, E ≈ 0 is a boundary on configuration transfer.
Positive-control failure is inconclusive. The label-versus-location contrast costs no extra GPU time: it reuses the
same rows and CLEVR's pixel coordinates, but it is only informative if the "nearest object" differs from the tagged
object often enough (check this on metadata before any output).
Also: an identifiable one-feature intrusion arm (exchange shapes of q and b, ask q's colour; q, b, c with three
different colours) fixes P21's binary-material problem.

## D2. Where does the joint answer fail: retrieving two sources in one response, or forming a joint code?

P20a contrasts two separate queries with one nine-way query. A one-response, two-field answer (`colour=K; shape=M`) scored
by constrained greedy decoding lets us measure both features in the same response. Field order is counterbalanced, and
an intervention forces the first field.

| Account | Prediction |
|---|---|
| No entry for a recombined object: whole-object queries can only point to an original object | Two-field joint accuracy is near the both-right rate of separate queries and far above nine-way joint. Wrong nine-way answers are original tiles. |
| Sticky object pointer within a response | The second field copies the first field's source (carry-over). Forcing the first field to the *other* source's value drags the second field with it. |
| Interface/instruction only | A feature-explicit instruction closes most of the neutral two-field gap (the plan's D_split). |
| General incompetence | Readback and explicitly stated combinations fail too. |

Negative-result reading: if two-field joint accuracy ≈ nine-way joint, the deficit is not specific to the joint code,
and reading the second feature is itself impaired. If two-field ≈ separate, the deficit sits in mapping onto one
joint candidate. The forced-first-field arm is a causal test on the response, not on internal representations.

## D3. Does feature routing survive composed histories (held-out program length)?

Ask whether per-feature provenance is computed over 3- and 5-step histories (for example colour reaches q by b→x→q while
shape comes from c). Measure it behaviourally and by interchange from a 1-step source into multi-step targets, as P12's
rescue does.

| Account | Prediction |
|---|---|
| Per-feature address composed over steps | Multi-step split histories still follow each feature's provenance, above whole-object provenance. |
| Address from the last-mentioned operation | Answers follow the last clause/step that names q, not the composed provenance. |
| Address collapse with length | Answers turn stale as steps increase (P12/P13 pattern). Interchange from 1-step sources rescues them. |

Negative-result reading: P20b development already shows silent 3-step joint accuracy of 0.12–0.15, so a mostly stale
outcome is likely. That would add a length boundary rather than a new mechanism.

## Initial ranking (before the comparison against old memos)

1. **D1:** the only direction that tests mechanism transfer, with a built-in discriminator (label versus location)
   that grids cannot provide, because in grids the cell name, the location and the label coincide.
2. **D2:** cheap, and it resolves the P20a ambiguity the review flags first. The carry-over and forced-field tests are
   more discriminating than the plan's neutral-versus-explicit instruction contrast alone, which stays as a secondary estimand.
3. **D3:** low expected information given P20b and P12/P13. Keep as a later-paper item unless D1/D2 are infeasible.
