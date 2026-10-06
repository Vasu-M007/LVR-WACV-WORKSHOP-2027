# Novelty positioning audit (Tue 6 Oct 2026, late evening IST)

Input: an external "novelty positioning + literature reframing" workflow. Output: what of it was used, the
collision audit it asked for, the claim labels, and the resulting paper framing (applied to `paper/main.tex`).
Labels: [B] behavioural, [C] causal (intervention), [I] inferred, [S] speculative synthesis.

## 1. Was the workflow viable?
Used, because each step could change what the paper claims:
- opening the named "most dangerous" papers and asking what each predicts for P15 (all 13 exist; see section 3);
- labelling every claim [B]/[C]/[I]/[S] and keeping [I]/[S] out of the abstract and contributions;
- changing the unit of analysis from "binding" to "the grain at which a silent update acts";
- auditing the name ("feature-blind" is out: the registered narrowing rule already requires "over-update");
- testing, not asserting, that stale answers and over-updates come from one step (an exploratory reanalysis plus one
  registered experiment, P16, chosen because its outcome changes a claim from [I] to [C] or removes it).
Not used:
- the 20-section memo: it repeats the escape-sprint memo (`docs/ESCAPE_SPRINT.md`);
- 0-5 novelty scores: no reader can check them;
- searching 15 venues by name: replaced by searches by concept family;
- new names such as "intervention-granularity mismatch" or "collateral transfer": they rename the measured quantity.
  "Over-update" is defined by a measurement (the partner's value for the untouched feature), was registered, and pairs
  with "stale" (under-update).

## 2. What is already known (not claimed as new)
Feature binding failures in VLMs (Campbell et al. NeurIPS 2024; Savietto et al. 2602.07025), copying an attribute from
another instance in static scenes (Xu et al. 2608.16805, behaviour only), binding/position/spatial IDs (Feng &
Steinhardt ICLR 2024; Dai et al. EMNLP 2024; Saravanan et al. CVPRW 2025; Assouel et al. 2506.15871; Kang et al. ICLR
2026), retrieval-time rebinding for swaps in text LLMs (Oh & Demberg 2606.08644), non-incremental tracking (Tang et
al. ICML 2026), stale values under overwrites in text LLMs (Guo et al. 2609.38866), serial pointing removes binding
errors (Haputhanthri et al. 2605.25427), binding information in ViTs (Huang et al. ICML 2026).

## 3. Collision table (opened; prediction for P15 = exchange one feature of two objects, ask the other feature)
| Paper | Shows | State | One feature moved, other kept? | Causal | VLMs | Predicts for P15 | Threat |
|---|---|---|---|---|---|---|---|
| Feng & Steinhardt 2024 | binding IDs entity-attribute | static | no | yes | no (text) | undetermined (an ID per entity: leak if the swap remaps IDs; none if it re-binds the attribute) | yellow |
| Dai et al. 2024; Dai et al. ACL 2026 (2604.19052) | ordering IDs; entity-relation "cells" | static | no | yes | no | relation-specific cells suggest no leak | yellow |
| Saravanan et al. 2025 | binding IDs shared by image tokens and mentions | static | no | yes | yes | undetermined | yellow |
| Assouel et al. 2025; Kang et al. 2026 | position / spatial IDs carry retrieval | static (Kang: video temporal IDs) | no | yes | yes | position retrieval returns the whole object, but no update tested | yellow |
| Oh & Demberg 2026 | swap applied at retrieval by remapping binding IDs | evolving | no (one attribute per box) | yes | no | grain undetermined | yellow |
| Tang et al. 2026 | aggregation at the query; REMOVE tag | evolving | no | yes | no | none | green |
| Guo et al. 2026 | stale binding, attention drift | overwrites | no (independent variables) | yes | no | stale only | green |
| Campbell et al. 2024; Savietto et al. 2026 | static binding failures, concept geometry | static | no | Savietto: steering | yes | not an update | green |
| Xu et al. 2026 (InstaBind-Lite) | answer copied from another same-class instance | static | no | no | yes | closest static analogue; ours occurs with correct readback, created by the update | yellow |
| Haputhanthri et al. 2026 | pointing fixes binding errors | static | no | yes | yes | none | green |
No paper found tests an instructed exchange of one feature between in-context objects, or reports the partner's
untouched feature being read. Knowledge-editing "ripple effects" concern stored facts, not in-context exchanges.

## 4. Claims and labels (as now in the paper)
- [B] After a one-feature exchange, all four models report the partner's value for the untouched feature far above
  bystanders (grid text 0.40-0.58; boxes 0.37-0.61; framed photos 0.29-0.50 text, 0.09-0.40 image).
- [B] They read the state back (0.89-1.00) and state the rule (0.94-1.00); mention-only gives no leak (<= 0.002).
- [C] Hiding the partner's entry from the read-out removes it (0.53-0.73 -> 0.00-0.04), with a positive control.
- [B, exploratory] On the same item, over-update follows a correct moved feature (0.44-0.79) and is rare when the moved
  feature is stale (0.00-0.15).
- [C] The question about the untouched feature carries the partner's address (P16, all four models, text).
- [I] The update changes which original object is read; its grain can be coarser than the instruction.
- [S, not claimed] A discrete object-level state variable; "the same circuit" for stale and over-update.

## 5. Strongest defensible sentences
- Novelty: "When told to exchange only one feature of two objects, four VLMs report the partner's value for the feature
  that did not move far above any other value, in grids, a text box task and framed photographs, although they read the
  state back and state the rule correctly; hiding the partner's entry removes it." The gap filled: prior binding and
  update accounts were tested on static scenes or one-attribute entities, so they do not fix the grain of an update.
- Generalisation: across four models (three Qwen-based language models, one Gemma), two representations (text and
  image), three task families (grid tiles, boxes in text, photos in frames) and natural photographs as content. Not
  across: possessions (3 of 4 do not leak; the 7B does), and the strong "feature-blind" size (fails in the 32B grid text
  and most image arms).

## 6. Must not claim
"feature-blind" in general; "whole-object update"; "object-level representation" or "object files" in the model;
"first", "previously unknown", "not studied before"; "the same circuit"; "new mechanism"; that larger models are
immune (they are partly selective); that possessions are a clean boundary.

## 7. Stale + over-update: unified?
Evidence before P16: stale = default address [C, P12]; over-update needs the partner's entry [C, P15]; same-item
coupling [B, exploratory]. Together: one step, choosing which original object to read, explains both [I].
P16 (Amendment 28, registered before data): copy the question state of a one-feature exchange, asked about the
untouched feature, into a target on another grid. If it carries the partner's address, the over-update uses the same
address as the stale analysis [C]. Result: see section 9.

## 8. Hostile review and response
Attack: "This is known binding failure / spatial-ID retrieval applied to a new item type." Response: static binding is
intact here (readback, probe), so it is not a perceptual binding failure; position-ID accounts are static and do not
say what an instructed change does; the only update account (Oh & Demberg) has one attribute per entity, so its grain
is open, and feature-level re-binding predicts no leak. The result fixes the grain, is registered, holds in three task
families and four models, and is causally tied to the partner's entry. Concession: it is an extension of the address
account, not a new mechanism, and its size varies by model.

## 9. P16 outcome (Amendment 28; registered 22:55 IST, first data 22:56:35; validator 0 errors, 78,720 rows)
All registered tests pass in all four models (positive control passes in all four; layer 0 changes no answer).
At the window layer where H28a peaks (InternVL 0.69 depth, 7B 0.79, Gemma 0.60, 32B 0.80):
| | InternVL | 7B | Gemma | 32B |
|---|---|---|---|---|
| PC whole-tile source | +0.35 | +0.50 | +0.61 | +0.73 |
| H28a one-feature source (untouched question) - control | +0.23 | +0.45 | +0.40 | +0.38 |
| H28b address - content (over-updating sources) | +0.42 | +0.54 | +0.52 | +0.57 |
| H28c over-updating - correct sources | +0.28 | +0.36 | +0.48 | +0.42 |
| over-updating sources vs feature-really-moved sources | +0.44 vs +0.40 | +0.65 vs +0.68 | +0.59 vs +0.68 | +0.63 vs +0.68 |
Reading: the question of an over-updating item carries the partner cell's address, as strongly as an item whose
feature really moved, and not the partner's value; the item's outcome is already in the question state. The link
between stale answers and over-updates is now [C] (same address variable, same depth window as P12), in text grids.
Still [I]: "the update changes which object is read" as a general principle; still not claimed: a circuit.
Also seen: correctly answering one-feature sources still carry some partner address (+0.11 to +0.29).

## 10. Verdict
MODERATE NOVELTY INCREASE, stronger than at the end of the escape sprint: the over-update is now tied causally to
the same address as stale answers (P16), so the paper's two errors are one finding rather than a bolt-on. Gap (a):
grain of silent updates undetermined by prior work; result (b): over-update, registered; more than a task (c):
knockout, probe, interchange; generalisation (d): three task families, two representations, four models. Not MAJOR:
an extension of the address account, P16 in text grids only, strong form not general.
