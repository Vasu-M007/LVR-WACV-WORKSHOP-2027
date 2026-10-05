# Novelty breakthrough sprint (6 Oct 2026, from ~01:15 IST)

**Contamination statement.** A clean room is not possible: the person running this sprint has the project's results in
working memory. What was enforced: the forbidden documents (paper, drafts, PROGRESS, CLEANROOM, INVESTIGATION, reports,
figures) were not opened during Phases I–II; only code infrastructure was read; every candidate below was judged
against external prior art opened for this sprint, and against our own data only in Phase III.

## Phase I-a. Literature that decides novelty (opened for this sprint)

| Paper (version) | Task / modality | Update? | Address vs payload separated? | Causal? | Failures? | Established | Missing |
|---|---|---|---|---|---|---|---|
| Prakash et al., *LMs use Lookbacks to Track Beliefs* (2505.14685 v3, Feb 2026) | ToM stories, text | yes (state changes) | **yes**: "address copy" at the recalled token, "pointer" at the lookback token, "payload" fetched; patching the pointer redirects retrieval to the counterfactual state's payload | interchange interventions | no (80 correct items) | pointer/payload recombination in text | images; failures; computed (not copied) pointers |
| Assouel et al., *Visual symbolic mechanisms* (2506.15871 v2, Dec 2025) | static 2×2/3×3 grids of coloured shapes, PUG, COCO; Qwen2-VL, Qwen2.5-VL 3B/7B/32B, LLaVA | **no** (static scenes) | **yes**: content-independent position IDs; ID-retrieval (L12–16), ID-selection (L18–19), feature-retrieval heads (L20–27); patching position IDs steers which object's colour is retrieved | patching, CMA | binding errors traced to the mechanism | spatial-index → feature retrieval in VLMs | updates/transformations; computed indices |
| Oh & Demberg (2606.08644 v2, Sep 2026) | entity tracking, text, Gemma/Llama | one update | binding propagated, used at query | yes | no | retrieval-conditioned rebinding | images, failures, multiple updates |
| Biran et al., *Hopping Too Late* (2406.12775, EMNLP 2024) | two-hop factual queries, text | no | bridge entity (hop 1) vs fact (hop 2) | **back-patching** later→earlier layer fixes up to 66% of failures | yes | latent composition fails because hop 1 resolves too late | in-context computation; images |
| Venhoff et al., *Too Late to Recall* (2512.03276, Dec 2025) | entity in image → parametric fact; 14 VLMs | no | entity representation vs recall | patching, entity-representation transplant | yes | VLMs resolve the visual first hop too late for parametric recall | in-context state; computed (not perceived) first hop |
| FlipSet, *Egocentric bias in VLMs* (2602.15892 v2, CogSci 2026) | 180° perspective taking, 103 VLMs | rotation | components tested separately | no (behaviour) | ~75% of errors reproduce the camera view | components succeed in isolation, composition fails | mechanism |
| Wang et al., *Readable Yet Unpredictable* (2606.07641) | rotated strings/images | rotation | no | correlational, one model | yes | fallback to original | causal account, where-vs-what |
| MindEdit-Bench (2607.00491) | object edits in photos, 15 VLMs | edits | no | no | yes | fallback on hard visibility edits | mechanism |
| WM-VLM (2609.34826) | trained world-model branch for mental rotation | rotation | no | ablation of generated states | — | trained intermediate visual states help | untrained models' internal computation |
| (in bib, verified 4–5 Oct) Feng & Steinhardt binding IDs; Tang et al.; Li–Guo–Andreas; Wong et al. (decide in content space, bind to option symbol late); Testa et al. (vision enters MC video QA at the options); Kang et al. (linear spatial IDs) | | | | | | | |

**Searches run (conceptual, not exact phrase):** arXiv API for back-patching / latent multi-hop with vision; VLM mental
rotation / spatial transformation (24 hits, all behavioural or training methods; none asks for the source coordinate of
a transformed cell with a causal analysis).

## Phase I-b. Hypotheses (clean room)

Flags: O = outside dynamic state tracking, C = causal mechanism, M = multimodal-specific, R = reconciles a contradiction.

| # | Flags | Question (why it matters) | Closest prior | Gap | Falsifier | Minimum experiment | Strongest confound | Causal intervention | Info gain | GPU | Risk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | C | Are address and payload independently recombinable after an update (payload_B[address_A])? | Prakash lookbacks (text); Assouel (static VLM) | computed addresses, images | whole-answer copying | 2-source factorial patching | token misalignment of state patches | interchange at question + state positions | low (prior art) | 3 h | med |
| H2 | C,M | Can a VLM name the **source cell** of a transformed tile when it cannot report its content? (where vs what) | FlipSet (components vs composition, behaviour); Biran/Venhoff (late hop, other tasks) | in-context computed address vs in-context lookup, matched items, text vs image | coordinate accuracy ≈ payload accuracy with the same error pattern | coordinate task vs payload task on identical items | cell-code surface copying (identity answer) | input intervention (H5) + back-patching (H3) | **high** | 2 h | low |
| H3 | C | If the source is computed, is it computed **too late** for the lookup? | Biran (text factual), Venhoff (VLM factual) | in-context, dynamic | back-patching gives no rescue beyond controls | back-patch later question states into earlier layers on failing items | perturbation rescues by chance | self back-patching vs donor control | high if H2 positive | 3 h | med |
| H4 | C | Does the position of the answer interface (code list) decide which value wins? | Wong et al.; Testa et al.; MCQ order effects | state tracking, stale competition | no change in stale share across orders | code list after question / before operations | token-distance effects | input order (+ knockout) | med | 1 h | low |
| H5 | C | Does stating the source cell explicitly remove stale answers? (address computation vs a default bound to the queried cell) | repaint-type explicit updates | address (not value) stated | stale persists with correct hint | correct vs wrong vs no hint | hint read as a readback cue | input intervention | high (discriminates) | 0.5 h | low |
| H6 | — | Temporal provenance: does the model confuse old vs new value of the same slot? | Recompute-or-Reuse; proactive interference | — | explicit new values are followed | repaint vs swap | — | — | low (likely answered by explicit-update data) | 0.5 h | low |
| H7 | O,M | Does vision-encoder position anchoring make "what is at p" over-retrievable? | Cui 2026 | — | scrambling position embeddings leaves errors unchanged | position-ID perturbation | breaks perception | embedding intervention | med | 3 h | high |
| H8 | O,M | Do answer options rendered as image swatches move vision into the option tokens? | Testa | images as options | no change | swatch vs text options | layout | input | low–med | 1 h | med |
| H9 | O,M | Does image-token count per object scale binding errors? | Campbell binding problem | causal resolution sweep | flat | resolution sweep | perception | input | low | 1 h | low |
| H10 | O,R | CoT helps discrete states, hurts continuous perception (Kancheti vs MET-Bench) | Kancheti 2026 | hidden variable | same sign | matched tasks | difficulty | — | med | 3 h | med |
| H11 | O,R | LVR latents removable on static benchmarks, needed when the image is unavailable (Silence vs Park) | Park 2026 | constructed states | — | LVR checkpoints | custom decoding | KV removal | high | 4 h+ | high |
| H12 | O,M,R | FastV-style pruning works on static tasks but breaks tasks needing late re-reads (pruning vs VAB) | VAB, FastV | task-dependent depth | uniform degradation | prune image tokens after layer k | token selection | pruning | med | 2 h | med |
| H13 | C,M | Are lookup heads shared between text and image states? | Li et al. retrieval heads | causal transfer | no transfer | head knockout transfer | head selection | head knockout | low (known from our data) | — | — |
| H14 | M,R | Is an explicit (wrong) final-state image followed over the text operations? | DeepEyes-style tools | provenance across modalities | ignored | correct/wrong render | two-image confusion | input | med | 1 h | med |
| H15 | O,R | Are egocentric errors (FlipSet) default-coordinate errors? | FlipSet | mechanism | — | perspective version of H2 | — | — | med | 3 h | high |
| H16 | C | Is the option letter bound late, separately from content (decide-then-bind) in state tracking? | Wong et al. | — | — | letter-only patching | — | interchange | low | 2 h | med |

Ranking (information gain × novelty after collision × cost): **H2+H5**, **H3** (conditional on H2), **H4**, H14, H12,
H10, H1, H11, H7, H8, H15, H9, H16, H6, H13.

**Why H1 is rejected before data:** the factorization itself is shown causally in text (Prakash: pointer patched,
payload fetched at the new location) and for VLM spatial indices on static 3×3 grids in the same model family we use
(Assouel). A 2-source factorial on updated grids would at best show the same recombination with a computed index:
"Prakash/Assouel applied to updates" (fails G1 and stop-condition 7). Kept only as a kill test if H2 needs one.

**Why H6 is deprioritised:** an explicit statement of the new value of a slot is a different cue; whether models follow
it is answered by explicit-update data (Phase III check).

## Phase II. Three candidates and their novelty proof obligations

**C1 = H2 + H5: "knowing where, answering what is there."**
- PRIOR WORK ALREADY KNOWS: VLMs fail to predict transformed states and fall back to the original (Wang; MindEdit;
  FlipSet's 75% camera-view errors); components can succeed in isolation while composition fails (FlipSet, behaviour);
  pointer/payload retrieval exists (Prakash, Assouel).
- WE WOULD NEED TO ESTABLISH: (A) on identical items, the source cell is reported correctly far more often than the
  content, in models of different families, with text and image states; (B) the content errors on items whose source
  is reported correctly are identity (stale) errors, not random; (C) supplying the source cell as text removes the
  stale errors (the bottleneck is composing a computed address with the lookup), while a wrong hint is followed.
- IF NOT: if coordinate accuracy ≈ content accuracy with identity errors in both, the failure is in computing the
  update, and C1 adds only a cleaner behavioural test of a known default (incremental).

**C2 = H3: "the address arrives too late."**
- PRIOR WORK ALREADY KNOWS: late first hops cause latent two-hop failures (Biran, text factual; Venhoff, VLM factual
  recall), and back-patching rescues some.
- WE WOULD NEED TO ESTABLISH: (A) on failing items whose source the model can name, injecting the item's own later
  question state into earlier layers turns stale answers into correct ones above a donor control; (B) the rescue depends
  on the source layer being late enough (dose over layer pairs fixed in advance); (C) it holds with image states.
- IF NOT: "Biran for grids" at best; with no rescue, the address is not computed silently at all.

**C3 = H4: "the answer interface decides the winner."**
- PRIOR WORK ALREADY KNOWS: MC answers are decided in content space and bound late (Wong); visual information enters
  at the options (Testa); option-order biases.
- WE WOULD NEED TO ESTABLISH: (A) moving only the code list (same tokens) changes the stale share by a large,
  replicated amount; (B) the shift is specific to items needing an update (not readback); (C) it changes which route
  carries the stale answer (knockout), not only accuracy.
- IF NOT: a format effect; reported, not claimed as novelty.

## Running log
- 01:40 IST: P14 script (`experiments/phase2/p14_compose.py`) written; smoke test passed; InternVL pilot on practice
  grids 960–979 running (not used for claims).

## Phase III. What our existing data already answer (opened only now)
- **H1 factorization:** P12 (Amendments 22–23) already contains the informative cell of the factorial: the question state
  of a source on another grid makes the target answer with *its own* colour in the source's answer cell (address from
  A, payload from the target), against content, letter and list-position predictions; labelled text in all four models,
  InternVL's image arm; fails in the 7B and Gemma image arms (the colour also transfers). The remaining cell (payload
  from a third grid via state patching) would show where the payload lives; with Prakash and Assouel it is incremental.
  **Not run.**
- **H6 provenance:** P8 (repaints that state the new colour) rarely produce stale answers in all four models: when the
  new value of a slot is explicit, old-vs-new is resolved. The failure is not a provenance conflict about values. **Not run.**
- **H4 interface:** colour-word answers exist (P1, P13); P11a shows the code list reads the entries. P14 adds the two
  untested orders (question first; code list before the operations).
- **H2/H5:** no existing data; P14 is new. **H3 back-patching:** gated on H14a (Amendment 26).

## Checkpoint 1 (~02:45 IST)
1. Believe: in text the default sits in computing the source (pilot: identity answers in the coordinate task, hint
   repairs almost fully); with images there is a second, location-bound default.
2. Falsifier: coordinate accuracy ≫ payload in text (then the default is in using the source); no image–text difference
   under the hint; knockout of the queried patches not raising hint accuracy.
3. Most dangerous prior work: Assouel et al. (position-ID retrieval would predict that a named location retrieves its own
   features; the image result could be "two location mentions compete", a direct consequence of their mechanism).
4. Informative or supportive? The coordinate task can contradict the current paper (if where ≫ what); the hint knockout
   can fail. Both are worth the GPU time.
5. Different hypothesis to test instead: H14 (wrong render images) and H12 (pruning) are the best non-state-tracking
   alternatives; not run unless P14 yields nothing.

---------------------------------------------------------------------------------------------------------------------
# FINAL RESEARCH MEMO (6 Oct 2026, ~05:15 IST)

All P14 numbers: registered tests of Amendment 26, fresh grids 520–579, four models, families pooled unless stated,
grid bootstrap 95% intervals (`results/p14_report.txt`, `results/p14_registered.json`). Validity: an independent
validator (`analysis/p14_validate.py`) rebuilt every item's answers from the generator and re-scored all 4 × 31,680 rows
(0 mismatches), confirmed completeness, prefills, option mass and readback (0.91–1.00): ALL CHECKS PASS. One
implementation error occurred and is disclosed in the registration log (corrupted prefill in three jobs; those runs
are discarded and were rerun unchanged). Model order below: InternVL / 7B / Gemma / 32B.

## 1. New literature map (only papers that move the novelty line)
- Prakash et al., *Lookbacks* (2505.14685 v3): pointer/address/payload in text; patching the pointer fetches the
  payload at the new location. Correct items only.
- Assouel et al., *Visual symbolic mechanisms* (2506.15871 v2): content-independent spatial position IDs in VLMs
  (Qwen2.5-VL 7B/32B among seven), on static 3×3 grids; ID-retrieval, ID-selection, feature-retrieval heads; patching
  IDs steers which object's feature is retrieved.
- Oh & Demberg (2606.08644 v2): retrieval-conditioned rebinding, text, one update, causal.
- Biran et al., *Hopping Too Late* (EMNLP 2024) and Venhoff et al., *Too Late to Recall* (2512.03276): late first hops
  break latent two-hop composition (text factual; VLM factual recall); back-patching rescues some failures.
- FlipSet (2602.15892 v2): components succeed alone, composition fails; ~75% of errors reproduce the camera view
  (behaviour only).
- Wang et al. (2606.07641), MindEdit-Bench (2607.00491): fallback to the original under rotation / photo edits.

## 2. Novelty collision table
| Candidate | Prior paper | Overlap | Remaining gap | Verdict |
|---|---|---|---|---|
| Address × payload factorization | Prakash; Assouel; our P12 | pointer/payload recombination (text); spatial-ID → feature (static VLM); computed address from another grid recombined with the target's colours (P12) | only "where the payload lives" | **already known / incremental — not run** |
| Where vs what (source-coordinate task) | FlipSet; Biran/Venhoff | composition failures; late hops | in-context source computation vs lookup, same items, text vs image | **run; result is a refinement, not a new phenomenon** |
| Explicit source (hint) + knockout | Assouel (retrieval by location) | named location retrieves its own feature | resistance of that retrieval to a stated redirection, by format | **run; new measurement, mechanism largely predicted by Assouel** |
| Address arrives too late (back-patching) | Biran; Venhoff | method and claim | in-context | **not run: registered gate not met** |
| Answer-interface timing | Wong; Testa; MCQ order effects | format effects | — | **run; no consistent effect — discard** |
| Temporal provenance | Recompute-or-Reuse; our repaints (P8) | explicit new values resolved | — | **already answered — not run** |

## 3. Top 3 new hypotheses (as registered)
C1 where vs what + explicit source; C2 too-late composition (gated); C3 interface position. Proof obligations in
Phase II above.

## 4. Experimental results (registered, Amendment 26)
- **H14a where vs what** (coord − payload accuracy): text +0.074, +0.142, +0.062, +0.092; image +0.080, +0.233,
  +0.196, +0.161 (all intervals > 0). Coordinate accuracy itself is low: text 0.28 / 0.19 / 0.36 / 0.41, image 0.27 /
  0.27 / 0.40 / 0.41 (payload: text 0.20 / 0.05 / 0.29 / 0.32). Largest dissociation: one swap with images (source named
  0.71 / 0.77 / 0.93 / 0.97 vs colour 0.47 / 0.14 / 0.64 / 0.68; per-family, secondary).
- **H14b identity default in the source answer:** text +0.259, +0.065, +0.197 pass, 32B +0.002 fails; image +0.070,
  +0.056, +0.073 pass, 32B −0.062 fails. **3 of 4 models; not general.**
- **H14c explicit source:** hint − payload text +0.768, +0.526, +0.351, +0.674; image +0.302, +0.160, +0.326, +0.582;
  wrong source followed text 0.95 / 0.62 / 0.61 / 0.99, image 0.47 / 0.24 / 0.42 / 0.80 (chance 0.11). **Passes in all
  eight arms.** Hint accuracy: text 0.97 / 0.57 / 0.64 / 0.99; image 0.50 / 0.20 / 0.53 / 0.83; readback of the same
  source cell: text 1.00 everywhere, image 0.95 / 0.91 / 0.92 / 1.00.
- **H14d image-specific residual** [(readback − hint) image − text]: +0.42, +0.29, +0.03 (fails), +0.15. **3 of 4.**
- **H14e the queried image entry competes with a stated source** (hint, queried entry vs control entry hidden from the
  read-out, images): +0.056, +0.039, +0.121, 32B −0.001 (fails; positive control passes); stale answers removed
  +0.19, +0.17, +0.30, +0.01. **3 of 4.** In text (reported, not a registered image claim): +0.20 (7B) and +0.28 (Gemma);
  InternVL and the 32B are at ceiling under the hint.
- **H14f interface position:** effects in both directions (InternVL: more stale answers with either move, +0.07 to
  +0.12; the 7B's images and the 32B's images: fewer, −0.03 to −0.04; Gemma: question-first +0.06 to +0.08; the rest
  null). **No consistent effect.**
- Back-patching: **not run** (registered gate: H14a > +0.15 in text in ≥2 models; observed maximum +0.142).

## 5. Falsification results (what did not work)
- "The model computes where but fails at what" (the premise of C2): **false in text.** Naming the source is only
  0.06–0.14 better than the colour, and source accuracy is 0.19–0.41. The failure is mostly upstream, in computing where.
- "The default is image-specific": **false as stated.** In the 7B and Gemma the queried text line also competes with a
  stated source (knockout +0.20, +0.28); the image gap fails in Gemma (H14d).
- "An identity default in every model": the 32B's wrong source answers are not the queried cell (H14b fails both formats).
- "Interface timing decides the winner": no consistent sign across models.
- Exploratory: within items, getting the source right barely predicts getting the colour right (e.g. one swap, image:
  colour 0.16 vs 0.09 in the 7B; text, one swap: 0.82 vs 0.91 in the 32B). Not a claim.

## 6. Strongest new discovery (one paragraph)
When a VLM is told in the prompt exactly where the queried tile came from, and can read that cell's colour almost
perfectly when asked about it directly (0.91–1.00), it still often answers with the queried cell's own colour if the
state is an image (correct 0.20–0.83 against readback 0.91–1.00; in 3 of 4 models the loss is larger than with text),
and hiding the queried cell's own patches from the answer positions raises accuracy and removes stale answers (3 of 4
models). The location named in the question anchors the lookup, and a stated redirection only partly overrides it.

## 7. Why this is not already known — and why it may be
Not shown before: Assouel et al. study static scenes with no redirection; Prakash et al. patch a pointer in text,
where (consistent with our text results in InternVL and the 32B, 0.97–0.99) redirection works; FlipSet and MindEdit
are behavioural without a stated source or a knockout. **But** the mechanism is what Assouel's position-ID retrieval
predicts: the question names cell q, retrieval by q's spatial index returns q's feature, and a textual "it came from
y" is a weaker cue than the index. The finding is a new measurement of how strongly that retrieval resists
redirection, by format and model, not a new mechanism.

## 8. Causal evidence (what the interventions establish)
- Input intervention (stating the correct or a wrong source): the stated source changes answers in every arm (H14c),
  so the computation can use an explicit address; how much it uses it depends on format and model.
- Attention knockout under the stated source: hiding the queried cell's own entry from the code list, question and
  answer positions, against a size-matched control cell, raises accuracy and removes stale answers (images, 3 of 4).
  This identifies the queried entry's route to the answer as a cause of the residual stale answers. It does not identify
  heads, a variable, or why images resist more. Positive control: hiding the stated source's entry lowers accuracy in
  every arm, to 0.02–0.13 (from 0.20–0.99), except the 32B's images (0.83 to 0.58: that model also reaches the source
  by another route).
- The coordinate task is behavioural (no intervention); its identity errors show the default in the source answer
  itself (3 of 4), without any colour retrieval.

## 9. Generality
Models: InternVL3.5-8B, Qwen2.5-VL-7B, Gemma-3-27B (non-Qwen), Qwen2.5-VL-32B. Formats: labelled text and image.
Tasks: one swap, three swaps, eight global operations. Holds in all 4: where > what (small), explicit source helps,
wrong source followed above chance. Holds in 3 of 4: identity default in the source answer (not the 32B); larger
image loss under a stated source (not Gemma); queried-patch competition (not the 32B). Fails or mixed: interface
timing. Synthetic grids only; no LVR-trained model.

## 10. Claims we are forbidden to make
- that address/payload factorization is new, or that we show it beyond P12;
- that models compute the source but fail to use it ("too late", "knowing where") — false in text, untested causally;
- that the stale default is image-specific, or present in all four models' source answers;
- that answer-interface timing changes which pathway wins;
- that a stated source and the internal address are the same variable, or that the knockout localises a circuit;
- that the failure is a temporal-provenance conflict;
- "novel mechanism" for the redirection result (Assouel predicts it).

## 11. New paper thesis
- Conservative: silent update failures in VLMs are mostly failures to compute where the queried content came from;
  the default is the queried location itself, visible even when the model is asked for the source cell directly
  (3 of 4 models), and a stated source repairs most text answers.
- Balanced: the above, plus: the queried location's own entry keeps competing with any redirection, and image states
  resist an explicit redirection more than text states (3 of 4 models, causal knockout).
- Ambitious: VLM state tracking is governed by a location-anchored retrieval default that neither a computed nor a
  stated address fully overrides.
**Chosen: conservative** for the paper (the balanced result goes in as a qualified secondary finding; the ambitious
thesis is not supported in InternVL's and the 32B's text arms, and its mechanism is not new).

## 12. Reviewer attack (five strongest novelty objections)
1. "The source-cell task just shows the model can't do the update — already the paper's claim and Tang/Li-Guo-Andreas'."
2. "The hint result is Assouel's position-ID retrieval: the question names q, so q's features come back."
3. "Text hints are followed in two of four models' text arms; the 'image resists redirection' story is model-specific."
4. "Knockout of the queried entry trivially removes stale answers (P3c/P13 again)."
5. "Interface timing is a format effect, and inconsistent."

## 13. Responses (established evidence only)
1. Agreed in substance: P14 confirms the default lies upstream and adds a payload-free test (identity in source answers,
   3 of 4). We claim no more.
2. Agreed that the mechanism is predicted; the contribution is the measurement: readback of the source is 0.91–1.00
   while the hinted answer is 0.20–0.83 with images, and the knockout shows the queried entry is the competitor.
3. Correct; we state it for 3 of 4 models and report the text-arm competition in the 7B and Gemma.
4. Under the hint the comparison is accuracy (+0.04 to +0.12) against a size-matched control entry, with a positive
   control; still a coarse intervention, stated as such.
5. Agreed; reported as null/mixed.

## 14. Paper changes (proposed; not applied — your decision at 10:00)
- None to the title, abstract, contributions or central claim.
- Optional, supplement: a P14 paragraph and table (source-cell task, hints, knockouts, interface), with the integrity note.
- Optional, main text (needs ~3 lines of space): one sentence in §5.3 — "asked directly for the cell a tile came from,
  three of four models give the queried cell itself, and a stated source repairs most text answers but fewer image
  answers, where the queried cell's own patches compete (supplement)."
- Registration table: rows 26 and the integrity note.

## 15. Final verdict
**NO NOVELTY INCREASE — KEEP CURRENT PAPER.**
The sprint produced one valid, replicated (3 of 4 models), causally supported new measurement — stated redirections
only partly override the queried location's own image entry — but it fails stop-condition 7: its mechanism is a
reasonable consequence of Assouel et al.'s position-ID retrieval, and its strongest form is model-specific. The
candidate that could have changed the paper's claim ("models know where but not what") was falsified in text. Under
the sprint's own rules this is not a novelty increase.
