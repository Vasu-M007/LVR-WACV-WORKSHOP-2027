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
