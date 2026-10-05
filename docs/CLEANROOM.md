# Clean-room sprint (5–7 Oct 2026): is there a better paper than ours?

**Contamination statement.** A true clean room was not possible: the person running this sprint had the whole project
in working memory from the previous days. Mitigation: the literature search and hypothesis generation below were done
before opening any project file for this sprint, every candidate was scored on external criteria (prior-art collision,
causal testability, generality, LVR relevance), and the current paper is compared only in section 5.

## 1. Frontier map (what the 2026 literature has and has not settled)

Opened and read for this sprint (in addition to the 34 papers in `INVESTIGATION.md`, which was not reopened):

| Area | Paper (opened) | What it settles | What it leaves open |
|---|---|---|---|
| LVR methods | Li et al., Latent Visual Reasoning (ICLR 2026, 2509.24251); Monet (2511.21395); DeepLatent (2606.00562); LaViT, CoVT, Mirage, Latent Sketchpad (cited in surveys) | Training models to emit continuous visual latents gives gains on perception benchmarks | Whether gains come from latent *state*, or from training shaping perception |
| LVR diagnostics | Li et al., Imagination Helps… Not Yet in Latent Space (ICML 2026, 2602.22766 v3): latents barely depend on input, replacing them barely changes answers (V*, HR-Bench, BLINK, STARE, Jigsaw…) | Latents are weakly used | Never tests whether answers re-read the original image |
| | Zhang et al., Visual Latents Know More Than They Say (2605.02735): attention drifts to input visual tokens; "shortcut reliance on direct visual input" (correlational) | Shortcut to the image is suspected | No causal test of the shortcut; static tasks only |
| | Zhu et al., LVR in Silence (2605.18641): replacing latents by noise or removing them costs little; latents are a training scaffold | Latents unnecessary at inference on static benchmarks | All benchmarks have the answer visible in the image |
| | Park et al., Reason Through the Latent! (2609.06746 v3): replacing latents with the image context intact changes nothing; removing the image KV cache before decoding makes the recurrent state necessary (CVRR) | **Causal**: the image route makes latents redundant | Static benchmarks (V*, MMVP, BLINK, MME-RW); no transformed-state tasks |
| | ReaLVR (2609.34563): latents barely respond to answer-changing image edits | Latent evidence-credit gap | Static edits, not transformations |
| | Guo et al., Beyond Visual Memory (2606.01287); Viveiros et al. (2605.18445) | Visual-memory account of latents fails | — |
| Imagination / transformation | Wang et al., Readable Yet Unpredictable (2606.07641): 9 VLMs read original and rotated text/images but predict the rotated outcome near 0%; outputs "fall back" to the original string; late-layer readout selection failure (hidden-state distance, logit lens, attention; one model) | **The fallback-to-visible phenomenon exists for rotation** | Correlational, one model, one transformation; no causal account |
| | MindEdit-Bench (2607.00491): counterfactual object moves in photos; VLMs 8–31% vs humans 81–97%; "fallback behaviour" on visibility edits | Fallback in natural scenes | No mechanism |
| | TransformEval (OpenReview up2LD7vVdW): VLMs infer transformations better than they predict outcomes (opposite to humans) | Forward < inverse asymmetry | No explanation beyond "pattern matching" |
| | STARE (ICLR 2026, 2506.04633); Hyperphantasia (NeurIPS 2025, 2507.11932); ImagineBench (ARR 2026) | Mental simulation is poor | Benchmarks only |
| Reasoning text | Kancheti et al. (2604.16060): CoT degrades spatial reasoning in 17 models (text priors); Recompute or Reuse (2608.01930): stale earlier CoT reused | CoT can hurt / be reused | When CoT helps vs hurts |
| Visual access | Osaka et al., Visual Access Boundaries (2607.12815); FastV-style pruning; "When Text Matters" pruning principles (2609.34861) | Image access needed only up to a depth; pruning fails on reasoning-heavy tasks | What sets the depth |
| Entity tracking | Oh & Demberg (2606.08644 v2); Tang et al. (ICML 2026) | Text LMs remap at retrieval, aggregate at the query | Images; failures |

**Unresolved questions (Oct 2026).** (1) Why do VLMs fail to answer about states they must construct, while they
read the same states perfectly when shown — and is it one mechanism across transformation types? (2) Are LVR latents
unnecessary because the answer is visible in the input (static benchmarks) — what happens when it is not? (3) When a
model holds both an original state and an explicit updated state, which does the answer read, and why? (4) When does
written reasoning help (constructed discrete states) and when does it hurt (continuous perception)?

## 2. Contradiction map and hidden variables

| Contradiction | Side A | Side B | Candidate hidden variable |
|---|---|---|---|
| Latents help vs are removable | LVR, Monet, DeepLatent report gains | Silence, Imagination, Park: removable | **Is the answer visible in the input?** All diagnostic benchmarks are static; **is the original image reachable at decode?** (Park) |
| Models read transformed content vs cannot predict it | Read rotated image ~96% | Predict rotation ~6% (Wang) | Visible vs constructed state |
| Forward vs inverse | Humans: forward easier | VLMs: inverse easier (TransformEval) | Inverse compares two visible states (retrieval); forward must construct |
| CoT helps vs hurts | Text reasoning helps entity tracking (MET-Bench) | CoT hurts spatial reasoning (Kancheti) | Whether the needed state is discrete and expressible in text |
| Text vs image | IsoBench/MET-Bench: text wins | iVISPAR: 2D image wins | Text format/addressability; whether actions are images |
| Reuse text vs override it | Recompute or Reuse: prior text reused | Written correct state ignored in favour of the original (seen in our earlier transcripts — contaminated knowledge, flagged) | Which representation is addressable by the query |
| Late image access needed vs early pruning works | VAB boundary deep for counting | FastV prunes after layer 2 | Whether the answer needs a late, query-specific re-read |

## 3. Twenty hypotheses (compact)

Each row: question · closest prior · falsifiable prediction · minimum experiment · strongest confound · kill result ·
compute · complexity · testable on open VLMs.

| # | Hypothesis | Closest prior (what it settles) | Prediction | Minimum experiment | Confound | Kill | GPU h | Impl. |
|---|---|---|---|---|---|---|---|---|
| H1 | **Visible-state fallback is one mechanism across transformations**: when a transformed state must be constructed, the read-out returns the visible counterpart, and this is causal | Wang 2026 (rotation, correlational, 1 model); MindEdit (no mechanism) | Errors dominated by the visible answer for rotations, reflections, shifts as for swaps; hiding the visible entry from the read-out removes them | Global grid transformations; behaviour + read-out knockout + interchange | Direction errors (inverse rotation) instead of fallback | Errors not fallback-dominated, or knockout no effect | 4–6 | low (grid infra) |
| H2 | Forward < inverse because inverse is retrieval over two visible states | TransformEval (asymmetry only) | Inverse accuracy ≫ forward on matched transformations; forward errors = fallback | Same ops, forward vs inverse forced choice | Inverse has fewer options | No asymmetry | 1 | low |
| H3 | LVR latents matter only when the answer is not visible; LVR models still fall back on constructed states | Park, Silence, Imagination (static) | LVR-trained models show base-like fallback on transformations; blocking image at decode exposes latent content | LVR checkpoints on transformation tasks | Custom inference correctness | LVR models avoid fallback | 4 | **high** (custom decoders) |
| H4 | With original and explicit updated state both present, the read-out follows the more *addressable* one, not the correct or the latest | Recompute or Reuse (reuse); CoT faithfulness | Injected correct/incorrect updated statements are followed only when addressed like the original | Prefill/insert updated state; knockout either | Instruction-following bias | Model always follows latest | 2 | low |
| H5 | CoT helps when the constructed state is discrete/expressible, hurts for continuous perception | Kancheti 2026; MET-Bench | Sign of CoT effect flips with state type | Matched discrete vs continuous transformation tasks | Task difficulty | Same sign | 3 | medium |
| H6 | Question position sets the visual-access depth | VAB; Ask Twice | Question-first shortens the needed image-access window | Layer-wise image-access masking × order | Prompt length | No shift | 2 | low |
| H7 | Pruning safety is predicted by the task's late re-read demand | FastV; When Text Matters | Early pruning breaks update tasks, not static ones | Prune at layer k, measure by task | Token selection heuristic | Uniform degradation | 2 | medium |
| H8 | "Grounding decay" in CoT is a route switch (direct → text-mediated) | Salazar 2026; decay papers | Route-specific knockouts change effect with CoT length | Knockouts over CoT length | Length | No switch | 3 | medium |
| H9 | VLM binding capacity law (objects vs tokens) | Capacity law (text only, 2609.30634) | K50 scales with tokens per object | Vary object count/resolution | Perception | No law | 2 | low |
| H10 | Update depth shows a phase transition from partial updates to fallback | Tang; Li-Guo-Andreas | Sharp regime change in error type at a depth | Sweep 1–8 ops; error typology | Item difficulty | Smooth | 2 | low |
| H11 | Spatial IDs remap under imagined transformation | Kang (ICLR 2026) | Patched spatial IDs predict post-transform answers | Probe + patch | Probe causality | No remap | 4 | medium |
| H12 | Late readout selection failure = competition with an early default | Wang 2026 (logit lens) | Margin set before the transformation is read | Logit lens + knockout | — | Margin late | 2 | low |
| H13 | Vision-encoder position anchoring makes "what is at p" too retrievable | Cui 2026 | Scrambling encoder positional signal reduces fallback | Position-ID perturbation | Breaks perception | No change | 3 | high |
| H14 | Rendered-state images (thinking with images) fix fallback only when correct; wrong renders are followed | DeepEyes-style tools | Answer follows the visible render | Provide correct/incorrect final-state image | Two-image confusion | Ignores render | 1 | low |
| H15 | Image token count per entity scales fallback strength | — | More tokens → stronger fallback | Resolution sweep | Perception | Flat | 1 | low |
| H16 | Narrow-gate tokens carry the original state | Narrow Gate (2412.06646) | Gate ablation reduces fallback | Gate knockout | — | — | 2 | medium |
| H17 | Multi-image comparison is retrieval; composition across images fails | — | — | — | — | — | 2 | low |
| H18 | Counterfactual-edit sensitivity predicts latent use | ReaLVR | — | — | — | — | 3 | high |
| H19 | Egocentric/frame errors are fallback to the viewer frame | Egocentric bias (2602.15892) | Frame errors = visible-frame answer | Perspective tasks | — | — | 3 | medium |
| H20 | Answer-format sets the read-out route (options vs question) across tasks | Testa 2026 | — | — | — | — | 2 | low |

## 4. Top 10 gaps → top 5 → best 3

Top 10 (by unexplained-in-literature × causal testability × LVR relevance): H1, H3, H4, H2, H5, H6, H7, H12, H14, H10.

**Top 5 "could be a paper":**
1. **H1 Visible-state fallback, causally, across transformations.** Collision: Wang 2026 (rotation, correlational, 1
   model). New: causal, several transformation families, several model families, and a test that separates a
   *computed* address from a *copied* one (rotation never names the source cell).
2. **H3 Visibility reconciles the LVR latent-necessity contradiction.** Collision: Park 2026 (causal, static). New:
   constructed-state tasks. Blocker: custom LVR inference (Monet needs patched Transformers/vLLM).
3. **H4 Provenance competition.** Collision: Recompute or Reuse. New: original vs explicit updated state, with knockouts.
4. **H2 Forward/inverse asymmetry explained.** Collision: TransformEval. New: mechanism; cheap add-on to H1.
5. **H5 CoT help/hurt sign flip.** Collision: Kancheti; MET-Bench. New: hidden variable; behavioural.

**Best three (with 48-hour programmes):**
- **A = H1 (+H2 as add-on)** — information gain high, compute low, implementation risk low, falsifiable (direction
  errors; address could fail where no cell is named).
- **B = H4** — cheap, separates "latest" vs "addressable" vs "correct" theories.
- **C = H3** — highest LVR relevance but implementation risk high; attempt only a feasibility check of one checkpoint.

### Programme A (H1/H2) — "Fallback to the visible state"
Task: 3×3 grids, one global operation in text (rotate 90° cw / 180° / 90° ccw, flip horizontally / vertically,
reflect across the main diagonal, shift rows down cyclically); query cells whose content changes; labelled text and image;
code answers. Fresh grids. Measures: accuracy, fallback (visible content of the queried cell), inverse-direction errors
(rot90/rot270/shift), other. Causal: (i) the queried cell's own entry hidden from the read-out vs a control cell;
(ii) the operation sentence hidden from the question; (iii) interchange at the question from an item with a different
operation (another cell's address) and from an item whose operation leaves the queried cell fixed. Positive controls:
ℓ = 0 identity, last-layer transfer. **Falsifiers:** errors dominated by inverse-direction answers; knockout without
effect; interchange carrying the colour (content) or nothing. H2 add-on: inverse forced choice (which operation?) with
both states visible.

### Programme B (H4) — "Which state does the answer read?"
After 3 swaps, add one sentence stating the queried cell's final colour (correct / wrong / absent), or a full restated
final grid; vary position. Measures: answer follows statement vs original vs correct; knock out the statement or the
original entry. Falsifier: the answer always follows the latest statement (no addressability effect).

### Programme C (H3) — LVR checkpoints on constructed states
Feasibility first (one checkpoint, its own environment). If decoding runs: fallback rate vs base model; blocking the
original image at decode. Falsifier: LVR models avoid fallback.

## 5. What was run (P13, Amendments 24–25; fresh grids 460–519; `results/p13_report.txt`)
One global operation (8 kinds: rotations 90°/180°/270°, flips, both diagonal reflections, cyclic row shift), every
changed cell queried; code answers unless stated. InternVL3.5-8B / Qwen2.5-VL-7B / Gemma-3-27B. All observed.

| Labelled text, code | InternVL | 7B | Gemma |
|---|---|---|---|
| accuracy (one global operation) | 0.051 | 0.037 | 0.137 |
| stale (queried cell's visible colour) | 0.818 | 0.902 | 0.635 |
| inverse-direction answers | 0.015 | 0.013 | 0.035 |
| *one swap, for comparison (P1, other grids): accuracy / stale* | *0.56 / 0.43* | *0.36 / 0.41* | *0.95 / 0.05* |
| stale, queried entry hidden from the read-out (control cell hidden) | 0.014 (0.853) | 0.014 (0.922) | 0.000 (0.727) |
| stale, queried entry hidden from the code list | 0.056 | 0.268 | 0.042 |
| stale, operation sentence hidden from the question (instruction hidden) | 0.996 (0.841) | 0.979 (0.903) | 0.997 (0.689) |
| stale, queried entry hidden from the read-out only from half depth | 0.673 | 0.219 | 0.599 |
| H13e correct among non-stale, entry hidden (chance 0.125) | 0.215 ✓ | 0.140 ✗ | 0.235 ✓ |
| H13f correct − wrong-operation answers among non-stale | +0.065 ✓ | −0.031 ✗ | +0.060 ✓ |

Registered verdicts: **H13a–d general** (all three labelled-text arms; the image arms also pass, the 7B's weakly:
read-out knockout 0.75 → 0.60 stale). **H13e, H13f not general** (7B fails both; its non-stale answers prefer
wrong-operation cells). Stale answers exceed correct ones for every one of the 8 operations in every model (text).
Exceptions: Gemma with colour-word answers in text does not fall back (stale 0.07; accuracy 0.35, flips up to 0.89),
the same exception the paper reports for swaps (0.05). Inverse task (which operation?) pilot: 0.21/0.18 vs 0.125,
image answers almost all "flip horizontally" → negative, not run.

**32B (Amendment 25, complete):** code answers, labelled text: accuracy 0.18, stale 0.57, inverse 0.11 (rot90/rot270/
shift); entry hidden from the read-out 0.02, from the code list 0.03, operation hidden from the question 0.91; H13e
0.244, H13f +0.064. Image: stale 0.35; H13a–f all pass. So **H13a–d hold in all four labelled-text arms**, H13e/H13f in
three of four (not the 7B). Two qualifications the 32B adds: (i) with images, hiding the entry removes only about half
of its stale answers (0.36 → 0.20), as in the 7B (0.75 → 0.60); (ii) **with colour-word answers the 32B does not fall
back** (stale 0.17 text / 0.12 image; accuracy 0.38 / 0.24; many inverse-direction errors, e.g. 0.31 vs 0.18 correct for
the counterclockwise rotation). With Gemma's text arm (0.07), the fallback is largely a code-answer phenomenon in the two
stronger models: the answer format decides whether the default wins. The paper now says this.

# FINAL MEMO

**1. Frontier map** — §1. The unresolved questions: (1) why VLMs fail on states they must construct while reading
the same states when shown, and whether one mechanism covers transformation types; (2) whether LVR latents are
unnecessary only because diagnostic benchmarks keep the answer visible; (3) which representation the answer reads when
an original and an updated state coexist; (4) when written reasoning helps or hurts.

**2. Top novel gaps** (ranked; collision → what is open): (1) visible-state fallback has a behavioural record
(Wang et al. 2606.07641 rotation, correlational, one model; MindEdit-Bench 2607.00491, photos, no mechanism) but no
causal account across operations; (2) LVR latent redundancy is causal only on static benchmarks (Park et al.
2609.06746); (3) original-vs-updated competition is shown for text reuse only (Recompute or Reuse 2608.01930);
(4) the forward<inverse asymmetry (TransformEval) has no mechanism; (5) the CoT sign flip (Kancheti 2604.16060 vs
MET-Bench) has no hidden variable tested. Full scoring in §3–§4.

**3. Three best ideas** (fields in §3 table and §4 programmes; outcome added here)

| | A. "Fallback to the visible state" (H1+H2) | B. "Which state does the answer read?" (H4) | C. LVR checkpoints on constructed states (H3) |
|---|---|---|---|
| Central question | Is visible-state fallback one causal mechanism across operation types? | With original and explicit updated state both present, which does the answer read? | Do LVR-trained models escape fallback? |
| Causal test | read-out / code-list / question knockouts; computed-vs-copied address | knock out statement vs original entry | block original image at decode |
| Falsifier | inverse-direction errors dominate; knockout without effect | answer always follows the latest statement | LVR models avoid fallback |
| Compute / risk | 4–6 GPU h / low | 2 GPU h / low | 4 GPU h / high (custom decoders) |
| **Outcome** | **Run (P13). Fallback + knockout signature general; computed address not general; inverse add-on negative** | Dropped: already answered in the paper — explicit repaints (P8) remove stale answers, and Gemma's own correct written grid is overridden at the answer step (§6) | Dropped: Monet/LVR inference needs patched Transformers/vLLM; not feasible with deadline margin |

**4. The best idea, and is it stronger than the current paper?** A is the best *new* idea. It is **not** stronger
than the current paper on its own. What survived of A — fallback dominates for every global operation, and the stale
answer is caused by the read-out's access to the queried cell's visible entry, through the code list, with the
operation acting only through the question (in InternVL and Gemma most of the fetch precedes half depth; not in the 7B) — is the current paper's §5.1/§5.3 signature on a new
operation class. What would have made A a different paper failed: the computed address beneath the default (H13e/f) is
weak (+0.06 over a wrong-operation baseline) and absent in the 7B; the inverse asymmetry did not appear; interchange
is impossible for global operations (source accuracy ≈ 0.05, too few informative sources). A standalone A paper would
lack the one result that makes the mechanism non-trivial: the P12 address transfer.

**5. Current paper as baseline.** Swaps, four models, registered: stale answers grow with swaps; read-out knockouts;
interchange shows the question carries an address (P12, all four models in labelled text); default address = the
queried cell; photos; written reasoning. A adds generality (8 operation types, image and text) and a direct link to
the 2026 behavioural fallback literature it currently does not cite. The best paper is current + P13.

**6. Novelty distinction.** *Prior work establishes* that VLMs answer questions about a rotated or edited state with
the original, visible one (Wang et al. 2026: rotation, hidden-state and attention correlates in one model;
MindEdit-Bench: object edits in photos, behaviour only), and that text LMs re-read original bindings at retrieval
(Oh & Demberg 2026). *Our paper would establish* that in open VLMs this fallback is a causal lookup default common to
local (swaps) and global (rotations, reflections, shifts) operations: the answer position fetches the queried
location's visible entry, through the answer-option list, and a stated operation changes the answer only by
redirecting that lookup from the question; one global operation almost never redirects it (stale 0.64–0.90, against
0.05–0.43 for one swap). *The distinction is experimentally demonstrated by* read-out knockouts (stale 0.64–0.90 →
0.00–0.014 when the queried entry, but not a control entry, is hidden), hiding the operation from the question (stale
0.98–1.00), and, for swaps, interchange of the question's state (P12).

**7. Five strongest reviewer attacks**
1. *Near-tautology:* a model that cannot rotate copies the visible cell; hiding that cell removes copies. (Answer:
   the code-list and question routes are not implied by copying; the control cell is
   unchanged. Residual: a reviewer may still call P13's knockout unsurprising.)
2. *Floor effect:* accuracy 0.04–0.14 means the models do not execute global operations at all; a mechanism of
   "nothing" is thin. (Answer: the point is which default wins, and Gemma is 0.95 correct after one swap but 0.14
   after one rotation; residual risk real.)
3. *Incremental over Wang et al.:* rotation fallback and its late-layer correlates are published. (Answer: causal,
   three-to-four models, eight operations, image and text, and the route; we must cite them prominently.)
4. *Synthetic 3×3 grids; no LVR-trained model:* relevance to latent visual reasoning is argued, not shown.
5. *Forking paths:* 25 amendments, internal registration, one disclosed interim look; many tests.

**8. Self-attack** (kill attempts and what they did)
- H13e looked like a computed address; H13f (registered before computing it) shows most of the excess over chance is
  positional bias: wrong-operation answers 0.15 vs 0.125 chance. Survives only as +0.06 in two models; **not claimed**.
- The 7B's image arm keeps 0.60 stale under the read-out knockout: the visible-entry route is not the whole story
  there (same as the paper's 7B image exception for swaps). Generality claims are limited to labelled text.
- H13d in the 7B is +0.08 only (baseline already 0.90). Gemma's colour-word text arm does not fall back at all.
- "One global operation ≈ five swaps" is descriptive, across different grids; not claimed as a test.
- Timing is not general: a read-out knockout starting at half depth leaves most stale answers in InternVL (0.67) and
  Gemma (0.60) but not the 7B (0.22). No "early fetch" claim across models.
- What did not die: fallback dominance for all 8 operations in all models; the knockout signature in every
  labelled-text arm; the operation acting only through the question.

**9. Salvage** — smallest publishable version: one subsection + one table in the current paper ("One global
operation: the same default"), a sentence in the abstract, the 2026 fallback papers in related work; per-operation
table, H13e/f and the inverse pilot in the supplement. If space forces a cut, P13 moves to the supplement and the
paper is unchanged.

**10. Experiment queue** (information gain / novelty / compute / implementation risk / deadline risk)

| Rank | Experiment | Gain | Novelty | GPU | Impl. risk | Deadline risk | Status |
|---|---|---|---|---|---|---|---|
| 1 | P13 behaviour + knockout, 3 models | high | medium | 3 h | low | low | **done**, H13a–d general |
| 2 | H13f wrong-operation baseline | high (kills an overclaim) | — | 0 | low | none | **done**, not general |
| 3 | P13 in the 32B (Amendment 25) | medium (fourth model) | low | ~1.5 h | low | low | **running** |
| 4 | P13 interchange | high if feasible | medium | 2 h | high (too few correct sources) | medium | not run (registered) |
| 5 | Inverse task (H2) confirmatory | low after pilot | medium | 1 h | medium | low | not run (negative pilot) |
| 6 | Programme C (LVR checkpoints) | high | high | 4 h + engineering | high | high | dropped |

No new experiment after the story freeze (Tue 6 Oct 12:00 IST) except the running 32B job.

**Go/no-go (sprint, hours 42–46): A — CURRENT PAPER IS BEST**, extended by P13. Not chosen for sunk cost: B–E were
tested, not assumed. The new idea was run on fresh grids under registration; its distinctive parts failed, and its
surviving part is a generalisation of the current mechanism that needs the current paper's interchange result to be
non-trivial.

**11. Final decision: CURRENT PAPER** (title and central claim unchanged; P13 added as the generality result).

**Single most important new knowledge we can establish (most of it now observed, registered):** the visible-state
fallback that 2026 benchmarks report for imagined transformations is, in open VLMs, a causal default lookup — the
answer position reads the queried location's visible entry, and a stated operation helps only insofar as the
question redirects that lookup; for a whole-grid rotation, reflection or shift it almost never does, and blocking the
visible entry removes the stale answers without revealing a reliably computed one.

**Would I bet an archival acceptance on it? BORDERLINE.** For: a registered causal account, four models, swaps and
global operations, image and text, controls for every knockout, and a direct answer to an open question in the 2026
literature. Against: synthetic grids, near-floor accuracy for global operations invites the "it just copies"
reading, no LVR-trained model, and a dense 8-page paper whose new section has to be short. For a workshop track I
expect it to be accepted more often than not, but I would not call it safe.

## Running lists (final)
**Believe (observed, registered):** fallback to the visible content dominates one global operation in three VLMs
(text and image); the read-out's access to the queried entry causes it; the operation acts through the question.
**Uncertain:** whether a computed address exists beneath the default (three models, +0.06; not the 7B); whether
LVR-trained models behave the same (untested). **Narrowed:** fallback dominance holds for code answers in all four
models but not for colour-word answers in Gemma (text) and the 32B. **Falsified:** the computed address as a general effect (7B); the
inverse-task asymmetry in our setting (pilot).
