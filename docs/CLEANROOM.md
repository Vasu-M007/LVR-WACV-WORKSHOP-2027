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

## Running lists (updated through the sprint)
**Believe:** fallback to visible content is reported independently for rotations (Wang), photo edits (MindEdit) and
board states (MET-Bench baseline). **Uncertain:** whether one mechanism produces it across transformation types;
whether the "address" is computed or copied. **Would falsify my preferred theory:** direction errors dominating
rotations; address interchange failing for global operations; LVR models avoiding fallback.
