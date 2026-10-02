# Validation of the second external review (2 Oct 2026, ~19:45 IST)

The external reviewer worked from a summary, not the raw runs. Each claim below was checked against the primary
source (paper text) or against our raw result files, and statistics the reviewer said were missing were recomputed.
Verdicts: **Right** · **Partly right** · **Wrong** · **Missed** (a problem the reviewer did not raise).

## A. Literature claims

| # | Reviewer claim | Check | Verdict |
|---|---|---|---|
| A1 | MET-Bench has a Minecraft **state-modality** experiment (state as text vs image, text actions, 4-way next-state prediction), with text ≫ image: Qwen3-VL-8B 49.4 vs 28.4; 30B 72.0 vs 31.4; 235B 73.0 vs 34.2; Claude Sonnet 4.6 88.4 vs 41.8 | Confirmed in MET-Bench §4.4 / Table 4 (arXiv 2502.10886). The caption states the experiment uses **chain-of-thought prompting** | **Right.** Our earlier summary cited MET-Bench's chess *image-moves* number (update modality), which is a weaker comparison. The state-modality experiment is the closest prior work and must be discussed head-on |
| A2 | Spatial-Gym: Qwen3-VL-32B 10.2% (text) vs 2.8% (vision); images come with coordinate action spaces; sequential pathfinding | Confirmed (arXiv 2604.09338) | **Right** |
| A3 | *Recompute or Reuse?* (arXiv 2608.01930): stale evidence in prior CoT acts as a textual shortcut that competes with visual recomputation | Confirmed (3 Aug 2026; FSAF raises the visual update rate from 35.28% to 53.61%) | **Right**, and highly relevant: their "prior-answer rate" is a cousin of our capture. The distinction (our stale information is the *given state*, with no CoT at all) must be explicit |
| A4 | *Reasoning Dynamics* (arXiv 2604.14888, COLM 2026): answer inertia | Confirmed | **Right** |
| A5 | *Reason Through the Latent!* (arXiv 2609.06746, CVRR): informative ≠ causally necessary latent states | Confirmed (Park, Jung, Kang, 11 Sep 2026) | **Right** |
| A6 | *Beyond Visual Memory* (arXiv 2606.01287): latent-token gains come from boundary markers, format and attention, not the slots | Confirmed | **Right**, and it is why "visual working memory" claims are dangerous |
| A7 | LVR CFP lists evolving visual state, latent scenes, structured memories, causal interventions, matched-compute comparisons, interpretability, failure analysis | Confirmed on the workshop page. The page also lists a **non-archival 4-page track** | **Right** |

## B. Claims about our evidence (checked against raw files)

| # | Reviewer claim | Our recomputation | Verdict |
|---|---|---|---|
| B1 | Original depth-tax hypothesis not supported | As before | **Right** |
| B2 | 32B effect at 3 swaps is +0.120 [+0.040, +0.210] | Matches `swap_pilot.jsonl` | **Right**, but see **M1**: the 32B magnitudes are not yet trustworthy |
| B3 | 7B: "direction replicates, significance not established" | 7B image − text, 95% cluster-bootstrap CI (20 grids): 1 swap **+0.225 [+0.160, +0.290]**; filler3 **+0.360 [+0.290, +0.425]**; 2 swaps **+0.100 [+0.037, +0.163]**; noop3 +0.030 [−0.045, +0.100]; 3 swaps +0.030 [−0.040, +0.105] (both near chance) | **Partly right.** 7B is significant at 1–2 swaps and not at 3 (floor) |
| B4 | "The effect follows the input representation" (rendered text ≈ image) | A − G and G − B per family: 1 swap A−G **+0.100** [+0.045, +0.150], G−B +0.010 (n.s.); noop3 A−G **+0.165**, G−B **+0.105**; 2 swaps A−G **+0.077**, G−B **+0.057**; 3 swaps A−G +0.020 (n.s.), G−B **+0.100** | **Partly right, overstated** (by us earlier too). Rendered text matches the image only at 3 swaps, matches *text* at 1 swap, and is intermediate elsewhere. The channel explains part of the gap, not all |
| B5 | Rename "lexical capture" to "source-state capture/anchoring" until a mechanism test | Agreed: the behaviour is observed; the mechanism is a hypothesis | **Right** |
| B6 | "Visual working memory" claim is not defensible | Agreed (see A5, A6) | **Right.** RETHINK.md has been corrected |
| B7 | **"The pivot moved away from endpoint control; restore it with 1-vs-3 same-endpoint histories"** | Our swap families *are* endpoint-controlled: `minimal`, `filler3`, `noop3`, `noncancel3` share S₀, S_T and the answer (`noncancel3` = 3 genuine swaps composing to the same single swap). Only `chain2` has a different endpoint. The reviewer's proposed experiment has already run: **gap(noncancel3) − gap(minimal) = +0.010 [−0.100, +0.125] (32B), −0.195 [−0.285, −0.100] (7B, floor compression)** | **Wrong on the fact, right on the principle.** The endpoint-controlled interaction should be the primary analysis, and its answer is that the gap does **not** grow with history |
| B8 | The NOOP result is "extremely interesting" (procedural text amplifies capture) | Inert-step amplification gap(noop3) − gap(minimal): **32B +0.160 [+0.095, +0.225]**, **7B −0.195 [−0.280, −0.115]** | **Partly right.** At 32B, inert steps hurt text much more than images. At 7B they hurt both equally. The effect is scale-dependent |
| B9 | "Make the primary scoring deterministic forced-choice logits; don't rely on generation + parsing" | Primary scoring already **is** forced-choice next-token logits; parsing was used only for the CoT check | **Wrong on the fact.** The underlying worry (weak answer mass) is valid and bigger than the reviewer saw (M1) |
| B10 | Codebook result is only suggestive (~6% mass) | Agreed. Also, text+codebook readback is 0.939 vs image 1.000 | **Right** |
| B11 | CoT dissociation is confounded by ceiling; the 5-swap CoT test is needed | Agreed | **Right** |
| B12 | Causal access masking needs a matched irrelevant-token mask control, and proves "source-state access", not mechanism | Agreed | **Right** |
| B13 | Add an input-side anti-copy control (arbitrary symbols as cell contents) | Useful. Rendered text (G) already covers "same content in pixels vs tokens"; symbols would test whether anchoring is specific to colour words | **Right**, medium priority |
| B14 | Freeze the hypothesis now; no more task hunting | Agreed. Pre-registration added (PREREG.md) | **Right** |

## C. Problems the reviewer missed

| # | Issue | Evidence | Consequence |
|---|---|---|---|
| **M1** | **Differential format compliance (validity threat to every 32B number).** After the "Answer:" prefill, the 32B puts **0.443** of next-token mass on colour words for images but only **0.111** (text rows), 0.070 (ASCII), 0.131 (padded), 0.185 (rendered). It prefers " **". Only 3 text items have mass > 0.3. The text ranking is read from a low-mass tail, which could depress text accuracy artificially | `swap_pilot.jsonl` option_mass | **Must fix before any 32B claim.** Re-score with an "Answer: **" prefill (running). The 7B (mass ≈ 0.98 in both modalities, still image > text at 1–2 swaps) shows the direction is not purely a format artefact |
| M2 | 32B runs in 4-bit NF4 | n/a | Replicate the headline in bf16 on a model that fits (7B Qwen + a non-Qwen family) |
| M3 | Scale-dependence: the NOOP amplification and the 3-swap gap appear at 32B, not at 7B | B3, B8 | The paper must report per-scale results, not a single pooled story |
| M4 | Readback is not uniform: rendered text 0.922; text+codebook 0.939 | `swap_pilot.jsonl` | Report readback-conditioned accuracy; use the readout null for G |
| M5 | Many families × conditions → multiple comparisons | n/a | Pre-register one primary contrast per hypothesis; label the rest exploratory |

## D. Net assessment

The reviewer's overall direction (approve the pivot only with a narrower claim, renamed phenomenon, frozen hypotheses
and specific controls) is **sound**, and the literature checks are all accurate. Two of their "biggest change" items are
based on misreadings of the summary (B7 endpoint control, B9 scoring), and they missed the most serious validity threat
(M1, format compliance at 32B). After M1 is resolved, the defensible headline is:

> *Under silent single-pass decoding in a controlled grid-swap task, pixel-encoded states are updated more reliably than
> information-matched token-encoded states, and token-state failures are dominated by reproducing the source state. The
> gap does not grow with endpoint-matched history; it is amplified by inert procedural steps at 32B; it largely disappears
> under chain-of-thought (at ceiling).*
