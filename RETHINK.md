# Rethink after Gate 1 (2 Oct 2026, evening IST)

> **Revised after the second external review:** see [REVIEW2_VALIDATION.md](REVIEW2_VALIDATION.md) for corrections
> (claims narrowed, the phenomenon renamed to *source-state capture*, the format-compliance threat M1 added).

This document rethinks the project from scratch using the evidence gathered on 2 Oct. It decides which direction the
paper should take. Every number below comes from a finished run in `results/` (files named per row). Labels:
**[Observed]**, **[Hypothesis]**, **[Interpretation]**.

---

## 1. What we set out to test, and what happened

**Original question (visual depth tax):** with the endpoint fixed, does giving a state as an image rather than as matched
text reduce how many *silent* updates an MLLM can perform, with a cost that grows with the number of updates?

| Step | Outcome |
|---|---|
| D4 rotations/flips, 3×3 and 2×2, Qwen2.5-VL-7B, Qwen3-VL-8B, Qwen2.5-VL-32B (4-bit) | **Infeasible silently.** u ≥ 3 at chance for every model and modality. 7B fails rotations even with chain-of-thought (2/28 correct). |
| Tile swaps, 7B and 32B | **Feasible with range at 32B**: 1 swap ≈ 0.83, 2 ≈ 0.50, 3 ≈ 0.36 (image). |
| Direction of the image–text gap on swaps | **Image > text at both scales.** The gap does not grow with genuine updates. |

**[Interpretation]** The visual-depth-tax hypothesis is not supported on the only platform where it can be measured.
Continuing to chase it would mean either reporting a null on a floored task (uninformative) or changing tasks until
something appears (p-hacking).

## 2. What the evidence robustly shows

### 2.1 Image > text for silent swap tracking, at two scales [Observed]
| Model | 1 swap (img / txt) | 2 swaps | 3 swaps |
|---|---|---|---|
| Qwen2.5-VL-7B (bf16) `diag_swap_v2_prefix` | 0.560 / 0.335 | 0.270 / 0.170 | 0.135 / 0.105 |
| Qwen2.5-VL-32B (4-bit) `swap_pilot` | 0.830 / 0.720 | 0.497 / 0.363 | 0.355 / 0.235 |

### 2.2 The advantage follows the channel, not layout or token count [Observed, 32B, 20 grids]
Image (A) minus condition, colour answers, mean [95% cluster-bootstrap CI over grids]:

| | vs text rows (B) | vs ASCII grid (H, 2D layout in tokens) | vs padded text (E, matched length) | vs rendered rows (G, text as pixels) |
|---|---|---|---|---|
| 1 swap | +0.110 [+0.055, +0.165] | +0.065 [+0.010, +0.120] | +0.040 [−0.010, +0.090] | +0.100 [+0.045, +0.150] |
| 1 swap + 2 NOOPs | +0.270 [+0.215, +0.330] | +0.260 [+0.200, +0.315] | +0.150 [+0.090, +0.210] | +0.165 [+0.100, +0.230] |
| 2 swaps | +0.133 [+0.090, +0.177] | +0.097 [+0.057, +0.137] | +0.107 [+0.063, +0.153] | +0.077 [+0.030, +0.123] |
| **3 swaps** | **+0.120 [+0.040, +0.210]** | **+0.125 [+0.045, +0.215]** | **+0.110 [+0.040, +0.180]** | **+0.020 [−0.040, +0.075]** |

- **Layout does not explain it:** the ASCII grid behaves like text rows.
- **Token count explains only the single-swap gap:** padding text to the image length closes the 1-swap gap, but not
  the multi-step gaps.
- **Channel explains part of the multi-step gap** (corrected after review 2: rendered text equals *text* at 1 swap and is
  intermediate at noop3/2 swaps): on 3 genuine swaps, the *same text rendered as pixels* is statistically
  indistinguishable from the colour-grid image (+0.020, CI includes 0), while all three token conditions trail the image by ≈0.12.
  This holds despite the rendered text having worse readback (0.922 vs 1.000).

### 2.3 The text failure mode is capture of the given state [Observed]
Share of answers equal to the *original* colour at the queried cell (32B):

| | 1 swap | + 2 NOOPs | 3 swaps |
|---|---|---|---|
| Image | 0.08 | 0.27 | 0.23 |
| Text rows | 0.21 | **0.57** | 0.29 |
| Text rows, codebook answer | **0.70** | **0.87** | 0.50 |
| Image, codebook answer | 0.26 | 0.53 | 0.41 |

With the codebook (an extra colour → code lookup), the text model is at chance (0.110) and answers the code of the
**original** colour 70–87% of the time. The image model stays well above chance (0.620). *Caveat:* in codebook mode
only ~6% of next-token mass falls on the letter codes, so this signal is weak, though its direction is unambiguous.

### 2.4 Prior work points the other way [Observed, verified sources]
- MET-Bench (Cohen & Mooney, ICML 2026, arXiv 2502.10886): text-based entity-state tracking ≫ image-based.
- Spatial-Gym (arXiv 2604.09338): image input lowers grid-puzzle solve rates by 73%.
- VisTIRA (arXiv 2601.14440): text > image on math reasoning. IsoBench and CrossMath: text ≥ image.

All of these let the model *generate* (and mostly reason). Ours is *silent*: one forward pass, forced choice.

## 3. Candidate thesis

> **[Hypothesis]** In silent (single-pass) computation, a state that arrives through the **visual channel** is updated
> more reliably than the same state arriving as **text tokens**. Textual states suffer **source-state capture**: the answer is
> read back from the given token instead of from the updated state. Capture grows with inert steps and with extra
> lookups, and it is reduced (not removed) by spreading the text over more positions.

**Why this matters for LVR (revised after review 2):** it identifies a regime, silent single-pass updating, in which
pixel-encoded states are updated more reliably than token-encoded ones. *Not claimed:* that models store or use a visual
working memory (see *Reason Through the Latent!*, arXiv 2609.06746, and *Beyond Visual Memory*, arXiv 2606.01287, on why
such claims need causal evidence).

## 4. Validations still needed (ordered by how much each could kill the thesis)

1. **Verbalisation check: DONE** (`swap_cot.py`, 30 items per cell, greedy, 32B; answers re-parsed after fixing a
   parser bug on "Answer: Answer: X" outputs; all 240 answers parse) [Observed]:

   | Family | Silent img / txt | Gap | CoT img / txt | Gap |
   |---|---|---|---|---|
   | 1 swap | 0.830 / 0.720 | +0.110 | 1.000 / 1.000 | 0.000 |
   | + 2 NOOPs | 0.575 / 0.305 | +0.270 | 1.000 / 1.000 | 0.000 |
   | 2 swaps | 0.497 / 0.363 | +0.133 | 0.967 / 0.933 | +0.033 |
   | 3 swaps | 0.355 / 0.235 | +0.120 | 0.933 / 1.000 | −0.067 |

   With CoT both modalities are near ceiling and the gap vanishes; capture drops to ≈0. **The model can read both
   representations and can perform the operations. The image advantage (and the text capture) belong to silent
   computation.** CoT is at ceiling here, so whether text would *overtake* the image on harder items (as in MET-Bench) is
   untested (a 5-swap CoT check would show it).
2. **Format-robust scoring:** the 32B puts only 0.12–0.44 of next-token mass on colour words after "Answer:" (it prefers
   " **"). Re-score a subset with an "Answer: **" prefill and check that predictions agree.
3. **Scale:** 20 → 60–100 grids for the headline CIs.
4. **Second model family** (non-Qwen, e.g. InternVL3.5-8B or Gemma-3-12B) at u ≤ 2, where 8B-class models have range.
5. **Mechanism (causal):** if textual capture comes from *late re-reading* of the given tokens, then blocking late-layer
   attention from the answer position to the state tokens (Visual-Access-Boundaries-style masking) should *reduce*
   capture and *improve* text accuracy, but not image accuracy. Plus layer-wise probes for the updated state in both modalities.

## 5. The three options, evaluated against the evidence

| Criterion | **1. Reframe: silent visual advantage + source-state capture** | 2. Report the depth tax as a null | 3. Stop and rethink |
|---|---|---|---|
| Evidence in hand | Strong: replicated at 7B and 32B; CIs exclude 0; survives layout and length controls; channel-specific on multi-step updates; dissociates from CoT | Weak: the D4 null is uninformative (floor); the swap null is real but is a by-product of option 1's finding | None yet |
| Novelty | Moderate–high: opposite direction to MET-Bench, Spatial-Gym, VisTIRA; the silent-vs-verbal dissociation and source-state capture are not in the papers found so far | Low: "no effect" on a narrow task | Unknown |
| LVR fit | High: a controlled regime where pixel states beat token states under silent computation (no working-memory claim) | Low | Unknown |
| Feasible by Fri 9 Oct | Yes: infrastructure, controls and statistics already run; remaining work is scale, one more model family and one causal test | Yes, but the paper would be thin | Doubtful: 7 days, no data, the whole pipeline would need re-validating |
| Main risks | Qwen-only so far; 32B is 4-bit; weak next-token mass on answers for the 32B (format); CoT at ceiling | Reviewers: "the task was too hard / the null is uninterpretable" | Missing the deadline |

## 6. Recommendation: Option 1, written as an honest pivot

> *We set out to measure a visual depth tax in silent multi-step state tracking. Endpoint-controlled tests show the
> opposite: when the model must update a state without verbalising, a state supplied as pixels is tracked better than the
> same state supplied as text tokens. The text deficit is a capture failure (reading back the given token), it follows the
> input channel rather than layout or length, and it vanishes when the model may reason in text.*

Working title options: *"Seeing Beats Reading in Silent State Tracking"*; *"Pixels Over Tokens: Visual States Resist Lexical
Capture in Single-Pass Multimodal Computation"*.

**Claims, if the validations hold:** (C1) silent visual advantage, endpoint-controlled, two scales and two families;
(C2) it follows the channel (pixels vs tokens), not layout or token count; (C3) the text failure mode is source-state capture,
amplified by inert steps and extra lookups; (C4) it is specific to silent computation (vanishes with CoT); (C5, causal)
blocking late access to the given state tokens reduces textual capture.

**Will not claim:** that VLMs "reason visually"; anything about latent-token training methods; a general image > text law
outside silent single-pass settings.

### Revised gated plan (IST)
| When | Work | Gate |
|---|---|---|
| Fri night | (a) format-robust re-score of the 32B ("Answer: **"); (b) scaled run: 32B swaps A/B/G/H/E + codebook, 60 grids (tmux, overnight); (c) 7B bf16 with the same controls | n/a |
| **Sat 09:00** | Headline CIs at 60 grids | **Gate 2′:** image advantage on multi-step swaps with the CI excluding 0; G ≈ A; token conditions < A |
| Sat | Second model family (InternVL3.5-8B or Gemma-3-12B) at u ≤ 2; 5-swap CoT check | Same direction in the second family |
| Sun | Mechanism: answer→state attention by layer (original-token mass for text vs the cell's patches for image); late access-blocking causal test | Gate 3′: blocking reduces text capture |
| Mon | Layer-wise probes for the updated state (text vs image); figures | n/a |
| **Tue 12:00** | Story freeze | n/a |
| Wed / Thu / **Fri 18:00** | Draft / hostile review + citation verification / submit | n/a |

