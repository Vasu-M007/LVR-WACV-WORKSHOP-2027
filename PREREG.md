# Pre-registration: confirmatory phase (frozen 2 Oct 2026, evening IST)

From this point **no new tasks are explored**. The experiments below confirm or falsify this exact pivot. Anything not
listed here is reported as **exploratory**. Changing a primary analysis after seeing confirmatory data is not allowed.

## Task (fixed)
3×3 colour grid; operations are tile swaps between named cells; silent single-pass forced choice over the 9 colour words
(next-token log-probabilities, log-sum-exp over case variants); assistant prefill fixed per model by the format check
(M1 in REVIEW2_VALIDATION.md). Families for a net swap (a b), all with the same S₀, S_T and answer (endpoint-controlled):
`minimal` (1 swap), `filler3` (1 swap + non-step filler), `noop3` (1 swap + 2 inert numbered steps),
`noncancel3` (3 genuine swaps), `noncancel5` (5 genuine swaps). `chain2` (2 swaps, 3-cycle endpoint) is secondary.
Queries: the cells whose answer differs from the visible colour. Grids: ids **100–159** (fresh; not used in any pilot).

## Conditions (fixed)
A image grid · B text rows · H ASCII grid · E text padded to the image token count · G rows rendered as pixels.

## Models (fixed)
Qwen2.5-VL-32B (NF4, primary), Qwen2.5-VL-7B (bf16), one non-Qwen model in bf16 (chosen by a u = 1 competence check:
image or text minimal accuracy ≥ 0.40 on pilot grids 0–19; the candidate order is fixed in advance: InternVL3.5-8B, then Gemma-3-12B-it).

## Hypotheses, primary contrasts, decision rules
All CIs are 95% paired cluster bootstraps over grids (4,000 resamples). One primary contrast per hypothesis.

| ID | Hypothesis | Primary contrast | Supported if | Falsified if |
|---|---|---|---|---|
| H1 | Silent pixel-state advantage | A − B, pooled over `minimal` + `noncancel3`, per model | CI > 0 in the 32B and in at least one other model | CI includes 0 in the 32B |
| H2 | Not layout or length | A − H and A − E, pooled as in H1 (32B) | Both CIs > 0 | Either CI includes 0 |
| H3 | Partly channel | G − B, pooled as in H1 (32B) | CI > 0 | CI includes 0 or < 0 |
| H4 | Text failures are source-state capture | capture(B) − capture(A) over errors, pooled (32B) | CI > 0 | CI includes 0 |
| H5 | No growth with endpoint-matched history | [A−B](noncancel3) − [A−B](minimal) | CI includes 0 (reported as the falsified depth tax) | n/a (two-sided, descriptive) |
| H6 | Inert steps amplify text capture | [A−B](noop3) − [A−B](minimal) (32B) | CI > 0 | CI includes 0 |
| H7 | Silent-specific | CoT, 5 swaps (`noncancel5`), 40 items per modality (32B) | A − B CoT gap smaller than the silent gap, off ceiling (both < 0.9) | CoT gap ≥ silent gap |
| H8 (causal) | Late access to source-state tokens drives text capture | Mask answer-position attention to state tokens at layers ≥ ℓ vs an equal-size mask on irrelevant instruction tokens (7B, eager attention) | Text capture falls more under the state mask than the control mask (CI on the difference > 0) | Difference CI includes 0 |

## Claims allowed / disallowed
Allowed only if supported: H1–H8 as worded. **Never:** "VLMs reason visually"; "images are better than text for
reasoning"; "visual working memory"; "lexical capture is caused by late-layer attention" (unless H8 holds, and then only
as "access to source-state tokens contributes"); "visual depth tax" (falsified).

## Amendment 1 (2 Oct 2026, ~19:50 IST, before any confirmatory data were run)
Fills in details the frozen plan left open. No hypothesis, contrast or decision rule changed.
- **Prefill rule** (`choose_prefix.py`): from the pilot runs only (grids 0–19, colour mode), of "Answer:" and
  "Answer: \*\*", take the one whose minimum mean option mass over the colour conditions is higher. Outcome for the 32B:
  "Answer: \*\*" (min mass 0.996 vs 0.093).
- **E padding target** = the model's visual-token count (324 for Qwen2.5-VL; 256 for InternVL3.5 at one 448-px tile).
- **Items** (`swap_confirm.py`): 5 nets per grid drawn as in the pilot; queries are the cells whose answer differs from the
  visible colour (2 per net; 3 for `chain2`); `noncancel5` is drawn from its own seed (`nc5-{grid}-{net}`).
  4,440 items per condition and answer mode over 60 grids, including readback of all 9 cells.
- **Statistics** (`analyse_swap.py`): rates are ratio-of-sums within each bootstrap resample of grids.
- **Readback sensitivity (M4):** the primary analysis uses all items. A paired sensitivity analysis drops items whose
  queried or source cell was misread at readback in *any* condition of that grid (`--rb-filter`); reported alongside, never instead.
- **Codebook answer mode** (A, B) is run and reported as **exploratory**.
- **H7** compares the CoT A − B gap with the silent A − B gap on the same 40 paired `noncancel5` items (`swap_cot_confirm.py`).
- **Non-Qwen model:** Gemma-3-12B-it is gated on the Hub (manual licence approval), so only InternVL3.5-8B is tried
  unless the user grants access.

## Amendment 2 (2 Oct 2026, ~20:15 IST, before any H8 data): H8 specification
- **Implementation** (`attnmask.py`, `h8_mask.py`): at text-decoder layers ≥ ℓ, only the **last (answer) query position**
  is blocked from the chosen key positions, via an explicit boolean mask passed to SDPA (equivalent to eager masking).
  Other positions and the vision tower are untouched.
- **Items:** Qwen2.5-VL-7B, prefill "Answer:" (by the prefill rule), confirmatory grids 100–159, families `minimal`,
  `noop3`, `noncancel3`, colour mode. 1,800 items per arm.
- **Masks:** *state* = the row-list tokens (text arm B, 29 tokens) or the 324 image tokens (image arm A). *control* = the
  first N tokens of the instruction sentence ("Apply the following operations …") and then the header sentence, where
  N = the text arm's state size for that grid. *none* = unmasked.
- **Primary:** text arm, **ℓ = 14** (half of 28 layers): capture(control) − capture(state), pooled over the three families.
  Supported if the CI > 0. The sweep ℓ ∈ {0, 7, 14, 18, 21, 24} and the image arm are exploratory.
- **Guard:** if text accuracy under the state mask at ℓ = 14 is ≤ 0.15 (near chance), a capture drop is reported as
  "late access to the state tokens is necessary for any answer", **not** as support for capture-specific re-reading.

## Amendment 3 (2 Oct 2026, ~20:20 IST, before any confirmatory codebook data): H9, added from the pilot
Added **after** seeing the pilot codebook result under format-robust scoring (32B, grids 0–19: A − B pooled +0.220
[+0.158, +0.283]; capture given error B − A +0.137 [+0.046, +0.224]). Labelled as pilot-derived in the paper.

| ID | Hypothesis | Primary contrast | Supported if | Falsified if |
|---|---|---|---|---|
| H9 | An extra output lookup (shared codebook) magnifies the pixel-state advantage via source-state capture | 32B, codebook mode: (a) A − B pooled over `minimal` + `noncancel3`; (b) capture given error B − A, pooled | Both CIs > 0 | Either CI includes 0 |

### Integrity note on Amendment 3 (added 2 Oct 2026, ~23:35 IST, independent review)
Git shows Amendment 3 committed at 16:16 UTC, **after** the 32B confirmatory codebook data were generated (finished
15:44 UTC). The text was written before that run, but this cannot be verified, so **H9 is not described as pre-registered
for the 32B**. InternVL's codebook data (~16:21–16:27 UTC) were produced after the commit. Paper wording: "discovered in
the 32B pilot, replicated on fresh 32B grids, then replicated in a second model after the hypothesis was committed".

## Amendment 4 (2 Oct 2026, ~22:45 IST, before any Gemma data): a model with a non-Qwen language model
InternVL3.5-8B's language model is **Qwen3-8B** (verified from its config: `Qwen3ForCausalLM`), so it is a different
vision encoder and training recipe but not a different LLM family. The pre-specified next candidate,
**Gemma-3-12B-it** (bf16; SigLIP encoder, one 896-px view, pan-and-scan off, 256 image tokens), is added under the same
rules: prefill by `choose_prefix.py` on pilot grids 0–19; admitted if image or text `minimal` accuracy ≥ 0.40 under that
prefill; confirmatory grids 100–159; colour mode A/B/H/E/G and code mode A/B/G/H/E. InternVL results remain reported
(described as "InternViT + Qwen3 LLM"). The H1 rule ("CI > 0 in the 32B and in at least one other model") is unchanged.

## Kill / narrow rules
- **M1 fails** (the 32B gap disappears under format-robust scoring): the 32B is dropped. The paper rests on 7B + non-Qwen at u ≤ 2 if H1 holds there; otherwise stop.
- **H1 fails in the 32B** at 60 grids: stop the archival paper. The fallback (user's decision) is the non-archival 4-page track.
