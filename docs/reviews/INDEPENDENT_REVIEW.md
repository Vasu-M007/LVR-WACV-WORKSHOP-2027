# Independent review of the LVR project (written Fri 2 Oct 2026, ~23:30 IST, before continuing on Sat 3 Oct)

**Stance.** This review treats the project as if written by someone else. Every number below was re-computed from the raw
result files by `verify_claims.py` (**53 / 53 PASS**, output in `results/verify_claims.txt`). Every proposed experiment
was checked against the code that would run it, and the pre-registration was checked against git commit times. Where
earlier documents were wrong, this review says so. No GPU was used; all runs are stopped.

---

## 1. Verdict

1. **The original research question is answered, and the answer is no** (in this task): with the endpoint fixed, giving
   the grid as an image does not make silent multi-step updating degrade faster than giving it as text, in Qwen2.5-VL-32B
   and InternVL3.5-8B. This is a clean, pre-registered, verifiable null with equivalence bounds.
2. **The positive finding proposed as the new headline (update + lookup breaks text states) is real as a behavioural
   effect but not yet interpretable.** This review confirms that a large part of it, and **in InternVL all of it**, sits at
   cells that require positional indexing into the row list. Until a labelled-text baseline is run, the effect could be a
   property of the row-list text format rather than of word-encoded states in general.
3. **Generality is narrower than the documents implied.** All admitted models have Qwen-family LLMs. Gemma-3-12B failed
   the pre-registered competence rule; Gemma-3-27B is downloaded but untested.
4. **One integrity issue must be stated in the paper:** H9 (the codebook hypothesis) cannot be shown to have been
   registered before the 32B confirmatory codebook data existed (§3).
5. **Archival readiness: not yet.** The evidence supports a workshop paper only after (a) the labelled-text baseline,
   (b) a working non-Qwen-LLM model or an explicit scope restriction, and (c) honest relabelling of H9. A mechanism
   experiment would move it from "acceptable" to "good".

---

## 2. What was done, re-checked step by step

| Step | What the documents claim | Re-check | Keep / demote / drop |
|---|---|---|---|
| D4 rotations/flips (E0, 7B, Qwen3-VL-8B, 2×2, 32B-4bit) | Infeasible silently; 7B fails rotations even with CoT | Consistent with logs and PROGRESS | **Keep** as a short appendix negative |
| Swap pivot + first pilots | Image > text, channel effect | Measured under a broken prefill (text option mass 0.06–0.25) | **Drop** those numbers; keep only the history |
| M1 format fix | Fixed prefill halves the 32B gap; option mass ≥ 0.97 | Confirmed (pilot and confirmatory option masses) | **Keep**: a methods point every reader should see |
| Confirmatory runs (grids 100–159; 32B, 7B, InternVL; 93,240 passes) | PREREG verdicts in AUDIT / REVIEW3 | All 20 contrast checks reproduce exactly | **Keep** |
| H7 CoT, 5 swaps, 32B | Inconclusive (ceiling) | CoT 0.95 / 1.00; silent 0.20 / 0.20 on the same items; 80 / 80 parse | **Keep** as inconclusive |
| H8 masking, 7B colour | Late direct reads carry text answers; guard triggered | Reproduces (+0.262; state-mask accuracy 0.149; ≈ 0 from layer 24) | **Keep** with guarded wording; note it is not on the headline effect |
| Codebook confound control | Layout, length ruled out; rendered rows model-dependent | Reproduces (32B A − G +0.156; InternVL G − B +0.114) | **Keep**; but see §4.3: G is also a row list, so it does not separate channel from indexing |
| Deep checks | Holm, equivalence, GEE, NOOP position, difficulty, cell position | Reproduce; two interpretive sentences were wrong (§4.2) | **Keep** after corrections |
| Gemma-3-12B | Non-Qwen-LLM replication | Failed competence (u = 1: 0.29 / 0.25 and 0.29 / 0.30 under the two prefills) | **Report** the failure; not a replication |

---

## 3. Pre-registration integrity (git commit times vs data generation)

| Amendment | Committed (UTC) | Data it governs | Verifiably before the data? |
|---|---|---|---|
| Original PREREG (H1–H8) | 13:59 | Confirmatory runs started 14:41 | **Yes** |
| 1: prefill rule, items, statistics | 14:18 | 14:41 onwards | **Yes** |
| 2: H8 specification | 16:16 | H8 ran 16:27–16:50 | **Yes** |
| 3: **H9 codebook** | **16:16** | 32B confirmatory codebook data **finished 15:44** | **No** for the 32B (the text was written before the run but committed after it, so this cannot be shown). **Yes** for InternVL (its codebook data were produced ~16:21–16:27), but the amendment names only the 32B |
| 4: Gemma-3-12B | 16:57 | Gemma data from 17:35 | **Yes** |

**Consequence for the paper:** H9 must be described as *"discovered in the 32B pilot; replicated on fresh 32B grids; then
replicated in a second model after the hypothesis was committed"*. It must not be called pre-registered for the 32B.

---

## 4. Claim-by-claim validation

### 4.1 Confirmed (numbers reproduce and the interpretation holds)

- **No depth tax** (32B, InternVL): one-sided 95% lower bounds of [A−B] (noncancel3) − [A−B] (minimal) are +0.002 and
  +0.003. *Scope limit:* this is measured at 3 swaps with mean accuracy 0.30 (32B) and 0.21 (InternVL); at 5 swaps both
  models are near floor (0.20, 0.13; chance 0.111), so the u = 5 bound is weak. The claim is "no depth tax for 1–3 swaps
  in this task", not a general law.
- **Codebook (update + lookup) effect**, behaviourally: 32B +0.212 [+0.186, +0.238], InternVL +0.157 [+0.132, +0.184];
  58/59 and 54/56 grids; composition shortfall text 0.459 vs image 0.195 (32B), 0.118 vs −0.076 (InternVL).
- **Plain image advantage is model-dependent** (7B +0.137, 32B +0.044, InternVL +0.006 n.s.).
- **Inert-step amplification at 32B** (+0.205 [+0.167, +0.245]), *with* the wording caveat below.
- **InternVL3.5-8B's LLM is Qwen3** (config `qwen3`). **Gemma-3-12B fails competence.**

### 4.2 Corrected (earlier documents were wrong or imprecise)

| Earlier statement | Problem | Correction (now in REVIEW3_DEEP.md) |
|---|---|---|
| "GEE models agree in sign and significance" | The GEE image term is the effect *at 1 swap*, not the pooled H1; at 32B colour it is n.s. (OR 1.16 [0.92, 1.47]) | Reworded |
| "Positional pattern: same in colour mode and at 7B" | Colour mode: significant only at 32B (+0.176 [+0.107, +0.249]); InternVL −0.013 n.s.; 7B +0.065 n.s. | Reworded with numbers |
| "Pilot: 'Do nothing in this step' hurt text far less" (W-D) | That pilot used the broken "Answer:" prefill at 32B | Treat as weak evidence; P4 is needed before keeping H6 |
| H9 "registered before confirmatory data" (PROGRESS, Amendment 3) | Not verifiable for the 32B (§3) | Relabel as above |

### 4.3 New problems found in this pass

1. **The codebook effect is concentrated at non-initial row positions.** Code mode, accuracy by the queried cell's
   position within its row (1st / 2nd / 3rd word):

   | | Text | Image | Gap(later) − gap(first) |
   |---|---|---|---|
   | 32B | 0.49 / 0.16 / 0.11 | 0.68 / 0.59 / 0.52 | +0.219 [+0.125, +0.310] |
   | InternVL | **0.36** / 0.12 / 0.12 | **0.36** / 0.37 / 0.52 | +0.364 [+0.291, +0.437] |
   | 7B | 0.14 / 0.10 / 0.10 | 0.25 / 0.23 / 0.18 | +0.005 (n.s., near floor) |

   In InternVL there is **no** codebook gap at row-initial cells. At 32B a gap of ~0.19 remains there, so part of the 32B
   effect survives indexing, but the bulk does not. This is the most important open threat.
2. **The rendered-rows control (G) does not separate channel from indexing**, because G is also a row list. The
   "model-dependent G" result therefore cannot be read as a channel finding.
3. **The positional pattern was discovered on grids 100–159.** Testing the labelled-text fix on the same grids reuses
   the image and text data that generated the hypothesis; a clean test needs **fresh grids** (160–219).
4. **Difficulty dependence**: the image − text gap is largest where mean accuracy is 0.4–0.6 (+0.24) and small near floor
   or ceiling (+0.06, +0.02). Cross-model contrasts (e.g. "InternVL has no plain advantage") may partly reflect where
   each model sits on this curve.
5. **Code issues that would break the planned runs** (all found by reading the code, none run yet):
   - `harness.py` 4-bit loading skips `visual` and `lm_head`; Gemma's modules are `vision_tower` and
     `multi_modal_projector`, so **Gemma-3-27B in 4-bit would quantise its vision encoder**. Must fix before running.
   - `attnmask.py` masks only `Qwen2_5_VLAttention`; InternVL needs `Qwen3Attention`, Gemma `Gemma3Attention`.
   - The vision-feature cache key assumes one image per item; P2's second (legend) image needs the cache off or a new key.
   - The CoT parser accepts only colour words; code-mode CoT (P5) needs letters.

### 4.4 Literature claims

Verified on primary pages: MET-Bench, CrossMath, VISTA-Bench, Spatial-Gym, VisTIRA, IsoBench, *Recompute or Reuse?*,
*Reasoning Dynamics*, *Reason Through the Latent!*, *Beyond Visual Memory*, *Do LMs Track Entities Across State Changes?*
(ICML 2026), rebinding circuit, Semantic Fixation, *Which Source Wins?*, **VLMs Need Words**, latent multi-hop, two-hop
latent reasoning, *The Illusion of State* (ICML 2024), *Transformers Learn Shortcuts to Automata* (ICLR 2023), Kim &
Schuster (ACL 2023), VLM Stroop papers. **Still unverified:** the BIG-bench (TMLR 2023) reference. "No prior work shows
the codebook effect" rests on web search only; a deeper pass is needed during writing. **The LVR workshop CFP page was
not re-located this session**: the template, page limit and anonymity rules must be confirmed from its URL.

---

## 5. The to-do list, validated

GPU times are re-estimated from measured throughput (32B: ~6 image items/s, ~15–18 text items/s; InternVL: ~21 image,
~50–60 text; 7B: ~31 mixed). P1 and P2 are costed on **fresh grids 160–219** (A, B and the new conditions re-run there).

| ID | Question it answers | Design OK? | Code needed | GPU | Priority |
|---|---|---|---|---|---|
| **P1** labelled text (L reading order, L2 shuffled) | Is the codebook (and plain) text deficit an indexing artefact? | Yes; decision rule pre-specified. Run on fresh grids | Ready (verified additive) | 32B ~55 min, InternVL ~15, 7B ~20 | **Must** |
| **G27** Gemma-3-27B (4-bit) | Non-Qwen-LLM generality | Needs a new amendment (not pre-specified); competence rule first | Fix the 4-bit skip list; add the model id | pilot ~15 min; full run 1–2.5 h | **Must** (or restrict scope) |
| **P2** state format × codebook format | Lexical copying vs symbolic state | Add the zero-swap readback for every cell of the 2×2, so composition shortfall (not raw accuracy) is compared: a patch legend may simply be harder to read | Multi-image support; cache off for 2-image items | ~1.5 h | Should |
| **P3** code-mode masking + probes | Mechanism of the composition failure | Yes; add a label-shuffled probe baseline and a partner-colour control | Class names for InternVL / Gemma; hidden-state dump (~0.7 MB per item at 32B) | ~2 h | Should (strongly, for LVR) |
| P4 inert-step wording | Is H6 a wording artefact? | Yes | NOOP text as a parameter | ~30 min | Should, or drop H6 |
| P5 CoT off-ceiling | Is the effect silent-specific? | Risk of ceiling again; use InternVL code mode (silent ~0.42) | Letter parser | ~45 min | Nice |
| P6 robustness | Paraphrase, misalignment, digit codes | Yes | Small | ~45 min | Nice |
| P7 shapes | Beyond colour | Yes | Rendering | ~1.5 h | Optional |

**Minimum path that makes the paper defensible (~3 GPU hours):** P1 on fresh grids (32B + InternVL) → Gemma-27B
competence pilot (and, if admitted, A/B/L colour + code on fresh grids) → freeze claims. **Recommended path (~6–7 GPU
hours):** add P3 (32B) and P4. P2, P5, P6, P7 only if budget allows.

---

## 6. How the paper changes depending on P1

| P1 outcome (code mode, fresh grids) | Paper's headline |
|---|---|
| Image still beats labelled text clearly (A − L ≥ ½ of A − B, CI > 0) | *No depth tax; composing a silent update with a lookup is much harder from word-encoded states than from perceptual states, beyond any indexing cost.* Strongest version |
| Labelled text closes the gap | *No depth tax; text-state failures under composition come from positional indexing of row-list text, which images avoid.* Smaller but honest, with a clear practical message for state formats |
| Mixed (closes in InternVL, not in 32B) | Report per model; the 32B residual becomes the headline effect, scoped to one model |

All three are publishable as a careful workshop paper; the first is the strongest. **The depth-tax answer does not
depend on P1.**

---

## 7. Decisions needed from the user before continuing

1. **GPU budget for Saturday**: the minimum path (~3 h) or the recommended path (~6–7 h)?
2. **Fresh grids for P1** (cleaner, ~2× the GPU of reusing grids 100–159)? Recommended: yes.
3. **Gemma-3-27B**: admit it under a new amendment with the same competence rule? If it also fails, the paper states
   "Qwen-family LLMs only" as a limitation.
4. **H6** (inert steps): run P4 or move H6 to the appendix?
5. **Workshop CFP link**, to confirm the template, page limit and anonymity rules.
