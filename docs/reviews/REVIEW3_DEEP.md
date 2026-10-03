# Deep review of the whole project (2–3 Oct 2026, written during the Gemma run)

Purpose: decide, from scratch, whether the evidence is archival-paper ready, what is strong, what is weak, how
reviewers will treat it, and which experiments must run before any writing. CPU/web only; no GPU used for this review.
Companion files: [PROGRESS.md](../PROGRESS.md) (dated log), [PREREG.md](../PREREG.md) (frozen plan + 4 amendments),
[AUDIT.md](AUDIT.md) (claim → evidence → objection matrix), `results/deep_checks.txt` (new robustness checks).

---

## 0. Verdict in one paragraph

The original idea (a *visual depth tax*) has been **properly falsified** where it can be measured (Qwen2.5-VL-32B and
InternVL3.5-8B; one-sided 95% bounds exclude any tax at 3 updates). The surviving positive finding is a **large,
replicated deficit for word-encoded grid states when a silent update must be composed with an output lookup**
(codebook mode: image − text +0.21 at 32B, +0.16 at InternVL; 58/59 and 54/56 grids; robust to readback, layout and
length). **It is not yet archival-ready**: a new check found that much of the text deficit tracks *where the queried
cell sits in the row list* (row-initial cells are fine, others collapse), so a **best-case labelled-text baseline** is
now the single most important missing control. Together with the Gemma replication (running) and one experiment that
dissects the lookup effect, the evidence would support a solid workshop paper. Without them, a careful reviewer has a
straightforward confound to point at.

---

## 1. Everything we did, what came out, and whether it still stands

| # | Step (2 Oct) | Outcome | Still valid? |
|---|---|---|---|
| 1 | Design (CP2): D4 rotations/flips, endpoint-fixed families, token-length-matched `noopK` vs `noncancelK`, shared codebook | Sound design | Superseded by the task change; design principles kept |
| 2 | Harness verification (visual tokens, batching, greedy = forced choice, vision cache bit-identical) | Passed | **Valid** (extended to InternVL and Gemma) |
| 3 | E0 feasibility: D4 ops on 7B, Qwen3-VL-8B, 2×2 grids, 32B-4bit, 7B with CoT | All at chance for u ≥ 3; 7B cannot rotate even with CoT (2/28) | **Valid negative**: the D4 version is untestable silently (appendix) |
| 4 | Pivot to tile swaps (7B, 32B) | Dynamic range at 32B; NOOP steps found to be non-inert | Numbers superseded (old prefill); the NOOP finding stands |
| 5 | Validation pilot (A/B/H/G/E + codebook, grids 0–19) | Image > text everywhere | **Superseded**: inflated by the format artefact (step 7) |
| 6 | External review 2 → validation, narrowed claims, PREREG frozen | Process | Valid |
| 7 | **M1 format fix** ("Answer: \*\*" prefill for the 32B) | Text option mass 0.06–0.25 → 0.997; 32B gaps halved; "channel" claim died | **Critical and valid**: every later number uses the fixed prefill |
| 8 | Pilots for 7B and InternVL; prefill rule; competence rule | Prefills chosen mechanically; InternVL admitted | Valid (pilot only) |
| 9 | **Confirmatory runs**, fresh grids 100–159: 32B, 7B, InternVL (93k passes) | Main evidence base | **Valid** |
| 10 | H7 CoT on 5 swaps (32B) | Both modalities at ceiling (0.95 / 1.00) | Valid but **inconclusive** |
| 11 | H8 answer-position masking (7B, colour) | Late (layers ~21–23) direct reads carry text answers and text capture; guard triggered | Valid, **guarded wording**, not on the headline effect |
| 12 | Codebook confound control (G/H/E in code mode; 32B, InternVL) | H, E ≈ text in both; G ≈ text at 32B but ≈ image at InternVL | Valid; **mechanism model-dependent** |
| 13 | Deep checks (this review): Holm, equivalence, GEE, NOOP position, error taxonomy, difficulty, cell position | See §2–§4 | Valid (CPU, existing data) |
| 14 | Gemma-3-12B (non-Qwen LLM) | Running (first attempt crashed on an image-batching bug, fixed and smoke-tested) | Pending |

---

## 2. Evidence ledger (confirmatory, 60 fresh grids; Holm across each model's 8 primaries)

| Contrast | Qwen-32B (4-bit) | Qwen-7B | InternVL-8B (Qwen3 LLM) | Gemma-12B |
|---|---|---|---|---|
| H1 image − text, pooled | **+0.044 \*** | **+0.137 \*** | +0.006 | pending |
| H2a image − ASCII | +0.032 (Holm n.s.) | **+0.157 \*** | +0.024 (n.s.) | pending |
| H2b image − padded text | **+0.043 \*** | **+0.123 \*** | −0.001 | pending |
| H3 rendered rows − text | +0.012 | **+0.063 \*** | +0.034 (n.s.) | pending |
| H4 capture given error, text − image | +0.049 (Holm n.s.) | −0.032 | **−0.063 \*** (reversed) | pending |
| H5 depth tax, u = 3 (one-sided 95% lower bound) | +0.045 (≥ +0.002) | floor | +0.045 (≥ +0.003) | pending |
| H6 inert steps amplify the gap | **+0.205 \*** | −0.202 (floor) | +0.037 (n.s.) | pending |
| H9a codebook image − text | **+0.212 \*** | **+0.047 \*** | **+0.157 \*** | pending |
| H9b codebook capture given error | **+0.103 \*** | −0.033 | +0.005 | pending |
| Codebook, per-grid consistency | 58/59 grids | 36/42 | 54/56 | pending |
| Codebook control: rendered rows behave like… | text (A − G +0.156) | n/a | image (G − B +0.114) | pending |

\* = Holm-adjusted p < 0.05 (bootstrap p-values). GEE logistic models (image × multi-swap, minimal as reference) give the
image effect *at 1 swap*: codebook odds ratios 32B 4.09 [3.42, 4.90], InternVL 2.53 [2.16, 2.97]; colour mode 32B 1.16
[0.92, 1.47] (n.s., matching the per-family bootstrap at 1 swap). [Corrected 3 Oct: an earlier sentence said the GEE
models 'agree in significance' with the pooled H1, which compares a different contrast.]

---

## 3. What the paper can and cannot claim today

**Can claim (strong):**
1. *No visual depth tax*: with the endpoint fixed, the image–text gap does not shrink as genuine silent updates are
   added (32B, InternVL: the one-sided 95% lower bounds at u = 3 are positive, +0.002 and +0.003, so no tax of any size is compatible with the data; at u = 5 the 32B bound allows at most a 2.8-point tax, near floor).
2. *Composing an update with a lookup is far harder from word-encoded states than from colour-patch states* in two
   models (large, consistent across grids, robust to readback, layout and length).

**Can claim (moderate, model-specific):** inert steps amplify the text deficit (32B, wording-dependent, see W4); the
plain image advantage depends on the model; at 32B text errors under the lookup are mostly the source colour's code.

**Cannot claim (yet or ever):** a channel (pixels vs tokens) account (H3 fails at 32B; G is model-dependent); a
mechanism for the lookup deficit; that the effects are silent-specific (H7 at ceiling); generality beyond Qwen-family
LLMs (until Gemma); anything about "visual reasoning", "visual working memory", or latent-token methods.

---

## 4. Strengths (what a reviewer will credit)

1. **An honest, pre-registered falsification**: PREREG frozen before confirmatory data, dated amendments, pilot vs
   confirmatory grids separated, falsified hypotheses reported. Rare in workshop papers.
2. **Endpoint control**: every primary family shares S₀, S_T and the answer; only the path changes.
3. **Layered controls**: layout (ASCII), length (padding), channel (rendered text), readback-conditioned analyses,
   format compliance (prefill rule with ≥ 0.97 option mass everywhere).
4. **Statistics**: 60 fresh grids, grid-clustered bootstrap, Holm correction, GEE agreement, per-grid consistency,
   equivalence bounds.
5. **Self-caught artefacts**: the M1 format artefact and two parser bugs were found and fixed before any claim.
6. **A causal intervention** (H8) with a matched irrelevant-token control and a pre-registered guard.
7. **A result that runs against the literature's default direction** (CrossMath, VISTA-Bench, MET-Bench, Spatial-Gym:
   text ≥ image), in a clearly delimited regime.

---

## 5. Weaknesses, ranked (severity · evidence · fix)

### Major: must be fixed by experiment before the claims are frozen

| ID | Weakness | Evidence | Fix (experiment) |
|---|---|---|---|
| **W-A** | **Text positional indexing confound (new).** Row-list text requires mapping a cell name to the k-th word of row r; the text deficit concentrates on non-initial positions | 32B code mode, text accuracy by position within the row: 0.49 / 0.16 / 0.11 (image 0.68 / 0.59 / 0.52); gap(later) − gap(first) +0.219 [+0.125, +0.310]. InternVL code: text 0.36 / 0.12 / 0.12 vs image 0.36 / 0.37 / 0.52, so **at row-initial cells there is no codebook gap at all**; gap(later) − gap(first) +0.364 [+0.291, +0.437]. Colour mode: present at 32B (+0.176 [+0.107, +0.249]), not significant at InternVL or 7B. [Corrected 3 Oct: earlier text said 'same pattern in colour mode and at 7B'.] | **Labelled-text baseline** ("top-left: red; top-middle: green; …"), colour + code modes, all models. If the image still wins in code mode, C2 is much stronger; if the gap closes, C2 becomes an indexing finding |
| **W-B** | **"Two families" share Qwen LLMs** | InternVL3.5-8B = InternViT + Qwen3-8B (config) | Gemma-3-12B (running) |
| **W-C** | **No mechanism for the headline effect; the rendered-text result is model-dependent** | G ≈ text at 32B, ≈ image at InternVL; H8 tested colour mode on the 7B only | (i) 2×2 design: state format (patch vs word) × codebook format (word list vs colour-patch legend) dissects lexical matching vs symbolic state; (ii) answer-position masking + linear probes in code mode on 32B / InternVL (is the *updated* colour decodable when the code is wrong?) |
| **W-D** | **The inert-step effect (H6) is wording-dependent** | 32B noop3: text capture 0.56 when both NOOPs follow the swap vs 0.31 when they precede it (image 0.31 vs 0.12); "Keep all the tiles exactly where they are" reads as "restore". Pilot: "Do nothing in this step" hurt text far less | Re-run noop3 with neutral inert wordings, or demote H6 to an appendix observation |
| **W-E** | **"Silent-specific" is untested** (CoT at ceiling) | H7: CoT 0.95 / 1.00 | CoT on an off-ceiling setting (InternVL, code mode, minimal + noncancel3) |

### Moderate: answer by analysis, framing or a cheap run

| ID | Weakness | Fix |
|---|---|---|
| W-F | H9 is pilot-derived | Already registered before confirmatory data (Amendment 3) and replicated on fresh grids and in a second model; say so |
| W-G | Pivot looks like HARKing | Lead with the falsified hypothesis; the PREREG trail is the defence |
| W-H | Small or Holm-fragile effects (H1 at 32B +0.044; H2a, H4 n.s. after Holm) | Not headline; report per model with Holm |
| W-I | **Difficulty dependence**: the image − text gap peaks at intermediate accuracy (cells with mean accuracy 0.4–0.6: mean gap +0.24; < 0.2: +0.06; > 0.6: +0.02) | Report gap vs difficulty; compare models at matched difficulty; avoid "model X has no advantage" without this |
| W-J | Tension with *VLMs Need Words* (2604.02486): VLMs convert visual entities into word labels | Our data refine it: *given* words at fixed positions behave worse under update + lookup than internally derived labels. Discuss directly; W-A/W-C experiments test it |
| W-K | 32B is NF4 4-bit | 7B and Gemma are bf16; optional 8-bit spot check |
| W-L | Prefill dependence (2× change at 32B) | Pre-data rule, both prefills in the appendix, 7B unchanged under both |
| W-M | One prompt template, one rendering (grid aligned to Qwen's 28-px patches), colours only | Paraphrase + misaligned rendering subset; shapes instead of colours (optional). InternVL/Gemma resize images, so they are already unaligned |
| W-N | Toy task; swaps = boxes / tracking-shuffled-objects; permutation composition is beyond fixed-depth transformers (Merrill et al., ICML 2024) | Position as a controlled diagnostic of the modality question, not a new task; cite the lineage |
| W-O | H8 guard triggered; 7B; colour mode | Word as "late direct access is necessary"; the code-mode test (W-C) is the real mechanism test |
| W-P | Fit to LVR ("this is not latent visual reasoning") | Frame silent single-pass updating as latent computation over an evolving visual state; mechanism evidence (W-C) makes the fit concrete |
| W-Q | Workshop page not re-located in this session | Need the CFP URL for the template, page limit and anonymity rules (earlier session recorded an archival 8-page and a non-archival 4-page track) |

Minor: codebook letters equal to the colour's initial (22/600 items; text worse there, too few to matter); middle-left
readback errors in row formats (handled by the readback filter).

---

## 6. How the paper will likely be treated (simulated reviewers)

| Reviewer | Will like | Will attack | Verdict today → after the must-do experiments |
|---|---|---|---|
| LVR / latent-reasoning researcher | Silent computation; evolving state; causal masking | "Where is the latent *visual* reasoning? Mechanism of the headline effect?" (W-C, W-P) | borderline → weak accept |
| Methods / statistics | Pre-registration, endpoint control, CIs, Holm | **Positional indexing (W-A)**; NOOP wording (W-D); pilot-derived H9 (W-F) | weak reject → accept |
| VLM evaluation | Counter-direction to CrossMath / MET-Bench | "Qwen-only" (W-B); "silent-only, CoT untested" (W-E); "VLMs Need Words" (W-J) | borderline → weak accept |

Rough judgement, not a forecast: as it stands the most likely outcome is **borderline**, with W-A or W-B as the stated
reason for rejection. With W-A, W-B and W-C addressed, it becomes a **solid workshop accept**: a falsified hypothesis plus
a robust, dissected effect with a mechanism hint.

---

## 7. Is it feasible, and what must run before writing?

Writing takes ~1 day once the claims are frozen; the experiments below decide the claims.

| Priority | Experiment | Answers | GPU (approx.) |
|---|---|---|---|
| **P0** | Gemma-3-12B confirmatory | W-B | running (~70 min) |
| **P1** | **Labelled-text baseline** (L: reading order; L2: shuffled order), colour + code, all four models. Code ready (`L_txt_labelled`, `L2_txt_labelled_shuf`), not run | W-A (the biggest open threat) | ~40 min |
| **P2** | **2×2 lookup dissection**: state (patch / word) × codebook (word list / patch legend), 32B + InternVL (+ Gemma) | W-C (lexical match vs symbolic state) | ~1.5 h |
| **P3** | Code-mode mechanism: answer-position masking (state vs control) + linear probes for the updated colour, 32B or InternVL | W-C, W-O, W-P | ~2 h |
| P4 | Neutral inert-step wordings (noop3), 32B + InternVL | W-D | ~30 min |
| P5 | CoT off-ceiling (InternVL, code mode) | W-E | ~45 min |
| P6 | Paraphrase + misaligned rendering subset | W-M | ~45 min |
| P7 (optional) | Shapes instead of colours | W-M | ~1.5 h |

**Must-do before claims are frozen: P0–P3.** P4–P6 are strongly recommended; each is cheap. Total ≈ 6–8 GPU hours,
i.e. Saturday plus Sunday morning, leaving Sun–Mon for writing and Tue–Thu for hostile review, citations and polish
(target Fri 9 Oct 18:00 IST; hard deadline Sun 11 Oct 17:29 IST).

**Decision points for the user (at the review):**
1. Approve P1–P3 as must-do (and which of P4–P7).
2. Framing after P1: if labelled text closes the gap, the paper becomes "no depth tax + positional-indexing failure of
   text states under composition"; if not, "no depth tax + update–lookup composition deficit for word-encoded states".
3. Whether H6 stays in the paper (it is wording-dependent) or moves to the appendix.
4. Workshop CFP link (template, page limit, anonymity).

---

## 8. Literature checked in this review (all verified on arXiv/ACL pages unless marked)

Directly relevant and verified: MET-Bench 2502.10886 (shell game and state modality; text > image with CoT);
CrossMath 2604.16256 (text > image, matched information); VISTA-Bench 2602.04802 (pure text > rendered text);
Spatial-Gym 2604.09338; Recompute or Reuse? 2608.01930; Reasoning Dynamics 2604.14888; Reason Through the Latent!
2609.06746; Beyond Visual Memory 2606.01287; Do LMs Track Entities Across State Changes? 2605.30233 (ICML 2026;
parallel aggregation at the last token); retrieval-conditioned rebinding circuit 2606.08644; Semantic Fixation
2604.12119; Which Source Wins? 2608.17205; **VLMs Need Words 2604.02486**; latent multi-hop 2402.16837; two-hop latent
reasoning 2411.16353; **The Illusion of State 2404.08819 (ICML 2024)**; VLM Stroop / conflict papers 2505.18969,
2510.24804. Also verified (3 Oct): Kim & Schuster ACL 2023 (pp. 3835–3855); IsoBench COLM 2024 (2404.01266); VisTIRA 2601.14440;
Liu et al. ICLR 2023 (2210.10749). Still to verify: the BIG-bench (TMLR 2023) citation for tracking_shuffled_objects. **No prior work found that shows C2.**

---

## 9. Experiment designs (ready to implement after the review; each pre-registered as an amendment before it runs)

All on confirmatory grids 100–159 unless noted, same prefill rule, grid-clustered bootstrap (4,000), Holm within the
experiment. "Pooled" = minimal + noncancel3, as in PREREG.

**P1. Best-case text baseline (W-A).** New conditions L (`top-left: red`, one line per cell, reading order) and L2
(same lines, fixed random order). Colour + code modes, all six families, 32B / InternVL / Gemma / 7B.
- Primary: code mode, A − L pooled. Secondary: L − B, L2 − L, per-cell accuracy profile of L.
- Decision: A − L CI > 0 and ≥ ½ of A − B → the composition deficit is *not* an indexing artefact (C2 stands as worded).
  A − L CI includes 0 → C2 is reframed as "positional indexing of word-encoded states breaks under composition".
  L2 ≈ L → serial position is irrelevant once cells are named.

**P2. 2×2 lookup dissection (W-C).** State format {colour patches (A), named words (L)} × codebook format {word list
(current), colour-patch legend (an image of the 9 colours, each with its letter)}. The grid image stays identical to A
(legend passed as a second image).
- Predictions: a *lexical-shortcut* account (state word "red" matches codebook word "red" and its code is copied)
  predicts that L + patch legend improves and A + patch legend does not; a *symbolic-state* account predicts that L stays
  low with either codebook. Primary: the state × codebook interaction on accuracy (pooled), code mode.
- Needs multi-image support in the harness (Qwen2.5-VL, InternVL and Gemma processors all accept it).

**P3. Mechanism in code mode (W-C, W-O, W-P).** On the model with the largest effect (32B; InternVL as replication):
- (a) answer-position masking of the state tokens vs an equal-size control, layers ≥ ℓ (sweep), code mode, A and B/L;
  outcome = source-code errors and accuracy.
- (b) Linear probes at the answer position, every layer: decode the **updated** colour (target) and the **source**
  colour; train on grids 100–139, test on 140–159. Key test: on text items answered with the *source* code, is the
  *target* colour still decodable? Yes → "computed but not used" (a utilization failure, cf. latent multi-hop work);
  no → the update itself fails under the lookup prompt. Probes are paired with (a), since probes alone are not causal.

**P4. Inert-step wording (W-D).** noop3 with three inert wordings: original ("Keep all the tiles exactly where they
are."), neutral ("Do nothing in this step."), irrelevant ("Take a short pause."); swap position balanced; A vs B; colour
mode; 32B, InternVL, Gemma. H6 stays in the main text only if the amplification holds for the neutral wording.

**P5. CoT off-ceiling (W-E).** InternVL and Gemma, code mode, minimal + noncancel3, 40 paired items per family, greedy,
up to 1,200 tokens, robust parser. Primary: silent A − B gap minus CoT A − B gap on the same items. Prediction: the
gap shrinks or reverses under CoT (regime dependence, reconciling with MET-Bench / CrossMath).

**P6. Robustness (W-M).** Code mode, pooled families, 32B + InternVL: two paraphrases of the instruction and question;
a misaligned grid (490 px, 7-px offset); digit codes instead of letters. Decision: the sign holds and ≥ 50% of the
effect is retained in every variant.

**P7 (optional). Content other than colour (W-M).** Nine black shapes (circle, square, triangle, star, heart, cross,
diamond, moon, arrow) drawn vs named; code mode; 32B + InternVL.

| Exp | GPU (approx.) | Changes the claims? |
|---|---|---|
| P1 | 40 min | **Yes**: decides the C2 wording |
| P2 | 1.5 h (+30 min code) | **Yes**: decides the mechanism story |
| P3 | 2 h (+1 h code; probes on CPU) | Yes: adds the mechanism section |
| P4 | 30 min | Decides whether H6 stays in the main text |
| P5 | 45 min | Decides the "silent-specific" claim |
| P6 | 45 min | Robustness only |
| P7 | 1.5 h | Generality only |
