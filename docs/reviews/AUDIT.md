# Claim–evidence–objection audit (started 2 Oct 2026, ~22:25 IST)

Rule for the paper: **nothing enters the draft without a row here.** Every claim points to a result file, a contrast and a
CI; every anticipated reviewer objection points to the experiment that answers it or to a stated limitation.
Status: ✅ evidence in hand · ⏳ running / queued · 🔲 to do · ⚠️ limitation (stated, not fixed).

## 1. Claims (provisional until the codebook control, H8 and the non-Qwen-LLM model are in)

| ID | Claim (paper wording, draft) | Evidence (file → contrast → 95% CI) | Status |
|---|---|---|---|
| C1 | **No visual depth tax:** with the endpoint fixed, the image–text gap does not shrink as genuine silent updates are added | `swap_confirm` → [A−B] (noncancel3) − [A−B] (minimal): 32B +0.045 [−0.007, +0.097]; InternVL +0.045 [−0.005, +0.090]. noncancel5: +0.012 [−0.035, +0.058]; +0.052 [+0.007, +0.097]. Same vs filler3. | ✅ (7B at floor: excluded) |
| C2 | **Composing a silent update with a lookup breaks token-encoded states far more than pixel-encoded states** | `swap_confirm` code mode → A − B pooled: 32B +0.212 [+0.186, +0.238], InternVL +0.157 [+0.132, +0.184]; readback-filtered +0.216 / +0.156. Shortfall vs independence: 32B text 0.459 vs image 0.195; InternVL 0.118 vs −0.076 | ✅ behaviour; ⏳ codebook control decides the wording; 🔲 non-Qwen-LLM replication; 🔲 mechanism |
| C3 | Under update + lookup, text errors are mostly the source colour's code (Qwen-32B) | capture given error B − A +0.103 [+0.058, +0.148] (32B); InternVL +0.005 (n.s.) | ✅ as a **model-specific** observation only |
| C4 | Inert procedural steps amplify the text deficit (Qwen-32B) | H6 +0.205 [+0.167, +0.245]; InternVL +0.037 [+0.000, +0.073]; 7B floor | ✅ model-specific |
| C5 | The plain image advantage is model-dependent | H1: 7B +0.137, 32B +0.044, InternVL +0.006 (n.s.) | ✅ |
| C6 | The plain 32B advantage is not layout or length; it is not the pixel channel per se | H2 ✔ (A − H +0.032 [+0.002, +0.060]; A − E +0.043); H3 ✘ (G − B +0.012 n.s.) | ✅ (A − H marginal) |
| C7 | The effects are specific to silent computation | H7: CoT at ceiling (A 0.95 / B 1.00, silent 0.20 / 0.20) | 🔲 needs an off-ceiling CoT test |
| C8 | (7B, colour mode) The answer position reads the given state directly in late layers (~21–23 of 28); in text, blocking this read removes most source-state answers, in images it does not | `h8_mask` → capture(control) − capture(state), ℓ = 14: +0.262 [+0.232, +0.291]; guard triggered (accuracy 0.149), so worded as 'access is necessary for the answer', not capture-specific | ✅ (guarded wording); 🔲 code-mode test on 32B / InternVL (W3) |

## 2. Anticipated objections

| # | Objection (as a reviewer would write it) | Answer | Status |
|---|---|---|---|
| W1 | "Two lists of colour words in the text+codebook prompt cause interference; not a modality effect" | Codebook control done: H, E ≈ text in both models (layout, length ruled out); rendered rows (one token list) ≈ text at 32B (A − G +0.156) but ≈ image at InternVL (G − B +0.114) → interference is not the 32B explanation; the account is model-dependent | ✅ (model-dependent) |
| W1b | **"Text requires positional indexing (cell name → k-th word of row r); that, not modality, drives the deficit"** (found 3 Oct in deep checks) | Text accuracy by queried cell: row-initial cells fine, others collapse (32B code: TL 0.62, ML 0.42, BL 0.39 vs 0.06–0.28). Fix: labelled-text baseline L ("top-left: red", reading order) and L2 (shuffled order), colour + code, all models | 🔲 **P1, top priority** (code ready, not run) |
| W1c | "Inert steps are read as 'restore'" (H6 wording) | 32B noop3: text capture 0.56 when NOOPs follow the swap vs 0.31 when they precede it; neutral wordings needed | 🔲 P4 |
| W1d | "Gap differences between models are difficulty artefacts" | Gap by mean accuracy: < 0.2: +0.06; 0.2–0.4: +0.11; 0.4–0.6: +0.24; > 0.6: +0.02 | 🔲 analysis + framing |
| W1e | "VLMs Need Words (2604.02486) says VLMs turn images into words" | Discuss: given words at fixed positions behave worse under composition than internally derived labels; P1/P2 test it | framing |
| W2 | **"Both 'families' use Qwen LLMs"** (InternVL3.5-8B = InternViT + Qwen3-8B, verified from config) | Gemma-3-12B-it (PREREG's pre-specified next candidate); fallback Idefics3-8B (Llama 3) by Sat 10:00 IST | 🔲 waiting on HF access |
| W3 | "No mechanism for the headline effect; LVR wants interpretability" | Probe for the *updated* colour at the answer position in code mode (text vs image); if decodable but the code is wrong → composition/utilization failure. Pair with answer-position masking in code mode (probes alone are not causal: *Reason Through the Latent!*) | 🔲 Sat |
| W4 | "Image wins only because CoT is banned; MET-Bench finds text ≫ image with CoT" | CoT on an off-ceiling setting (InternVL or 7B, code mode); expected regime flip | 🔲 Sat |
| W5 | "One prompt template; the grid is perfectly aligned to Qwen's 28-px patches" | Paraphrase check + misaligned / rescaled rendering on a subset. (InternVL / Gemma already resize, so they are unaligned) | 🔲 Sat |
| W6 | "Colour-specific: pixels encode colour directly" | Shapes instead of colours (optional) | 🔲 optional |
| W7 | "32B is 4-bit" | 7B bf16 and InternVL bf16 agree in direction where in range; optional 8-bit spot check | ⚠️ / optional |
| W8 | "This is not latent visual reasoning" | Silent single-pass updating = latent computation over an evolving state (LVR theme); W3 + W4 make it concrete | framing |
| W9 | "HARKing: the hypothesis changed" | Falsified hypothesis reported as a result; PREREG + dated amendments; pilot vs confirmatory grids; H9 flagged pilot-derived | framing (evidence trail exists) |
| W10 | "Many comparisons" | Holm across H1–H9 primaries; all else labelled exploratory | 🔲 analysis |
| W11 | "No-tax bound is weak at 5 swaps (near floor)" | Equivalence bound stated for u = 3; floor reported | 🔲 analysis |
| W12 | "Small 32B effects" | Not the headline; reported per model | framing |
| W13 | "Results depend on the answer prefill" | Pre-data prefill rule; both prefills reported; 7B identical under both | appendix |
| W14 | "The original length-matched (NOOP) contrast would show a depth tax" | NOOP steps are not inert (H6); decision to use minimal/filler3 was made on pilot data before confirmatory data (PROGRESS 2 Oct ~18:10) | framing + appendix |
| W15 | "Toy task; swaps = boxes / tracking-shuffled-objects" | Positioned as a controlled diagnostic; cite Kim & Schuster 2023, BIG-bench, Tang et al. ICML 2026, MET-Bench | ⚠️ + related work |
| W16 | Fabricated or wrong citations | Every reference verified against the paper itself before it enters the draft | process |
| W17 | "Readback differs between conditions" | Readback-filtered analyses for every headline contrast | ✅ |

## 3. Related work verified so far (2 Oct)
MET-Bench (2502.10886; state-modality experiment uses CoT); CrossMath / "Do VLMs truly perform vision reasoning?"
(2604.16256); VISTA-Bench (2602.04802); Spatial-Gym (2604.09338); Recompute or Reuse? (2608.01930); Reasoning Dynamics
(2604.14888); Reason Through the Latent! (2609.06746); Beyond Visual Memory (2606.01287); Do LMs Track Entities Across
State Changes? (2605.30233, ICML 2026); retrieval-conditioned rebinding circuit (2606.08644); Semantic Fixation
(2604.12119); Which Source Wins? (2608.17205); latent multi-hop (2402.16837); two-hop latent reasoning (2411.16353).
Verified 3 Oct: Kim & Schuster ACL 2023 (pp. 3835–3855); IsoBench (COLM 2024, 2404.01266); VisTIRA (2601.14440); Liu et al. ICLR 2023 (2210.10749); Merrill et al. ICML 2024 (2404.08819); VLMs Need Words (2604.02486); VLM Stroop papers (2505.18969, 2510.24804). Still to verify: BIG-bench (TMLR 2023) citation for tracking_shuffled_objects.
**No paper found showing the C2 effect** (web search; a deeper pass is planned during writing).
