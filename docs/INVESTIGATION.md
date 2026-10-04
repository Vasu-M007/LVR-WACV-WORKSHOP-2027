# Investigation, 4–5 Oct 2026: what is new, what holds, what to claim

Scope: a fresh audit of the paper's novelty and mechanism against the 2025–2026 literature, one registered
experiment chosen to separate the live mechanistic accounts (P12, Amendment 22), and a redesign of the paper around
what survived. Every paper below was opened at its arXiv / ACL Anthology / venue page; every number comes from
`results/` through the registered analyses (`analysis/analyse_phase2.py`, sections up to `p12`) or `paper/verify_paper.py`.

**Status (5 Oct, 04:20 IST):** P12 complete in InternVL, the 7B and Gemma (10 arms); the 32B arm (amendment 23) passed
H12a (+0.64 at 0.8 depth), H12b, H12c and H12d (image→text +0.37). Registered outcomes: H12a (address beats colour, letter and list position) holds in the labelled-text arm of all
three models — the registered test of generality — and in InternVL's image arm; it fails in the 7B and Gemma image arms,
where the source's colour also transfers. H12b (an unmoved cell's question state makes targets stale) and H12c (a
correct address repairs 3-swap targets) hold in all ten arms. H12d (address across formats, codes): image→text in
InternVL and Gemma, text→image in Gemma only — the registered claim fails; with colour words it holds both ways in both
models. H12e (address before colour) holds in all four colour-word arms.

---

## 1. Novelty audit (closest work and what we must differ by)

| Paper (opened) | What it already establishes | Overlap with us | What we add that it does not |
|---|---|---|---|
| Oh & Demberg, arXiv 2606.08644 v2 (11 Sep 2026) | Text LLMs (Gemma-2/3, Llama-3.x) keep the original box–object bindings and apply **one** swap as a remapping at the answer position; target fetched from its original occurrence; circuit via path patching, binding-ID subspaces. Accuracy ≈ 100%; no error analysis. | **The core "re-read the original, remap at read-out" account.** | Images as the state; multi-swap endpoint-controlled **failures**; what the remap is (an address, by interchange); stale = the default address; rescue by a correct address. |
| Tang et al., ICML 2026, arXiv 2605.30233 | No incremental state; LMs aggregate relevant operations at the last token when the query appears; REMOVE uses a global suppression tag that predicts failures. Text, PUT/REMOVE/MOVE ≤ 3 ops. | Query-time aggregation; mechanism-predicted failures. | Swaps (pure remapping); images; stale errors and their cause. |
| Prakash et al., lookbacks (arXiv 2505.14685 v3; ICLR 2026) | Pointer/address/payload retrieval ("lookbacks") for belief tracking, text. | Our "address" vocabulary. | Address under spatial swaps, dereferenced into image patches; default-address failure. |
| Testa et al., Findings EMNLP 2026, arXiv 2609.05149 | Layer-wise attention knockout in video MCQ (Qwen2.5-VL-7B, LLaVA-OV): visual information is integrated at the **answer options**, not the question. | **Our code list (options) reads the state; the question alone reads little.** | Under updates, the options read the *original* state and the question supplies the move information as an address. |
| Wong, Nouwen, Gatt, Findings ACL 2026 | MCQ: winning content position early, output symbol late ("two-stage"). | "Two stages"; late code binding. | We do not present two stages as new; our index hypothesis (option position) never transfers; the letter is bound after the address. |
| Kang et al., ICLR 2026, arXiv 2601.12626 | Spatial IDs linearly bound to object-word activations in middle layers (11 VLMs). | Code-list colour words acquiring image locations. | The location bound under updates is the *original* one; the question's address must match it. |
| Assouel et al. (2506.15871 v2); Cui et al. (2603.22278 v2); Saravanan et al. (CVPRW 2025) | Content-independent position indices; vision-encoder layout; cross-modal binding IDs. | Address-like codes; cross-modal binding. | State updates; interchange of an update-derived address. |
| Li et al., EMNLP 2026, arXiv 2605.27243 v3 | Multimodal retrieval heads: sparse, causal (pooled masking), partly shared across modalities (overlap 0.18–0.64). | Head sharing across formats. | **Causal cross-format transfer** of selected heads (InternVL both ways; Gemma partly). |
| Osaka et al., arXiv 2607.12815 | Masking generated-token → image attention by depth: a finite "visual access boundary". | Our from-layer knockouts. | Our sweeps date update stages, not perception. |
| Salazar et al., arXiv 2607.03358 | Direct vs text-mediated visual routes; ablating one, the other takes over. | Caveat for knockouts. | Cited in limitations. |
| Luo et al., ICML 2025, arXiv 2410.22330 | Cross-modal patching of task vectors. | Method of our cross-format interchange. | Variable is a state address, not a task. |
| MET-Bench, ICML 2026, arXiv 2502.10886 v3 | Image-based **updates** lag text-based ones; reasoning not perception; RL does not transfer across modalities. | Multimodal entity tracking. | Image = initial state; format control; mechanism. |
| IsoBench (COLM 2024); iVISPAR (arXiv 2502.03214) | Text usually beats images (IsoBench); 2D images beat a labelled-like text list (iVISPAR). | Image vs text. | Within one task the sign flips with the text format; we do not claim to explain other benchmarks. |
| Wang & Sun, PI-LLM (ICML-25 workshop) | Restated key–value updates: errors are overwritten values. | Old values returning. | Stated repaints do **not** go stale in our models; traced swaps do. |
| LVR diagnostics: Li et al. ICML 2026 (2602.22766); Guo et al. (2606.01287); Viveiros et al. (2605.18445); Park et al. (2609.06746) | Latent visual tokens weakly used / not causally necessary. | LVR fit. | A direct test of where a silent update lives. |
| Fan et al., Recompute or Reuse? (2608.01930) | Stale textual evidence in prior CoT competes with visual recomputation. | Word "stale". | Ours is the original given state, single pass. |
| VET-Bench (2603.08436), VSTAT (2606.03920), WM-VLM (2609.34826) | Video/agentic state-tracking benchmarks; trained world-model branch. | Visual state tracking. | Silent, zero-shot, mechanism. |

**Red flags** (a reviewer who knows these will say them): (1) the remap-at-retrieval account is Oh & Demberg's;
(2) options reading the image is Testa et al.; (3) "two-stage" is Wong et al.; (4) object words carrying locations is
Kang et al.; (5) head overlap is Li et al.; (6) layer-depth masking is Osaka et al.; (7) benchmarks disagree on the
image–text direction. The paper now cites all of them and claims none of them.

## 2. Claim audit
See `docs/INVESTIGATION_claims.md` (table: claim, verdict, evidence, confound, safer wording) — summary:
supported as worded after edits: stale errors, repaint specificity, below-chance, format sign flip (code), read-out
fetch of original entries, code list vs question, colour-word reversal, causal head transfer, written reasoning.
Narrowed: "question only chooses" (now: the question carries an address — registered, 3 of 4 code arms), photos (one
registered model, partial), cross-format address (registered claim **fails**), registration wording (internal).

## 3. Experiment decision table
See `docs/INVESTIGATION_experiments.md`. Run: P12 (registered), error typology (exploratory, zero GPU).
Not run, with reasons: alias/addressability, rendered text, a fifth architecture, more grids or heatmaps.

## 4. Candidate theses
- **Conservative.** In silent multi-swap tracking the characteristic error is the queried cell's original content
  (stale), specific to traced updates and below chance in two models; knockouts show the answer is read from the
  original entries (text lines or image patches) through heads shared by both formats, and the swap steps enter only at
  the question. (Extends Oh & Demberg to images and failures.)
- **Balanced — RECOMMENDED.** Silent state tracking in VLMs is re-addressing, not updating. The question turns the swaps
  into an address of an original cell, the answer is read from the original state through that address — lines or
  image patches — and only then becomes the answer token; a stale answer is the read-out with the default address (the
  queried cell itself): copying an unmoved-cell question state produces it in every arm, and a correct address repairs
  failing 3-swap items in every arm. Scope: the address beats the colour with text states in all three models and with images in
  InternVL; with images the 7B and Gemma also carry the colour at the question; cross-format transfer is partial with
  codes (registered claim fails) and complete with colour words. The 32B (labelled text) passes every test.
- **Ambitious — NOT SUPPORTED.** A modality-independent pointer explains both the stale error and the format effect.
  The cross-format transfer fails its registered rule, and the format link is one exploratory early-layer observation.

## 5. Reviewer simulation (hostile) and the strongest evidence-based answers
**R1 Novelty.** "Remap-at-retrieval is Oh & Demberg; options reading the image is Testa et al.; spatial IDs on object
words is Kang et al.; shared heads is Li et al.; image-vs-text is IsoBench/MET-Bench. A colour-grid replication."
→ None of them analyses remapping *failures* (Oh & Demberg ≈100% on one swap) or what the remap is. We show (i)
multi-swap failures at a fixed endpoint land on the original value, below chance in two models, and not for stated
repaints; (ii) interchange moves *which original cell to read*, not its colour or the option position, before the
answer forms; (iii) copying an unmoved-cell question state produces stale answers and copying a correct address repairs
3-swap failures — the causal explanation of the error that the text-only account predicts but could not test; (iv)
the reading heads transfer causally across formats (Li et al.: correlational overlap).

**R2 Mechanism.** "Knockouts are coarse and off-distribution (backup routes); residual patching of all question tokens
replaces everything they carry; 'address' could be any correlate; effects partial; window arbitrary."
→ Controls built in and registered: ℓ = 0 patches identical embeddings (no change in any arm); a same-cell source from
another grid leaves accuracy unchanged in the window; the last-layer patch transfers the answer (positive control
≥ 0.83 in every arm). 'Address' is operational and exclusive: the target answers with *its own* colour in the source's
cell, which a transferred colour, letter or option position cannot produce; predictions are scored only where they
differ. Window and Bonferroni fixed before data. Partial effects are expected because the target keeps reading its own
steps after the patched layer. No circuit claim.

**R3 Multimodal.** "Token-aligned colour tiles are a toy; the address is computed from text steps anyway; photos are
one model and partial."
→ The answer is read from image patches (patch knockouts), and the same question state dereferences into lines or
patches (InternVL: image→text +0.28; text→image with colour words +0.23; registered cross-format claim fails, reported).
Photos: registered in the 32B, partial; limitation. Alignment is deliberate so entries are well defined.

**R4 Statistics.** "Twenty-three amendments, many tests, internal registration, an interim look."
→ Each study has its own registered primary and rule; Holm in phase 1, Bonferroni within P12; fresh grids per block;
every failure listed (Table S2); the interim look (half of one arm, a monitoring error) is disclosed and nothing changed;
registration described as internal.

**R5 LVR fit.** "A text-described update over a static image is not latent visual reasoning."
→ LVR presumes a model can hold and transform a visual state internally. We show that silent VLMs do not form an
updated scene but an address into the original one, and give the test any LVR method can apply: an updated latent state
should make the answer independent of the original entries (knockout) and make interchange carry content, not an
address. This connects to 2026 LVR diagnostics that find latents weakly used.

## 6. Paper blueprint (implemented in paper/main.tex)
- **Title:** From State Update to Stale Lookup: Diagnosing Silent State Tracking in Vision-Language Models (kept; it fits).
- **Abstract:** stale error (traced only, below chance) → text-only account as starting point → knockouts: original
  entries, shared heads → interchange: an address, before the answer → stale = default address; rescue → format sign
  flip → internal registration.
- **1 Intro:** setting; Oh & Demberg/Tang as the starting point and the three open questions; findings (i)–(v);
  contributions. **2 Related work:** text state tracking; how VLMs read images (Testa, Kang, Assouel, Osaka, Wong,
  Li); images vs text; LVR diagnostics. **3 Task and protocol.** **4 Behaviour:** 4.1 stale + repaints (+ error
  typology, exploratory); 4.2 format sign flip. **5 Mechanism:** methods; 5.1 the answer is fetched from the original
  entries (knockouts, code list vs question, colour words, shared heads, timing → supplement); 5.2 the address (P12);
  5.3 stale = default address (self, rescue); 5.4 photos and query position. **6 Written reasoning.** **7 Discussion
  and limitations.** **8 Conclusion.**
- **Main figures:** 1 teaser (b: fetch → address → answer); prompt box; operations; Table 1; repaints; sign flip; P12.
  **Supplement:** P12 method, registered-outcome table, colour-word profiles, knockout timing, heads, photos, all
  amendments and failures.

## 7. Novelty sentence
Text-only work shows that language models keep the original bindings and apply a swap when the query is answered. We
show that vision-language models do the same over visual states, and identify what the update is and why it fails:
interchange interventions show that the question turns the swaps into an address of an original cell — transferable
between items on different grids before the answer forms, and preceding the colour when colours are answered — and that
the characteristic stale error is this address left at its default, the queried cell itself: copying an unmoved cell's
question state produces it, and copying a correct address repairs failing multi-swap items. Behaviourally, multi-swap
failures at a fixed net effect land on the original value, below chance in two of four models, but not when updates
are stated, and whether images beat text depends on the text format.

## 8. Verdict
| | score | why |
|---|---|---|
| novelty | 6.5/10 | the address/default-address result and the failure analysis are new; the re-read-the-original account, option reading and head overlap are not |
| rigor | 8/10 | registered rules per study, fresh grids, positive/negative controls, all failures reported; internal registration; one disclosed interim look |
| LVR relevance | 6/10 | a direct diagnostic of where silent updates live; not an LVR method |
| generality | 6/10 | address in text arms of three LM families (Qwen2.5, Qwen3, Gemma 3) and stale-default/rescue in all ten arms; image arms mixed; one synthetic task; photos partial |
| mechanistic strength | 7.5/10 | knockouts + interchange with exclusive predictions and controls; no circuit or subspace |
| archival readiness | 7/10 | after the edits in this round and the Gemma/32B numbers |

**SUBMIT AFTER TARGETED CHANGES** (the changes are in the working tree; remaining: Gemma and 32B numbers, verifier
checks for P12, Figure 1(b) review, co-author read).

## Final question: the strongest genuinely new knowledge
For a reviewer who knows the 2025–2026 work, the new knowledge is narrow but real: in VLMs, a silent update is an
*address* the question computes into the original scene, and the signature error of silent state tracking — answering
with the queried cell's original content, below chance — is that address left at its default. This is shown causally
(an unmoved cell's question state makes items stale; a correct address repairs failing ones) and holds in every arm
tested for those two tests. Everything else — re-reading the original state, options reading the image, shared heads,
late code binding — extends or replicates 2026 work and should be presented that way. If the paper led with the format
sign flip or the knockouts alone, it would not be compelling; led by the address result, it is.

## Claims we are NOT allowed to make
See `docs/INVESTIGATION_claims.md` (end). Added after P12: "the address is shared across formats" (registered claim
failed); "the question never carries the colour" (false in the 7B image arm); any claim for Gemma or the 32B before their
P12 decisions.
