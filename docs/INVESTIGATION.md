# Investigation, 4–5 Oct 2026: what is new, what holds, what to claim

Scope: a fresh audit of the paper's novelty and mechanism against the 2025–2026 literature, one registered
experiment chosen to separate the live mechanistic accounts (P12, Amendment 22), and a redesign of the paper around
what survived. Every paper below was opened at its arXiv / ACL Anthology / venue page; every number comes from
`results/` through the registered analyses (`analysis/analyse_phase2.py`, sections up to `p12`) or `paper/verify_paper.py`.

**Status:** Gemma's P12 run is pending; sections marked [GEMMA] are filled in when it completes.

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

## 4–8. Theses, reviewers, blueprint, novelty sentence, verdict
[filled in after Gemma; drafts in the lab notebook]
