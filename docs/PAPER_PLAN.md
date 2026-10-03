# Paper plan (draft, 3–4 Oct 2026; freeze Tue 6 Oct 12:00 IST)

Working title: **From State Update to Stale Lookup: Diagnosing Silent State Tracking in Vision-Language Models**

All numbers in the paper come from `results/phase2_report.txt` (registered analyses), `figures/make_figures.py`
and `figures/make_tables.py`. Nothing is typed by hand. Status labels: **[reg]** = registered before its data
(see `docs/PREREG.md`), **[disc]** = discovery, **[expl]** = exploratory.

## One-paragraph story
Vision-language models are asked to update a scene silently: a 3×3 grid of colours, a list of swaps, one question.
(1) Whether a picture beats text depends on the text: images beat row-list text but tie or lose to labelled text in
all four models, and the sign of the "modality gap" flips **[reg]**. (2) As swaps accumulate with the net change held
fixed, models increasingly answer with the queried cell's **original** colour; two models fall below chance
**[disc → reg replication]**. (3) Causally, the answer is read at question time from the **original** state, text or
image, through attention heads shared by both formats (causal transfer in InternVL and Gemma); the swap steps only
decide which entry is read, and they are needed until about half depth in all three models; without them the queried
cell's own entry wins **[reg]**. (4) Writing out the reasoning removes
most stale answers in two models; in Gemma the model writes the correct grid and still answers with the original
colour **[reg + expl]**. (5) With the number of operations fixed, stated updates (repaints) leave almost no stale
answers (≤ 0.06 in 7 of 8 model × format cells): the failure is specific to updates that must be traced **[reg]**.
(6) Naming the queried cell before the state reduces stale answers; naming it once the
state is in context anchors the original value (more stale answers in 3 models) **[reg]**.

## Contributions (three, as the external review advised)
1. **The modality gap depends on text addressability.** Controlled comparison, 4 models, 2 answer modes, shapes.
2. **Stale-state capture in silent multimodal state tracking**, with its causal route: a question-time lookup of the
   original state, carried by heads shared across text and image, steered late by the move information.
3. **Silent vs written reasoning** dissociation and its exception (Gemma's written override).

## Figures and tables (8 pages; references extra)
| # | File | Claim | Section |
|---|---|---|---|
| Fig 1 | `fig_mechanism` | overview: task, two-stage lookup, knockout outcomes | 1 Intro |
| Fig 2 | `fig_signflip` | format flips the sign | 4.1 |
| Fig 3 | `fig_operations` | stale answers grow with operations; model-specific | 4.2 |
| Fig 4 | `fig_knockout` | question route carries the stale value; correct value also read there | 5.1 |
| Fig 5 | `fig_timing` | entries fetched first, move information later | 5.2 |
| Fig 6 | `fig_heads_internvl35` (+ `fig_heads_gemma3` in the supplement or as a second row) | shared lookup heads, causal transfer in two families | 5.3 |
| Fig 7 | `fig_paint` (column) | stated vs traced updates, same number of operations | 4.3 |
| Fig 8 | `fig_written` | silent vs written; Gemma's override | 6 |
| Tab 1 | `table_summary.tex` | all models at a glance | 4 |

Supplement: probes (P3b), P3a′ (failed positive control), attention-balance AUCs (1 of 3 models), all amendments,
dropped experiments, the second head figure, prompts, item counts, compute.

## Section budget
1 Intro (0.9 p) · 2 Related work (0.6 p; `docs/RELATED_WORK.md`) · 3 Task and protocol (1.0 p) · 4 Behaviour
(1.6 p) · 5 Mechanism (2.2 p) · 6 Written reasoning (0.6 p) · 7 Discussion and limits (0.6 p) · 8 Conclusion (0.2 p).

## Limitations to state up front
One synthetic task family with two operation types (swaps, repaints); three of four language models are Qwen-family;
two large models run in 4-bit; attention weights are a weak address signal (1 of 3 models); the written-grid
override rests on 22 Gemma cases; registration is internal (git timestamps), not an external registry.

## Novelty against precedent (gap 3: what we may and may not claim)
Text-only precedent: Oh & Demberg 2026 (original bindings kept, swaps applied as a remapping at answer retrieval), Tang
et al. ICML 2026 (aggregation at the query), Prakash et al. 2024 (value-fetcher heads). Multimodal heads: Li et al.
EMNLP 2026 (retrieval heads; text–image overlap of top-5% heads 0.18–0.64; masking uses pooled heads; no cross-modal
causal test; no state updates). We say "consistent with and extends"; we never claim the retrieval-time account itself.

| # | Claim we make | Evidence | Why it is not in the precedent |
|---|---|---|---|
| C1 | The image-vs-text gap changes **sign** with how addressable the text state is | P1, P7; 4 models, shapes | IsoBench, MET-Bench compare one text format |
| C2 | The characteristic silent error is the queried cell's **original** value (below chance in 2 models), and it is specific to **traced** updates: stated repaints barely produce it | P1, P8 | PI-LLM: interference between successive values of one key; our same-cell repaints barely produce stale answers |
| C3 | The question reads the **original visual state** (image patches) at answer time; without the move information the lookup defaults to the queried cell (stale 0.84–1.00), which is why that error dominates; the move information is used later (½–¾ depth) than the entries (≤ ½) | P3c, P3f; 3 models | Text only in Oh & Demberg / Tang; neither explains the identity of the error nor dates the two stages |
| C4 | The heads that deliver the stale value are **shared** by text and image, and this is **causal across modalities**: heads chosen on one format remove stale answers in the other | P3e, transfer; InternVL both ways, Gemma | Li et al.: overlap only |
| C5 | Where the queried cell is named matters: before the state it helps; after the state is in context it can anchor the original value | P9, P9b | Checked: Abhinandan et al. 2026 (static VQA; echoing the question around the image helps). Ours is about updates: early naming after the state anchors the stale value; echoing does not help image state tracking (InternVL; others pending) |
| C6 | (pending P10) C2–C4 hold with natural photos of objects in the tiles | P10 | — |
