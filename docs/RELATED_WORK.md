# Related work: verified sources and how this paper differs

Every entry below was checked against its abstract or paper page (2–3 Oct 2026). "Differs" states what this
paper adds; it is the sentence to defend in review. Grouped as in the paper.

## 1. Image vs text representations of the same problem

| Work | What it shows | Differs |
|---|---|---|
| IsoBench (Fu et al., COLM 2024; arXiv 2404.01266) | Isomorphic image and text inputs give large gaps, usually favouring text | We hold the task and the update fixed and show the **sign** of the image−text gap flips with how addressable the text state is (row list vs labelled lines), in 4 models and with shapes |
| MET-Bench (Cohen & Mooney, ICML 2026; arXiv 2502.10886) | Multimodal entity tracking (chess, shell game): text-based tracking beats image-based; explicit text reasoning helps | Closest benchmark precedent. We add the format control, a silent setting with endpoint-matched depth, and a causal account of the failure |
| VisTIRA (arXiv 2601.14440) | Text beats images on math reasoning | Same direction as our labelled-text result; we show it depends on text format |

## 2. State and entity tracking in language models

| Work | What it shows | Differs |
|---|---|---|
| Kim & Schuster (ACL 2023) | Entity tracking from an initial state plus operations ("boxes") | Text only, no mechanism |
| Li, Guo & Andreas (ICML 2025; arXiv 2503.02854) | LMs trained on permutation composition learn associative-scan or parity-based mechanisms | Trained models; we study pretrained VLMs zero-shot, silent |
| Prakash et al. (ICLR 2024; arXiv 2402.14811) | Entity-tracking circuit in Llama: position-transmitter and value-fetcher heads | Static binding, text; we study updates, images and the stale failure |
| Tang et al. (ICML 2026; arXiv 2605.30233) | LMs do not track state incrementally; they aggregate relevant information at the last token when the query appears; head groups via path patching | Consistent with our question-time lookup; text only; we add images, the stale failure and its timing |
| Oh & Demberg (2026; arXiv 2606.08644) | Text LLMs (Gemma, Llama) keep the original box–object bindings and apply swaps as a remapping at answer retrieval; a causal circuit | **Closest mechanistic precedent.** We show the same read-the-original lookup for **visual** states, that stale answers (below chance in some models) are this lookup landing on the queried cell, and when the move information arrives |
| Wang & Sun (ICML 2025 workshop; arXiv 2506.08184), PI-LLM | Proactive interference: LLMs retrieve overwritten values as same-key updates accumulate | Our stale answers do not grow with same-key moves (InternVL 0.86 / 0.88 / 0.92 for 1 / 2 / 3 moves); with the number of operations fixed, stated repaints leave almost no stale answers while traced swaps leave 0.42–0.83 (P8); same-cell repaints produce PI-style errors (an earlier repaint), mostly in the 7B |

## 3. Information flow and heads in VLMs

| Work | What it shows | Differs |
|---|---|---|
| Zhang et al. (CVPR 2025; arXiv 2411.18620) | Attention knockout: image information flows into question tokens, then to the answer | Same method; we apply it to state updates and find the question route carries the stale value |
| Kaduri et al. (CVPR 2025) | VLMs compress image information into query text tokens; fine details read from localised image tokens | Consistent; we show the question reads the **original** image under updates |
| Assouel et al. (2025; arXiv 2506.15871) | VLMs bind features through a content-independent spatial indexing scheme; binding errors trace to it | Our stale answer is an indexing (address) failure under updates |
| Li et al. (EMNLP 2026; arXiv 2605.27243) | Multimodal retrieval heads: sparse (4–10% of heads carry half the retrieval mass), causally important, partly shared across modalities (Qwen3-VL-8B, long context) | Checked in the full text (4 Oct): text–image overlap of top-5% heads 0.18–0.64 (mean 0.51); their masking uses heads pooled over all tasks, **no cross-modal causal test**, no state updates. We find the same profile for the heads that deliver **stale** state (InternVL, 7B, Gemma), and show by cross-modal knockout transfer that heads chosen on text work on images and vice versa (InternVL both ways; Gemma image arm at k = 16, 64, text arm at k = 64) |
| Kim et al. (arXiv 2509.17588) | A distinct subset of heads carries image-to-text information flow | Complementary |

## 3b. Prompt order in VLMs

| Work | What it shows | Differs |
|---|---|---|
| Abhinandan, Galeotti, Ramanan, Gare (eXCV workshop @ ECCV 2026; arXiv 2607.15565), "Ask Twice, Look Twice" | Static VQA: question-first prompting underperforms image-first ("question-first paradox"); the question before the image steers perception, but the answer reads the question only when it follows the image (attention knockout); echoing the question on both sides of the image fixes it; five open VLMs | Our P9b image arm "before" is an echo (the cell named before the image, the question still at the end): it does not help state tracking in InternVL. Our addition is update-specific: naming the cell after the state is in context **anchors the original value** (more stale answers), predicted by the question-time lookup |

## 4. Latent vs explicit reasoning, stale evidence

| Work | What it shows | Differs |
|---|---|---|
| Recompute or Reuse? (Fan et al., arXiv 2608.01930) | Stale evidence in a prior chain of thought competes with visual recomputation; an attention firewall helps | Their stale content is earlier reasoning text; ours is the given state, read silently at question time |
| Reason Through the Latent! (Park et al., arXiv 2609.06746) | Information present in a latent state is not the same as being used; causal path design | Same standard of evidence: our probes show presence, the knockouts show use |
| Visual Latents Know More Than They Say (arXiv 2605.02735) | Latent visual reasoning: enriched latents are suppressed at prediction | Training-time pathology; ours is a zero-shot inference-time lookup failure |
| NoLiMa (Modarressi et al., ICML 2025; arXiv 2502.05167) | Literal lexical overlap drives long-context retrieval | Our word-level "addressability" amplifies stale answers only in some models (InternVL, 7B) |

## Wording rules adopted after the external review (3 Oct)
- Say "information sufficient for the correct answer is present; a stale source-state route wins at the question",
  never "the model builds the updated grid and then overwrites it".
- Say "number of operations", not "depth" as a claim about internal computation.
- Say "time-stamped analysis plans committed before data (internal registration)", not "pre-registered" without
  qualification.
- Present addressability as a model-specific amplifier, not the explanation.
