# Current claim audit (paper as of commit ea2aa78)

S = supported, P = partially supported, U = unsupported/overstated.

| # | Claim (where) | Verdict | Evidence | Remaining confound / prior art | Safer wording |
|---|---|---|---|---|---|
| 1 | Image–text gap changes sign with the text format (abstract, §4.1) | S (code); P (colour words) | P1 registered: A−B > 0 in 4/4 (code), A−L ≤ 0 or tie; colour words: A−L < 0 in 4/4, A−B > 0 in 2/4; shapes replicate in 2 models; shuffled lines exploratory | "Addressable" is an interpretation; labelled text is also longer; prior benchmarks disagree in direction (IsoBench, MET-Bench vs iVISPAR) | Keep; define addressable = "each line names its cell"; do not claim to explain other benchmarks |
| 2 | The characteristic silent error is stale; below chance in two models (abstract, §4.2) | S | P1 / phase-1; InternVL 0.068 [≤0.085]; 7B 0.032 [≤0.045] | Errors that are not stale are structured too (intermediate values of the queried cell, exploratory) | Add: "wrong answers are original entries: mostly the queried cell's own, less often one it held partway through" |
| 3 | Repaints rarely produce stale answers; stale belongs to traced changes (§4.2) | S | P8 registered, 4/4 models | Repaints state the answer next to the cell (last-mention heuristic suffices) — the paper says so | Keep "stated vs traced"; avoid "harder update" |
| 4 | After the steps, the model re-reads the original state (abstract, §5) | S, **not new in text** | P3c, P11a | Oh & Demberg 2026 already show this for text LLMs (single swap) | "As in text-only models [Oh & Demberg], ...; we show it for image states and for failures" |
| 5 | Each colour in the code list fetches its original entry (text line or patches) (§5.1) | S | P11a C contrast passes in 5/5 arms (+0.40 to +0.80) | Option-list integration known: Testa et al. 2026 (video MCQ); object words carry spatial IDs: Kang et al. 2026 | Cite both; the new part is "original entry under updates" |
| 6 | The question reads the swap steps later, "only to choose which code to report" (abstract, §5.2) | P | Steps hidden from question → stale 0.85–1.00; entries hidden from question small; timing ½–¾ | "only" untested; what the question carries is untested → P12 | "uses them to choose which code to report"; strengthen or drop after P12 |
| 7 | Without move info it reports its own cell's original code: "the stale answer is the lookup's default" (§5.2) | P | Steps-hidden → nearly all stale | Inference: default could be a separate direct-match route → P12 H12b tests | Hedge unless H12b passes |
| 8 | With colour words the question reads entries itself, later (§5.1–5.2) | S (InternVL order), P (7B) | P3c colour, P11b registered; ordering rule passes in InternVL only | — | Keep as is |
| 9 | Heads shared by text and image; causal transfer (abstract, §5.3) | S (InternVL both ways; Gemma partly); not sparse | P3e registered | Li et al. 2026 show overlap (non-causal); heads are mostly code-list heads, not cell-specific | Keep; scope "the heads through which the code list reads entries" |
| 10 | "The lookup holds when the tiles are natural photographs" (abstract) | P | 32B registered: 0.29 → 0.16 (partial); others exploratory; colour-head transfer fails in 32B | Only one model passed competence | "operates, partly, with natural photographs (registered in one model)" |
| 11 | Naming the queried cell after the state can increase stale answers; not an early fetch (abstract, §5.5) | S (as scoped) | P9/P9b; P9c rejects early fetch | Mechanism unknown | Keep |
| 12 | Written reasoning cuts stale answers (InternVL, 7B) (§6) | S (40 items) | P5 registered | Small n | Keep |
| 13 | Gemma's written final grid is correct in 21/22 stale written answers (§6) | S, exploratory | P5 transcripts | n = 22 | Keep, labelled exploratory |
| 14 | "All confirmatory tests were registered before their data" (abstract) | P | Time-stamped git commits | Internal log, not an external registry; the abstract wording reads like pre-registration | "Confirmatory tests and decision rules were fixed in a time-stamped internal log before data collection" |
| 15 | "no updated grid that could supply the answer forms at the steps" (§5.1) | S as scoped | Source entry hidden from read-out → acc ≤ 0.023; hidden from steps costs little | Doesn't exclude partial state at steps that is insufficient | Keep "no representation at the steps can stand in for the original entry" |
| 16 | "Gemma's all-token variant fails, because its step processing also reads the queried line" (§5.1) | P (interpretation) | — | Causal reason not tested | "presumably because" |
| 17 | "shared heads ... the sharing is causal" (intro) | S | P3e transfer | — | Keep |
| 18 | "two-stage lookup" naming (Fig. 1, intro) | wording | — | Wong et al. 2026 MCQ "two-stage computation" | Keep only with citation, or rename "fetch, then select" |
| 19 | Related work: "MET-Bench finds text-based entity tracking ahead of image-based tracking" | P (imprecise) | MET-Bench images encode the *actions/updates* | Our images encode the initial state | "...tracking from image-based updates behind text-based updates" |
| 20 | "Codes amplify stale answers" (§4.2, limitations) | S | colour vs code stale shares | — | Keep |

## Claims we are NOT allowed to make
- That we are first to show models re-read the original state / apply updates at retrieval (Oh & Demberg 2026; Tang et al. 2026).
- That option/code-list tokens reading the visual input is new (Testa et al. 2026), or that "two stages" is a discovery (Wong et al. 2026).
- That models build S0→S1→…→ST internally, or that any probe shows a complete latent state.
- "Visual working memory", "images are better than text", "the model runs out of layers", "depth tax".
- That attention maps (P3e/P11 records) establish mechanism; head scores are correlational, only the knockouts and patching are causal.
- That the head set is a circuit or sparse.
- "Pre-registered" without "internal".
- That the photo result generalises across models (registered in one model, partial effect).
- That the order effect is anchoring / an early fetch (P9c rejected it).
- That stale answers are proactive interference (repaints argue against it) or lexical copying (images show stale answers without lexical overlap).
- Address/pointer language — unless P12 passes, and then only within its tested arms.
- That our format result explains other benchmarks' directions.
