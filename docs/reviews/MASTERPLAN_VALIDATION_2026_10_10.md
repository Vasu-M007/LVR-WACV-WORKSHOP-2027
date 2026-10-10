# Validation of the 10 October deadline master plan

Checked Sat 10 Oct 2026, about 20:00 IST, at HEAD `3e6ee1d`. Nothing was changed except this file: uncommitted
results and `jobs/STOP` are untouched, no job was started, no cache was deleted.

**Verdict:** accept the plan's direction. Keep the diagnostic core; make feature-selective updating the centre; run one
image causal test (A) and one fair-baseline repair study (B); add one transfer task and at most one new lineage, each
behind a gate. Five factual or feasibility points needed changes (rows 6, 8, 18, 19, 23). Nothing in the substance
is rejected. Two small items are rejected or deferred (rows 12, 13).

## Evidence checked today

| Check | Result |
|---|---|
| OpenReview API v2, invitation `thecvf.com/WACV/2027/Workshop/LVR/-/Submission` | due 2026-10-18 11:00 UTC = **16:30 IST**; expiry 11:30 UTC = 17:00 IST; invitation last modified 8 Oct 21:55 IST |
| CFP page | "October 18, 2026, 07:00 EDT"; references extra; supplement "placed after the references"; notification 30 Oct; camera-ready 20 Nov |
| `nvidia-smi` | A100-SXM4-40GB, driver 580.178.04, 0 MiB used, idle |
| `df -h /` | 23 GB free of 243 GB |
| `hf_cache` (162 GB) | Qwen2.5-VL-32B 63 GB, Gemma-3-27B 51 GB, Qwen2.5-VL-7B 15 GB, InternVL3.5-8B 15 GB, Idefics3-8B 15 GB; InternVL 4B/14B/38B, DeepSketcher, CoVT are empty stubs |
| `paper/verify_paper.py` | 1060/1060 (598 raw, 362 summary, 7 arrays, 44 report, 49 text) |
| `paper/check_submission.py` | 19 pass, 1 fail: paper ID is still `*****` |
| P17 numbers (InternVL row) | match `validation_2026_10_10/p17_independent_results.json`: .652/.235; E .254 [.185, .327]; expanded .206 [.146, .271]; joint 38.1% of 84 |
| GPU time of past runs | P17 registered run, four models: 2 h 05 min (8 Oct 10:02–12:07 UTC); P16: 1 h 07 min |

## Decisions

| # | Plan item | Verdict | Evidence and change |
|---|---|---|---|
| 1 | Deadline 18 Oct 16:30 IST; package ready 17 Oct 16:30 IST | ACCEPT | Now verified on the live invitation (table above). |
| 2 | Supplement after the references in the one PDF | ACCEPT | CFP wording above. HANDOFF §9 (−2b, "do not append it") and its 11 Oct deadline are obsolete; fix them. `check_submission.py` must accept a combined PDF (body to p. 8, references, then supplement). |
| 3 | No supplement-only datasets or improved-method results | ACCEPT | Each new arm needs main-text coverage. The body already ends exactly on p. 8, so every addition needs an equal cut. |
| 4 | Checkpoint before changes | ACCEPT | The only tag, `fallback-submission-2026-10-08`, predates P17 and the 8 Oct review fixes. Add a tag on `3e6ee1d`. Keep the modified Gemma pilot file (`esc_featnovel_pilot.jsonl`, +1077 lines) and the untracked smoke files as they are. |
| 5 | Real paper ID | ACCEPT (needs the user) | Requires creating the OpenReview submission. |
| 6 | "GPU unavailable" | REJECT (outdated) | The GPU works (table above). |
| 7 | 23 GB free | ACCEPT | Confirmed. |
| 8 | 48 GPU-hour ceiling | MODIFY | GPU time is not the constraint: four-model P17 took about 2 h. Engineering and validation time are. Read the caps as engineering caps. Where a confirmatory arm costs under about 3 GPU-hours, run it on all four paper models. |
| 9 | Checker results | ACCEPT | Reproduced (table above). |
| 10 | P17 numbers | ACCEPT | Spot-checked (table above). |
| 11 | Wording fixes 2–4 | ACCEPT | Present at `paper/main.tex:297` ("nothing formed at the steps can stand in…"), `:377` ("The longer history spoils the address; the lookup through it works."), `:451` ("the over-update is general, its size is not"). Apply the plan's narrower wording. |
| 12 | "The shape in the X cell is now blue" | ACCEPT (describe it); REJECT a reworded rerun for now | The wording is in the generator (`experiments/escape/feature_controls.py:3, 21–23, 107–108`). Describe it accurately in S1. A rerun with new wording would only add rows; it is not on the critical path. |
| 13 | New teaser panel; split the combined Table 3 | DEFER to 16 Oct | Both depend on which new results validate. Do them once, after the claim freeze. |
| 14 | Novelty audit | ACCEPT | Oh & Demberg (arXiv 2606.08644 v2, 11 Sep 2026): text LMs only (Gemma, Llama), a retrieval-conditioned rebinding circuit. Assouel et al. (2506.15871 v2): content-independent spatial indexing in VLMs. Both are in `refs.bib`, as are Tang (2605.30233) and Campbell (2411.00238). The repair counts only if it beats ordinary reasoning at equal budget. |
| 15 | A: feature-specific interchange on images | MODIFY | Accept the design, gates, controls, estimand E and pair-cluster bootstrap. Changes: (a) InternVL and Gemma stay primary (97.5% intervals); add the 7B and 32B as registered secondary models, which is cheap and keeps four-model continuity. (b) Known risk, written into the registration: in P12 images, colour content also transferred in the 7B and Gemma (HANDOFF §4.3), so "mixed routing" is a pre-specified possible outcome. (c) IDs come from the new block (row 23). |
| 16 | B: feature-wise ledger against fair baselines | MODIFY | (a) Use a single-call ledger. This drops the two-pass control, leaving five arms: silent, direct structured, generic bounded reasoning, ledger, and ORACLE ledger. (b) Headroom risk: written reasoning is near ceiling on P17 items (142 correct of 144 parsed), but not on 3-swap histories (stale 0.85→0.15 InternVL, 0.85→0.35 7B, 0.43→0.23 Gemma; Gemma's written grid shows the correct value first in 21 of 22 stale answers, `main.tex:260–263`). So the development task is 3-step mixed feature-operation histories. Measure generic-reasoning headroom there first and freeze the task before any ledger output. (c) Measure 256-token generation throughput before fixing N; there is no existing benchmark for it. |
| 17 | B: common-interface joint test | ACCEPT; run first | Scoring only, with no generation, so it is cheap. It answers a known reviewer question whatever the repair does. |
| 18 | TRANCE-derived transfer | MODIFY: use CLEVR v1.0 | TRANCE is hosted on Kaggle and this VM has no Kaggle credentials. The dataset page (hongxin2019.github.io/TVR/dataset) returns 404, no size is stated, the licence is CC BY-NC 4.0, and Blender is not installed. CLEVR v1.0's official scene files give per-object colour (8 values), material (2), shape (3), size (2) and pixel coordinates. The official 19.0 GB zip accepts byte-range requests, so the val scene file and about 300 images can be read without the full download. Limitation: without Blender there are no attribute-counterfactual renders, so image dependence rests on image-absent and mismatched-scene controls plus the readback gate; say so in the paper. Confirm the licence from the zip at the gate. The gate decides by 12 Oct evening; otherwise drop the transfer arm. |
| 19 | Molmo2-O-7B as a third lineage | MODIFY | The repository (sha `7844106`) stores F32 weights: 7.76 B parameters, about 31 GB to download, which is more than the 23 GB free. It is not native to transformers 5.18 (it needs custom `modeling_molmo2.py` code). It is feasible only after freeing at least 15 GB. The candidate is the Idefics3-8B cache (15 GB, re-downloadable; it failed its gate and its exploratory run is committed), and deleting it is the user's decision. Behaviour only, a 6 engineering-hour cap, and no transformers downgrade in the shared venv. |
| 20 | Qwen3.5-9B or Qwen3-VL-8B | ACCEPT as P3 | Both are native to transformers 5.18 (about 19 GB and 17.5 GB in bf16). Both are Qwen lineage, so they add no new lineage. |
| 21 | bf16 versus NF4 on one checkpoint | ACCEPT, low priority | Unchanged. |
| 22 | Supplement S1–S9 | ACCEPT | Extend the existing `supplementary.tex` (16 pp); keep the registration history. |
| 23 | Fresh namespaces | MODIFY | A full scan of `results/*/*.jsonl` found no grid IDs in 760–899 or 980–999 and no set IDs from 1240 up. But `p17_conf.jsonl` stores box sets 1120–1239 under the key `grid`, so the two number spaces already overlap. Put all new work in a block from 2000 up: practice 1900–1999, P19 2000–2199, P20 2200–2399, and CLEVR image indices as a separate namespace. P18 is taken as a proposal name (`docs/RETHINK_2026_10_08.md:81`); P19–P21 are unused. Next amendment: 30. |
| 24 | Schedule | MODIFY | Start half a day later than drafted; keep the hard stops (scope freeze 15 Oct 18:00 IST, package ready 17 Oct 16:30 IST). |

## Repository hygiene

The master plan, `docs/CLAUDE_RESEARCH_RETHINK_PROMPT.md` and `docs/reviews/validation_2026_10_10/README.md` name an AI
assistant in their file names or text. Under the standing rule they stay untracked unless the user decides otherwise.
This memo avoids such references so that it can be committed.

## Study plan (IDs to be registered before any data)

- **P19 (Amendment 30), experiment A.** Image split-source interchange. Pilot on practice IDs, then a frozen confirmation.
- **P20 (Amendment 31), experiment B.** Common-interface joint test first, then the feature-wise ledger against fair baselines.
- **P21 (Amendment 32), CLEVR forward-update transfer.** Only if the access, audit and readback gate passes.
- **Optional:** Molmo2-O-7B behaviour gate, only after the disk decision.
