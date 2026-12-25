# How the WACV 2027 (LVR workshop) reviews were addressed — TMLR revision, 23 Nov 2026

Branch `tmlr-revision`. The WACV version is preserved as `paper/main_wacv.tex`, `paper/supplementary_wacv.tex` and
`paper/LVR_WACV_SUBMISSION_2027.pdf`. The revision is `paper/main.tex` + `paper/appendix.tex` (one PDF, TMLR format).

## Area chair (k4CT, Accept as poster)

| Point | Change |
|---|---|
| Clearer exposition; study identifiers and verdict codes out of the main argument | Main text rewritten around four numbered findings (Sec. 4–7). No study codes (P1–P25), hypothesis codes (H…) or verdict words in the main text; the appendix keeps them for reproducibility, with a map from codes to sections (Table A1). |
| Distinguish model-specific findings from those reproduced across systems | New Table 1, "What holds where": each claim × each model, split into "replicated in all four" and "model-dependent". Every finding in the intro states its scope. |
| Whole-state replacement does not isolate an address representation | "Address" is now defined once, operationally, as the name of a causal effect (Sec. 3, Interventions). The abstract says so explicitly; the limitations repeat it. |

## Reviewer TJbp (5)

| Point | Change |
|---|---|
| Hard to read; organise around a few main findings; move bookkeeping to the supplement | Done (see AC). Superscript R/E markers removed from the main text; per-test bookkeeping now lives in the appendix. |
| Keep uncertainty estimates for the key claims | Each headline claim keeps its interval (repaints, knockout, position vs tag, joint code, two-field over-updates, scene over-update, P25). Secondary numbers are given as ranges across models. |
| Corrections only within each test; no error control across the paper | New post hoc analysis (`analysis/familywise.py`, Appendix E.1, Table "Error control across the paper"). 89 registered tests behind main-text claims (P25 included), with Holm correction across the whole family. **All 73 tests that passed their own registered rule also pass at FWER 0.05.** The tests that fail are exactly the ones already reported as failed or model-specific. |
| Supplement reads like an experiment log (smoke tests, shell loop, monitoring script); possible auto research pipeline → disclose; check every claim by hand | Footnote on page 1 discloses AI-assistant use (TMLR requires this footnote). New Appendix G gives its scope and the checks: registration, independent validators, a number verifier (1,585/1,585 checks pass), and the public record. The "integrity notes" list was rewritten as a plain table of deviations from plan with their consequences (Table "Deviations…"). **Authors: confirm the wording about your own role in Appendix G, and do the hand check in `docs/HAND_CHECK.md`.** |
| Short discussion of the exploratory LVR-7B pilot | New Sec. 8 in the main text and Appendix F, with bootstrap intervals over the 20 pilot grids (`analysis/lvr_pilot_summary.py`). Clearly labelled as a pilot. |
| Conclusion runs onto page 9 | Moot in TMLR format. The main body ends on page 12 (TMLR's faster review track is for bodies of up to 12 pages). |

## Reviewer ue25 (6)

| Point | Change |
|---|---|
| W1 external validity: frame as a mechanism in controlled tasks | Abstract ends with the scope; new "Scope" paragraph in the intro; the limitations open with external validity. The title is unchanged (your choice); a scoped subtitle is possible if you want it. |
| W2 model diversity (three Qwen-based); separate the broadly supported claim from model-dependent claims about the address | Table 1 plus scope statements in the intro and the discussion. "The three Qwen-based models" is said explicitly wherever the address behaves like a position. |
| W3 "address" is operational; abstract and narrative sound stronger than the intervention permits | Operational definition (Sec. 3), scoped abstract, limitations. |
| W4 cross-layout scene result confounded; run a redesigned pairing that varies tag, position, shape and role independently | **New registered experiment P25** (PREREG amendment 36, commit 3648984, made before any confirmation data). 200 fresh CLEVR pairs; in the target, the tagged object, the object nearest the source's object, and the target's own copied-from object are three different objects with unique colours; shape-congruent and incongruent pairs, 100 each; regression separates the four effects. Results (all four models, 0 validator errors): no tag transfer in InternVL, the 7B and the 32B, and none detected in Gemma (inconclusive by rule); the source object's shape transfers in all four (+0.08 to +0.20); the role in the target's own instruction transfers in InternVL only; the regression isolates no position effect. Sec. 6.2, Table 4, Fig. 4 (right panel now P25), Appendix C. P23's confounded scene test was moved to the appendix. |
| W5 registration internal and sequential; avoid implying the full trajectory was preregistered | Sec. 3 says exactly this: registration fixes each test, not the sequence of tests. |
| W6 dense; compact table separating strongly replicated from model-specific or inconclusive findings | Table 1. |

## Related work updated
- Oh & Demberg (2026) is now cited as EMNLP 2026.
- Added Liu & Lee, "Can Vision-Language Models Solve the Shell Game?" (EMNLP 2026).
