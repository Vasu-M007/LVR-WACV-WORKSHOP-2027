# Disposition of the 11 Oct review (each item checked against code and data)

Evidence script: `analysis/post_review_sensitivity.py` → `results/post_review_sensitivity.txt`. It was written without
reading the reviewer's `independent_audit.py`; it reproduces the reviewer's numbers, with my own cohort definitions
where stated.

| # | Review item | Check | Disposition | Where fixed |
|---|---|---|---|---|
| 1 | P20a does not equate the interface (3/3/9 candidates, separate calls, redrawn letters) | `p20_joint.py` item(): C/S list 3 values with letters drawn per question; J lists 9 combinations with its own letters; three separate prompts | **Accepted.** "One answer format / one candidate set" was inaccurate | Supplement paragraph renamed ("matched feature vocabularies"); main §6 says "query-dependent composition deficit … differ in candidate count and number of calls"; abstract, findings and contributions reworded. A new study (P22) splits the gap |
| 1a | Marginal decoding of the nine-way scores does not recover separate accuracy | Reproduced: both marginal modes 0.217/0.061/0.081/0.342 (text) vs joint 0.236/0.058/0.083/0.361 vs separate 0.436/0.242/0.792/0.644 | **Accepted**, labelled post hoc | Supplement P20a paragraph |
| 1b | "Wrong tile answers often name an original tile" is not universal (32B text 0.165 < uniform 0.375) | Reproduced: 0.487/0.617/0.533/0.165 text; 0.70/0.70/0.55/0.55 images | **Accepted** | Supplement; main-text sentence removed |
| 2 | P21 binary material cannot identify the source of errors | Verified: every wrong split-copy material answer equals B's material in all four models; C's material = B's in 0.575 of rows | **Accepted** | Main §6 ("cannot tell which source"), limitations, supplement limitation; identifiable three-colour version run in P23 (behaviour arm) |
| 2a | InternVL is "inconclusive", not "not" | Registered verdict INCONCLUSIVE (+0.01 [−0.04, +0.05]) | **Accepted** | Main §6 |
| 3 | P19 pooled effect hides feature heterogeneity | Reproduced: colour E +0.038 [0.000, +0.077] InternVL, −0.056 [−0.111, −0.001] 7B; shape +0.093/+0.196; Gemma, 32B positive for both | **Accepted** | Main §6 "pooled … varies by feature and clause order (7B: shape)"; supplement P19 paragraph |
| 3a | Stricter matched-collision cohort | My cohort (source answer, its correct value and its letter's value all off m and o): Dc +0.26 to +0.38, Dl +0.21 to +0.30, lower bounds ≥ +0.17 (review: +0.25 to +0.40 / +0.18 to +0.30) | **Accepted** as post hoc sensitivity | Supplement P19 paragraph |
| 3b | "Not run on practice grids" contradicts the smoke disclosure | The 8-group smoke test ran all source types (PREREG amendment 30) | **Accepted** | Supplement: "not evaluated in the layer-selection pilot" |
| 3c | Image-vs-text contrasts are descriptive | Different grids and layer setups | **Accepted** | Supplement P19 paragraph |
| 3d | (New, found here) the P19 control patch also carries content | P19 sf at L*: accuracy 0.78–0.89 → 0.36–0.64; 0.18–0.39 of patched answers equal the source's answer | **Added**: "the patch carries the address, not the source's answer" overstates it; the registered contrasts difference out content but the state carries both | To fix in the main text and supplement when §6 is rewritten |
| 4 | P20b "did not beat" is false for Gemma (+0.02) | Verified 0.333 vs 0.400; 0.567 vs 0.550 | **Accepted** | Main §7, supplement, failed list ("did not meet the +0.05 threshold") |
| 4a | Realised computation differs | Verified: tokens 574 vs 633 (InternVL), 364 vs 385 (Gemma); at the 1024 limit 13%/7% (InternVL); unparsed 2%/3% | **Accepted** | Supplement P20b paragraph |
| 5 | Stats paragraph and inventory stale | Inventory ended at P16; stats mentioned only 60/40 grids and five-layer 99% | **Accepted** | Supplement Statistics and counts table |
| 6 | Manifest omits P19–P21 and CLEVR; `_dev` counted as study | `tools/make_manifest.py` category() | **Accepted** | Category for development and excluded models; CLEVR selection hashes and image tree hashes; manifest to be regenerated at freeze |
| 7 | `fetch_bf16.py` deletes the shared cache blob; reuses unverified shards | Verified (`os.remove(os.path.realpath(p))`) | **Accepted** | Staging directory owned by the run; revision and LFS sha256 checked; shard metadata records them |
| 8 | `clevr_fetch.py` assumes servers honour ranges | Verified | **Accepted** | Checks HTTP 206, Content-Range and length |
| 9 | Handoff stale | — | **Accepted** | To refresh at freeze |
| 10 | Dirty tree (table_p15.tex, main.bbl, a Gemma pilot file) | Present at start; not created by this session | **Preserved**; to inspect and resolve before packaging | — |
| 11 | Redo teaser; rebalance main paper | — | **Accepted**; scheduled after the new results (15 Oct) | — |
| 12 | "Choose at most one principal new study" | The upgrade plan (same date, later) sets E1+E2 as default scope | **Superseded** by the plan: two studies (P22, P23); E3 dropped | `docs/upgrade/UPGRADE_DECISION.md` |
