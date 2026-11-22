# Hand check of the headline numbers (for the authors, before submitting to TMLR)

Reviewer TJbp asked that "every claim has been checked by hand". The automated checks already pass:
- `PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py` → 1,585 / 1,585 checks pass (TMLR revision, 23 Nov 2026).
- The validators (`analysis/p*_validate.py`) report 0 errors.

These checks do not replace an author looking at the raw rows. Do the checks below yourselves: open the raw `.jsonl`,
filter it, and count. Each check takes a few minutes. Tick each line when your number matches the paper. Each snippet
uses only `json` and plain Python; none of them imports the project code.

| # | Claim (where in the paper) | Paper value | Raw file | How to recompute | ✓ |
|---|---|---|---|---|---|
| 1 | Repaints vs swaps, InternVL text (Sec. 4) | stale 0.83 → 0.06; contrast +0.76 | `results/internvl3.5-8b/p8_paint.jsonl` | rows with `cond == "L_txt_labelled"`; stale share = mean of `capture` for `family == "noncancel3"` minus for `family == "paint3_other"` | |
| 2 | Same, other three models (Sec. 4) | +0.50 (32B), +0.64 (7B), +0.36 (Gemma) | `results/<model>/p8_paint.jsonl` | as #1 | |
| 3 | Stale share grows with swaps (Sec. 4) | e.g. InternVL 0.43 → 0.92 | `results/<model>/` P1 files (see `paper/verify_paper.py`, search "P1") | stale share by family (`minimal`, `noncancel3`, `noncancel5`), labelled text | |
| 4 | Joint-code cost (Sec. 7.3) | InternVL 0.84 / 0.59 / 0.25 | `results/internvl3.5-8b/p22_conf.jsonl` | run `docs/reviews/final_review_2026_10_15_spotcheck.py` and read its P22 lines; then check a few rows by eye | |
| 5 | Position vs tag, tags moved (Sec. 6.1) | InternVL 0.46 vs 0.05 | `results/internvl3.5-8b/p23g_routes_conf.jsonl` | the spot-check script's P23G lines (`neither_candidate_correct`) | |
| 6 | Two-field answers and over-updates (Sec. 7.3) | InternVL 0.44 → 0.24 | `results/internvl3.5-8b/p24_conf.jsonl` | the spot-check script's P24 lines | |
| 7 | P25 tag test (Sec. 6.2) | see the paper | `results/<model>/p25_routes_conf.jsonl`, `data/clevr/p25_pairs.json` | for incongruent pairs: share of `stype == "s0"` rows whose `pred` equals the colour of the target's `b`, minus the same for `stype == "sf"` (target = `members[1]` for `dir == "01"`, else `members[0]`) | |
| 8 | P25 role object (Sec. 6.2) | see the paper | same | as #7, with the target's `e` | |
| 9 | Error control across the paper (Sec. 3, App. E.1) | all registered passes survive Holm | `results/familywise.txt` | read the file; spot-check three intervals against the study reports in `results/p*_report.txt` | |
| 10 | LVR-7B pilot (Sec. 8) | stale 0.66 → 0.38; readback 0.94 → 0.79 | `results/lvr-7b/esc_lvr_controls_pilot.jsonl` | `arm == "none"` vs `"own"`; stale = `pred == orig` on non-readback rows; readback = `correct` on `family == "readback"` | |

Snippet for #1 (it reproduces +0.763):

```python
import json
R = [json.loads(l) for l in open("results/internvl3.5-8b/p8_paint.jsonl")]
L = [r for r in R if r["cond"] == "L_txt_labelled"]
stale = lambda fam: sum(r["capture"] for r in L if r["family"] == fam) / sum(r["family"] == fam for r in L)
print(stale("noncancel3"), stale("paint3_other"), stale("noncancel3") - stale("paint3_other"))
```

Once you have done this, the AI-use paragraph in Appendix G can truthfully add: "The authors recomputed the headline
numbers by hand from the per-item results." Do not add that sentence before the check is done.
