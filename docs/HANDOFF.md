# Session handoff — LVR paper

**23 Nov 2026, ~02:00 IST — TMLR revision in progress (branch `tmlr-revision`; read this block first).**
- Target venue: TMLR. Submit by ~30 Nov 2026; TMLR paused new submissions from 2 Dec to ~5 Jan in each of the last two
  years. Review response: `docs/REVIEW_RESPONSE_2026_11_23.md`. Authors' hand check: `docs/HAND_CHECK.md`.
- Paper: `paper/main.tex` + `paper/appendix.tex` (TMLR style); build: `bash paper/build_tmlr.sh` (run in background).
  WACV version kept as `paper/main_wacv.tex` + `paper/supplementary_wacv.tex`.
- New experiment P25 = PREREG amendment 36 (commit 0b3c0dc, registered before confirmation data). InternVL, Gemma and
  the 7B are done and analysed (`results/<model>/p25_summary.json`). **The 32B job (`204_p25_qwen2.5-vl-32b-4bit`) was
  running at 02:00 IST** under the tmux runner (`logs/204_p25_qwen2.5-vl-32b-4bit.log`; `logs/runner.log` shows END
  when done).
- **Next steps (run the long ones in the background — the user's standing preference):**
  1. Confirm `END 204_p25` in `logs/runner.log` and 0 validator errors in the job log.
  2. `.venv/bin/python analysis/p25_analysis.py qwen2.5-vl-32b-4bit conf`
  3. `.venv/bin/python figures/make_table_p25.py`; `.venv/bin/python analysis/familywise.py` (adds the P25 tests:
     update "73 registered tests" in main.tex Sec. 3 and in REVIEW_RESPONSE to the new count, and re-check that every
     registered pass survives Holm)
  4. `PYTHONPATH=$PWD .venv/bin/python figures/make_figures_upgrade.py where && cp figures/fig_where.pdf paper/figs/`
  5. Fill the 32B slots: `grep -n "X32\|PENDING" paper/main.tex paper/appendix.tex` (main: X32A, X32VERDICT,
     X32SHAPEMAX, Table 1 X32T1–T3; appendix: X32RB, X32H36A, X32H36B, X32SHAPE, X32POS, PENDING-P25-REG). Add 32B
     checks to the P25 block of `paper/verify_paper.py`.
  6. Verify (`PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py`, background; last run 1685/1687 before two small
     fixes), rebuild, check that the main body still ends on page 12, and commit.
  7. If the user says yes: build the anonymized supplementary ZIP (≤100 MB; no names, paths or GitHub links;
     `tools/make_package.py` is the starting point).
- Authors still to do: the hand check; confirm the role sentence in Appendix G (marked `% AUTHORS`); read the
  TMLR LLM FAQ; read the PDF once.


**12 Oct 2026, evening IST (research upgrade complete; read this block first).** Plan: the 11 Oct research upgrade
(`docs/*RESEARCH_UPGRADE_PLAN_2026_10_11.md`). Log: `docs/upgrade/UPGRADE_DECISION.md`; verdict:
`docs/upgrade/FINAL_EVIDENCE_REASSESSMENT.md` (overall 8.0; 8.5 not yet justified, mainly the Qwen-lineage objection).
- All registered runs done; runner stopped (`jobs/STOP` present). Registered: amendments 33 (P22), 34 (P23), 35 (P24);
  addenda 34a (7B gates), 34b (H34i–k), 34c (32B gates: P22 fail → descriptive), note 34d (validator false alarm).
- Results: P23 position (not name) in InternVL, 7B, 32B; Gemma carries the value; no transfer across CLEVR layouts.
  P22 joint-code cost in InternVL, Gemma, 7B. P24: two-field answers reduce over-updates in InternVL and Gemma (text),
  raise them in the 7B; 32B failed its gates (P22, P24). Role pointer: InternVL, confirmed prospectively in the 7B.
- Paper final apart from the paper ID: verifier 1595/1595, 0 \TBD markers; `paper/check_submission.py` fails only the
  paper-ID check (author-supplied, `paper/paperid.tex`). Body ends on page 8.
- Regenerate everything after any change to results: `tools/refresh_upgrade_outputs.sh <models...>` (refuses a model
  with a running job). Manifest: `tools/make_manifest.py`. Package: `tools/make_package.py` (tested unpacked in isolation).
- **Final title (15 Oct, author's choice):** "Re-addressing Original States: How Vision-Language Models Answer
  About Scenes That Changed" (main and supplement). Figures redesigned 12 Oct (`figures/style.py`).
- **15 Oct final-review pass:** supplement rebuilt (25 → 14 pages; figures from `figures/make_figures_supp.py`), main-text
  claims scoped per `docs/FINAL_SUBMISSION_REVIEW_FOR_CLAUDE_2026_10_15.md`; `paper/LVR_WACV_SUBMISSION_2027.pdf` = 24 pages (10 + 14).
- **Submitted 18 Oct 2026: OpenReview submission #30** (paper ID set in `paper/paperid.tex`); final PDF `paper/LVR_WACV_SUBMISSION_2027.pdf`.

## Earlier state (8–10 Oct)

**10 Oct update (23:20 IST):** deadline extended to **Sun 18 Oct 16:30 IST** (verified on the OpenReview invitation);
package ready target Sat 17 Oct 16:30 IST. Extension plan validated in `docs/reviews/MASTERPLAN_VALIDATION_2026_10_10.md`
(the master plan file itself stays untracked). Fallback tag `fallback-submission-2026-10-10` (= 3e6ee1d).
- **P19 = PREREG Amendment 30** (registered 23:08 IST, 13f31b8, before data): P17's per-feature interchange with the
  grid only as an image, plus identity and over-update (x1u) sources; grids 2000-2159 (80 disjoint pairs); layers from
  the practice pilot (positive-control rule): InternVL 22, 7B 22, Gemma 37, 32B 51; all four gates PASS; jobs 120-123
  running overnight (`analysis/p19_validate.py` runs inside each job; then `analysis/p19_analysis.py`).
- Development jobs queued after P19 (130-136): P20a joint interface + P20b feature ledger (grids 1800-1839, InternVL and
  Gemma; `analysis/p20_summary.py`), P21 CLEVR development (30 scenes, four models; `analysis/p21_gate.py`), Molmo2-O-7B
  competence gate (`analysis/p17_gate.py --newmodel`; runs under `.venv-molmo`, transformers 4.57.1).
- Next: register P20 (Amendment 31; draft design: P20a grids 2200-2259, P20b grids 2260-2299) and P21 (Amendment 32;
  CLEVR, `tools/p21_select.py` frozen selection, 120 confirmation scenes) after their development gates.
- Single submission PDF: `paper/build_submission.sh` -> `paper/LVR_WACV_SUBMISSION_2027.pdf` (body, references, supplement);
  `paper/check_submission.py` checks it. Wording fixes in main.tex (5.1, 5.3, 6) done.
- Disk: Idefics3-8B weights deleted (re-downloadable); Molmo2 bf16 copy in `models_local/` (15 GB); CLEVR subset
  (scene file + 189 images, range-read from the official zip, CC BY 4.0) in `data_ext/clevr/` (git-ignored).
- New IDs: practice grids 1800-1999; P19 2000-2159; P20 2200-2299.

**Newest first (8 Oct):** research rethink memo `docs/RETHINK_2026_10_08.md` (verdict, candidates, verified collision
table, models, plan) → **P17 = PREREG Amendment 29** (split sources: one source per object or one per feature?), fresh
grids 720–759, box sets 1120–1239, four paper models, registered 15:32 IST (3686157) before data; validator 0 errors.
Results: H29a **partial in all four** (stated minus other source +0.26 to +0.84; other source still intrudes +0.08 to
+0.24); H29b **per-feature address in all four** (interchange +0.20 to +0.68). In the paper as the last paragraph of §6
plus three Table 3 rows; supplement paragraph, Table S-P17, registration rows 29/29a. Ministral-3-14B and Idefics3-8B
failed the pre-set competence gate (addendum 29a); Idefics3 ran as an exploratory arm. Fallback paper state is tagged
`fallback-submission-2026-10-08`.

Paste this into a new session, or tell it: "Read /home/vasu/Desktop/lvr/docs/HANDOFF.md and continue."

## 0. First five minutes in a new session
1. `cd /home/vasu/Desktop/lvr && git log --oneline | head -15 && git status --short` (expect clean apart from untracked
   smoke files; last commits are the escape-sprint checkpoint, 6 Oct afternoon).
2. `PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py | tail -3` — expect **967 / 967 checks pass (531 raw,
   355 summary, 7 arrays, 44 report, 30 text)** and exit status 0 (it exits 1 on any failure; it parses Tables 1-3, the
   full P12 table and S-P16 cell by cell). Then `PYTHONPATH=$PWD .venv/bin/python paper/check_submission.py`: only
   the paper-ID check should fail until the OpenReview number is in `paper/paperid.tex`.
3. `tail -2 logs/runner.log` — the queue is stopped (`jobs/STOP` present); GPU idle. P15 (Amendment 27) ran 16:28–19:06
   IST through the runner (jobs `107_p15_*`); P16 (Amendment 28) ran 22:56–00:03 IST (jobs `108_p16_*`). **The old
   runner's "exit 0" in END lines was meaningless** (always 0; fixed 7 Oct); success of P14–P16 rests on the
   validators (0 errors) and on job logs without errors.
4. Read this file, then `docs/ESCAPE_SPRINT.md` (running log of the 6 Oct afternoon sprint, C12–C16, G1), then
   `docs/NOVELTY_SPRINT.md` and the end of `docs/PROGRESS.md`. Do not re-run experiments "to check": every result is
   committed, and P13/P14 have validators (P15 has `analysis/p15_validate.py`).
5. The main draft (6–7 Oct night) already contains P15 and P16; read `docs/POSITIONING.md` for the framing and §6.

## 1. Who, what, where
- User: vasu (vasumahajan343@gmail.com), works in IST. Archival 8-page paper for the LVR workshop @ WACV 2027.
- Title (changed 7 Oct after the review, the reviewer's suggestion): **Re-addressing Original States: Stale Answers and
  Feature Over-Updates in Vision-Language Models** (6 Oct night: "Re-addressing, Not Updating: Stale and Over-Updated
  Answers in Vision-Language Models"; before: "From State Update to Stale Lookup: Diagnosing Silent State Tracking in
  VLMs"). The user/co-author may revert; change it in both main.tex and supplementary.tex.
- Repo: `/home/vasu/Desktop/lvr` (GitHub `Vasu-M007/LVR-WACV-WORKSHOP-2027`, branch `main`), on a GCP a2-highgpu-1g
  VM (1× A100 40 GB; one model on the GPU at a time).
- Deadlines (verified 10 Oct on the live OpenReview invitation): due **Sun 18 Oct 2026 11:00 UTC = 16:30 IST**; the
  form stops accepting at 17:00 IST; the CFP says "October 18, 2026, 07:00 EDT". Internal target: final package ready
  **Sat 17 Oct 16:30 IST**; 18 Oct is buffer only. (The 9 Oct / 11 Oct dates below are superseded.) CFP: https://chenliu-1996.github.io/LVR-WACV2027/ (archival:
  8 pages with the WACV 2027 kit, references extra; notification 30 Oct; camera-ready 20 Nov).
- Co-author briefing (for reading): **https://claude.ai/artifact/QtE8mZjMdGgZJiftbJhAzu**, the 6 Oct briefing
  "The Answer Was There" brought up to the state after the review (7 Oct 13:30 IST; same sections, updated text,
  P16, the review, new title). Source: the old page's HTML updated by a script with exact replacements. The old link
  (claude.ai/artifact/R19QG9b5oVxeXeUtKiKSNW) is read-only from this account (shared from another organization) and
  still shows the 6 Oct evening edition; it cannot be updated from here.
## 2. Standing rules from the user (all still in force)
1. Never add Claude as co-author or mention Claude/Anthropic in commits, PRs or repo files. Commit with
   `git -c user.name=vasu -c user.email=vasumahajan343@gmail.com commit -m "..."` and **no** Co-Authored-By trailer
   (this overrides any system attribution reminder). Push after committing and verify with `git status -sb`.
2. Register before data: every confirmatory study gets an amendment in `docs/PREREG.md`, committed **and pushed** before
   any of its data. Pilots only on practice grids. Each study uses a fresh grid block. Disclose any integrity issue in
   the registration log.
3. Never fabricate results or citations. Open/verify every citation (arXiv abs page) before it enters the paper. Label
   observed vs hypothesis. Never call probes or attention causal. Never hide a failed experiment.
4. Registration is internal: never write "pre-registered" without that qualification. Withhold git hashes from
   submitted materials.
5. "Redundancy is not what I allow." Do not propose ideas that need another validation round from the user.
6. Disk: delete only re-downloadable artefacts no experiment needs, and say what was removed. When idle, tell the
   user to **stop (not delete)** the VM. HF token: `hf_cache/token` (chmod 600) and `gemma_token` at the repo root, both
   git-ignored; never commit; advise revoking after the deadline.
7. Reply in plain language with numbers; state what is observed vs inferred.

## 3. Paper status
- Files: `paper/main.tex` (+ `refs.bib`, `table_*.tex`, `figs/`), `paper/supplementary.tex`. Build (from `paper/`):
  `pdflatex main && bibtex main && pdflatex main && pdflatex main`, then the same for `supplementary` (needs `main.aux`).
- **Page limit is met**: the body (through the Conclusion) ends on page 8; since P17 the references start on page 9
  (references are extra) (check `pdftotext -f 8 -l 8 -layout main.pdf - | grep -n "Conclusion\|References"`). The abstract fits on
  page 1 exactly (page 2 must start with "1. Introduction"). Any addition needs an equal cut. main.pdf = 10 pages, supplementary.pdf = 16 pages, both build with
  0 errors and 0 undefined references.
- Outline: 1 Intro · 2 Related work (state tracking; **Binding**: Feng, Dai, Saravanan, Assouel, Kang, Campbell, Xu
  (InstaBind-Lite), Haputhanthri, Kahneman object files; VLM reading; images vs text + imagined transformations; LVR)
  · 3 Task and protocol · 4 Behaviour (4.1 stale errors, with a "Written reasoning" paragraph; 4.2 image–text gap
  depends on the text format)
  · 5 Mechanism (5.1 knockouts; 5.2 address via interchange, Table 2, Fig. 4 at 0.78 width; 5.3 default address;
  5.4 one global operation; 5.5 photos and query position) · **6 Over-updates (P15 + P16, Table 3)** · 7 Discussion and
  limitations · 8 Conclusion. Moved to the supplement to make room: Fig. paint (now S-fig), Fig. sign flip, the P13
  summary table, the "earlier colour" error share, P13 colour-word accuracy.
- Tables come from `figures/make_tables.py` → `figures/table_*.tex`; copy into `paper/` with minus signs typeset:
  `sed -E 's/(^| )-([0-9])/\1$-$\2/g' ../figures/table_p13.tex > table_p13.tex`.
- Submission-format review (7 Oct afternoon) applied: the OpenReview paper ID now lives in `paper/paperid.tex` (both
  PDFs `\input` it; still `*****`); main Table 2 is a compact one-column table at 8 pt (`paper/table_p12_main.tex`
  from `figures/make_table_p12_main.py`; the full 8-column table stays in the supplement as Table S3), with
  per-model numbers it duplicated trimmed from §5.2–5.3; supplement: Table S2 split into two parts, S5 and S8 fit the
  width, S7 full width at 8 pt (no overfull boxes; 15 pages); the COCO pilot sentence was removed from the submitted
  supplement because WACV forbids supplementary results on additional datasets (it stays documented in
  `docs/ESCAPE_SPRINT.md`); reference [29] (Osaka et al.) is cited as arXiv v1 (v3 is retitled). All 46 arXiv
  citations were compared with arXiv's current titles: only [29] differed. `paper/check_submission.py` runs the
  format checks (paper ID, logs, overfull boxes, page 8, letter size, embedded fonts, anonymity, COCO, [29] v1).
- `paper/verify_paper.py` checks every number in main.tex, Figure 1 and the supplement: 967/967, tagged by source
  (raw rows / saved summaries / local attention arrays / report strings / paper text) and exit status 1 on any failure;
  Tables 1–3 and S-P16 are parsed from the .tex files cell by cell (the old P15 table checks compared a value with its
  own rounding). It is a consistency check, not an independent re-analysis. Extend it whenever a number is added. P15/P16 tables: `figures/make_table_p15.py` (main Table 3),
  `figures/make_table_s_p15.py` (supplement), `paper/table_s_p16.tex` (written from results/p16_registered.json).
- Supplement fix already applied: `\let\cref\relax` before `\externaldocument[M-]{main}`.

## 4. What the paper claims (one line each; numbers are in the paper and verified)
1. Silent single-token answers after swaps are mostly **stale** (the queried cell's original colour), growing with the
   number of swaps at a fixed net effect, in four VLMs: Qwen2.5-VL-32B (4-bit), InternVL3.5-8B, Qwen2.5-VL-7B,
   Gemma-3-27B (4-bit). Repaints that state the new colour rarely produce stale answers.
2. Attention knockouts: the answer is fetched from the **original entries** (text lines or image patches); with code
   answers the code list fetches them; heads are shared across text and images (InternVL and Gemma, the two tested).
3. Interchange at the question tokens (P12): the question carries an **address** (which original cell to read), not
   the colour (labelled text, all four models; images: InternVL only, colour also transfers in the 7B and Gemma).
4. A stale answer is the read-out with the **default address** (the queried cell itself); a correct address rescues.
5. (P13, §5.4) With code answers, one whole-grid rotation/flip/reflection/shift almost never redirects it: stale
   0.57–0.90 in labelled text (one swap: 0.05–0.43); knockout signature general in all four models; with colour words
   Gemma (text) and the 32B mostly do not fall back.
6. Images beat row-list text in all four models but tie (InternVL) or lose (three models) to labelled text: the
   image–text gap depends on the text format (not "changes sign in all four").
7. Over-updates (P15/P16, §6): see §6 below. 8. (P17, §6 last paragraph) Given a separate source for each feature, the
   question carries a separate address for each (interchange, 4/4); behaviour follows the stated source but the other
   source still intrudes (registered verdict partial, 4/4). Wording after the 8 Oct review: "Feature-specific retrieval is
   available, but one-feature exchanges can redirect retrieval of untouched features; this spill depends on the operation
   and the query" (one-feature copies spill in InternVL/7B, 0.58/0.90, hardly in Gemma/32B, 0.02/0.03). Do not write
   "the object is the default grain" or that feature-level rebinding cannot produce the error (only *perfectly
   selective* feature updating would not). Post-hoc checks (`analysis/p17_sensitivity.py`): InternVL's H29b is +0.21
   instead of +0.25 when source-only letters may win (others unchanged); written reasoning 142 correct / 144 parsed /
   160 attempted, no output hit the token limit. Whole-tile answers: the 7B and Gemma mostly name an original tile
   (0.81, 0.80), not the new combination. Scope after the review: "in these silent tasks the interventions support
   re-addressing"; the paper no longer says the models "do not update" (a changed mapping into unchanged entries is
   itself a state), and it credits Oh & Demberg's address-vs-content heads (their §4.2) as the text precedent.

## 5. Experiment ledger
- Registered amendments 1–26 in `docs/PREREG.md` (+ integrity notes). Latest: 22–23 P12 interchange; 24–25 P13 global
  operations (grids 460–519); **26 P14** where-vs-what (grids 520–579), with the integrity note on the corrupted prefill.
- Grid blocks used: practice 0–19 (P13 pilot), 900–919 (P10 pilot), 960–979 (P14 pilot); confirmatory 160–219 (P1,
  P7, P5′), 220–279 (P3c/P3e/P3f), 280–339 (P8/P9/P9b), 340–399 (P12), 400–459 (P10 photos), 460–519 (P13),
  520–579 (P14). Escape-sprint pilots (practice only, not for claims): grids 0–19 and 900–919, people/box sets 0–59,
  COCO val photos 0–101. **Used by P15 (Amendment 27): feature grids 580–619, photo-frame
  grids 640–679, people and box sets 1000–1119; fresh COCO photos in `experiments/escape/coco_candidates_train.json`.
  Used by P16 (Amendment 28): feature grids 680–719. Used by P17 (Amendment 29): feature grids 720–759, box sets
  1120–1239 (practice pilots on grids 0–19, sets 0–19). Next free grid block: 760+; next free sets: 1240+.**
- Models and prefills: `internvl3.5-8b` "Answer: **", `qwen2.5-vl-7b` "Answer:", `gemma3-27b-4bit` "Answer: **",
  `qwen2.5-vl-32b-4bit` "Answer: **".
- Results: `results/<model>/*.jsonl` (committed); reports `results/phase2_report.txt`, `results/p13_report.txt`,
  `results/p14_report.txt`; summaries `results/p12_summary.json`, `p13_summary.json`, `p14_registered.json`.

## 6. Where the research stands (6 Oct) and the OPEN DECISION
- Clean-room sprint (`docs/CLEANROOM.md`): decision **current paper + P13** (done, in the paper).
- Novelty breakthrough sprint (`docs/NOVELTY_SPRINT.md`, 15-section memo): P14 ran on four models, independently
  validated (all 126,720 rows re-scored from rebuilt answers). Verdict: **NO NOVELTY INCREASE — KEEP CURRENT PAPER.**
  Key results: naming the source cell is only slightly easier than reporting its colour in text (+0.06 to +0.14);
  identity default in source answers in 3 of 4 models (not the 32B); a stated source helps everywhere but much less with
  images (hinted accuracy 0.20–0.83 vs readback 0.91–1.00; 3 of 4); hiding the queried cell's own patches under the
  stated source raises accuracy (3 of 4); code-list position: no consistent effect; back-patching not run (gate unmet).
  The memo lists claims we are **forbidden** to make (e.g. "knows where but not what", "image-specific", "too late").
- **Open decision for the user** (story freeze has passed): add P14 to the paper or not? Proposed, not applied:
  a supplement paragraph + table and registration row 26, and optionally one sentence in §5.3 (needs ~3 lines of cuts).
- **Escape sprint (6 Oct; `docs/ESCAPE_SPRINT.md`, final memo at the end).** Verdict: **MODERATE NOVELTY INCREASE.**
  P15 (Amendment 27, registered 16:24 IST, commit f6506ed; fresh grids 580–619 / 640–679, sets 1000–1119; four models;
  validator 0 mismatches): when an operation exchanges only one feature of two objects, models report the partner's
  value for the untouched feature far above any other value (H27a general: grid text 4/4, grid image 3/3 measurable,
  text box task 4/4, photos in frames 4/4 text and image; leak 0.40–0.58 in grid text). Hiding the partner's entry from
  the read-out removes it (H27c 4/4); models state the rule (probe 0.94–1.00, H27d 4/4); a novel value removes it (H27e
  4/4); mention-only gives no leak (0.000–0.002); word answers leak too. Not general: feature-blind form H27b (fails in
  the 32B grid text, Gemma/32B photo text, images except InternVL), no new conjunctions H27f (2/4), possessions boundary
  H27i (3/4; the 7B leaks). Claim allowed: "over-update" (not "feature-blind"). Killed candidates: C12, C13, C14, C15,
  G1 (behaviour only).
- **Decided by the user's request for the main draft (6 Oct night):** P15 is in the paper as §6 with Table 3; P14 is in
  the supplement (paragraph + registration row 26); title changed (above).
- **P16 (Amendment 28; registered 22:55 IST = 9afdbfb, pushed 22:55:59, first data 22:56:35; label fix c3cced8):**
  interchange on over-updates, fresh feature grids 680–719, labelled text, codes, four models. Validator: 78,720 rows,
  0 errors. All registered tests pass in all four: positive control; H28a (one-feature source asked about the
  untouched feature carries the partner's address: +0.23/+0.45/+0.40/+0.38 over a control source, at 0.6–0.8 depth);
  H28b (address, not content); H28c (over-updating vs correct sources +0.28 to +0.48). Over-updating sources move
  targets about as much as sources whose feature really moved. Exploratory (post hoc, disclosed): same-item coupling in
  P15 (over-update 0.44–0.79 when the moved feature is right, 0.00–0.15 when stale), `results/p15_coupling.json`.
- External "novelty positioning" workflow evaluated: `docs/POSITIONING.md` (what was used and not, collision table,
  claim labels, must-not-claim list, verdict MODERATE, stronger with P16).

## 7. Infrastructure cheat-sheet
- Environment: `cd /home/vasu/Desktop/lvr; export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error
  HF_HUB_DISABLE_PROGRESS_BARS=1; PY=.venv/bin/python`.
- Job queue: put `jobs/queue/NN_name.sh` (smoke test first, then the run); start the runner with
  `tmux new -d -s runner "bash jobs/runner.sh >> logs/runner.log 2>&1"`; a job sits in `jobs/running/`, then moves
  to `jobs/done/` (exit 0) or `jobs/failed/`; END lines carry the real exit status (jobs run with pipefail); logs in
  `logs/NN_name.log`; with `jobs/STOP` present the runner exits when the queue is empty.
- Reproducibility: model revisions pinned in `gridsim/harness.py` (`MODEL_REVISIONS`, the only cached snapshots);
  versions pinned in `pyproject.toml` and `requirements-lock.txt` (transformers 5.18.0, torch 2.9.1+cu129);
  `gridsim/interventions.py` warns on another transformers version; `tools/make_manifest.py` → `results/MANIFEST.json`
  (every committed result file: rows, SHA-256, first/last commit; jobs with runner times; Imagenette tree hash).
- Post-hoc checks (7 Oct): `analysis/pair_sensitivity.py` (P12/P16 with source–target pair resampling; no decision
  changes) and `analysis/option_mass.py` (answer validity per condition).
- P17: `experiments/escape/p17_split.py` (behaviour, boxes, written), `experiments/escape/p17_interchange.py`,
  `analysis/p17_gate.py` (pilot gate; prints only competence numbers), `analysis/p17_analysis.py` (registered; `--models`
  restricts; `--dry` for pilots), `analysis/p17_validate.py`, `analysis/p17_pc_layer.py`, `jobs/make_p17_jobs.py`,
  `figures/make_table_s_p17.py` (Table S-P17; reads `results/p17_registered.json` and the exploratory JSON),
  `figures/make_table_p15.py` (Table 3, now with the P17 rows). Harness: `ministral3-14b` and `idefics3-8b` entries
  (revisions pinned; both failed the gate; Ministral's weights were deleted afterwards, Idefics3's are cached).
- Interventions: `gridsim/interventions.py` (`set_knockout(layer, [(query_pos, key_pos)])`, `clear()`),
  `gridsim/positions.py` (`positions`, `pick_control`), P12 interchange `experiments/mechanism/p12_address.py`,
  P13 `experiments/phase2/p13_transforms.py`, P14 `experiments/phase2/p14_compose.py`.
- Analyses: `analysis/analyse_phase2.py <section>` (**running it with arguments overwrites
  results/phase2_report.txt — restore with `git checkout results/phase2_report.txt`**); `analysis/p14_analysis.py`;
  `analysis/p14_validate.py`.

## 8. Pitfalls that already bit us (avoid)
- Never generate job files through a shell loop with unquoted variables: `**` in "Answer: **" glob-expanded into a
  directory listing (P14 integrity note). Write job files from Python.
- Background waiters must match a line only the main run prints (smoke tests print the same task names), e.g.
  "coord: 1440 items" or the runner's "END <job>".
- `git stash` brings back deleted queue files (the runner could rerun them) and can delete the empty `jobs/queue/`
  (recreate with `mkdir -p jobs/queue`). Reset rebuilt PDFs before `stash pop`.
- `pkill -f <pattern>` can kill your own shell when the pattern is in the command line; use `pgrep` then `kill <pid>`.
- The verifier compares at printed precision: 0.3646 prints as 0.36, not 0.37.
- Foreground `sleep` chains are blocked; use `until <check>; do sleep N; done` with `run_in_background`, or block with
  `timeout 590 tail -F <log> | grep -m1 <line>`.
- `pgrep -f`/`pkill -f` patterns that appear in your own command line match your shell: use a bracket trick
  (`pgrep -f "esc_queue[9]"`).
- Two models do not fit on the GPU together when Gemma-27B (4-bit, ~28 GB in use) is loaded; queue, do not overlap.
- Token knockouts of object patches do not work in real photographs (the vision encoder spreads object identity):
  the positive control fails; use pixel-level masking instead.

## 9. Next steps
-2. (8 Oct) P17 done and in the paper. Before submitting: co-author read of the new §6 paragraph, abstract sentence,
   findings (v), contributions bullet 3, discussion and conclusion edits; the cuts made for space (format, global
   operations, photos, cross-format detail, related work, limitations) are listed in the 8 Oct commit message.
   Insurance: the pre-P17 paper is tagged `fallback-submission-2026-10-08`. Disk (8 Oct): LVR-7B, the COCO subset and
   Ministral-3-14B were deleted (re-downloadable; no remaining experiment needs them).
-1. Done 7 Oct (00:49–02:09 IST), review `docs/reviews/REVIEW_2026_10_07.md` (7/10; every number in it reproduced):
   title and conclusion scoped (no "not updating"; discussion says a changed mapping is itself a state; the
   "independent of the original entries" criterion became a set of tests); Oh & Demberg §4.2 credited (address vs
   content) in intro, related work and contributions; format result worded as "depends on" (InternVL ties); shared
   heads scoped to InternVL/Gemma; §6 "cannot be followed exactly" → conditional on a feature-blind address; probe and
   coupling marked as separate prompts; P16 effect marked as best of five layers; word answers relabelled (colour
   words 0.26–0.90; shape words have low option mass, now in the supplement); novel value = one per feature;
   limitations extended (cropped photos, precision, contextual image tokens, repaints not difficulty-matched); block
   sizes (60/40/120 sets), 95%/99% intervals, the option-mass sentence (one code condition at 0.81) and the result
   count (2.05 M committed rows, not independent items) corrected; supplement: pair-resampling sensitivity, P16 layer
   profiles, adaptive-sequence and local-timestamp statements; abstract and teaser caption shortened (abstract now on
   page 1); §5.4 and colour-word interchange details trimmed. Repo: verifier rewritten (see §3), validators exit 1 on
   errors, runner fixed, versions and revisions pinned, manifest, READMEs updated, PREREG integrity note (7 Oct).
   Not done (need new registered GPU runs): P16 on image arms, entry-order/label shuffles, subspace patching, mixed
   feature operations, bf16 vs NF4 on one checkpoint, counterbalanced novel values.
-2. User to-dos before submitting (cannot be done from here; full compliance review:
   `docs/reviews/WACV_LVR_2027_COMPLIANCE_2026_10_07.md`):
   (a) create the submission in the LVR workshop group (openreview.net/group?id=thecvf.com/WACV/2027/Workshop/LVR),
   put its number in `paper/paperid.tex`, rebuild both PDFs, run `paper/check_submission.py` (all pass), upload;
   (b) supplement: the CFP says "supplementary material, if any, should be placed after the references", and the form
       has one PDF field: submit ONE PDF = 8-page body, references, then the supplement (superseded 7 Oct advice: do
       not append). WACV: no supplement-only new datasets or improved-method results; introduce each in the body;
   (c) "Algorithms Track" in the header comes from the kit option `algorithms`; the workshop form has no track field,
   so this is a template label; keep it unless the organisers say otherwise;
   (d) author-side checks: all authors' OpenReview profiles and conflicts; no dual or prior submission of this work;
   whether the venue's policy asks you to disclose LLM tools used beyond the evaluated VLMs (your decision);
   (e) supplement-only P14 (same task, new grids) and the LVR-7B pilot (a model, not a dataset, now tied to the §7
   tests) are not covered by the "additional datasets" rule; the COCO pilot was removed.
0. Done 6–7 Oct night: P15 in the paper (§6, Table 3), P14 and P16 in the supplement and registration log (rows 26–28),
   grid-block table completed (P13–P16), literature refined (binding paragraph), title changed, verifier 422/422.
1. Co-author read of the new draft: title, abstract, intro findings (v) and contributions, §2 "Binding", §6 and Table 3,
   §7 discussion; supplement P15/P16/P14 paragraphs and Tables S6–S7. Decide whether to keep the new title.
2. Optional (needs space): Figure 1 has no over-update panel; a small (d) panel would need a cut elsewhere.
3. Pre-submission checklist: anonymity (no names, repo URL, hashes, acknowledgements), WACV kit compliance, every
   citation verified, verifier passes, supplement builds, body ends on page 8; submit on OpenReview by Fri 9 Oct 18:00 IST.
4. After the deadline: revoke the HF token; stop the VM.
