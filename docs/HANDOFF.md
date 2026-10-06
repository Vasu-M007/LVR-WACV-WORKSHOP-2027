# Session handoff — LVR @ WACV 2027 paper (state at Tue 6 Oct 2026, 16:20 IST)

Paste this into a new session, or tell it: "Read /home/vasu/Desktop/lvr/docs/HANDOFF.md and continue."

## 0. First five minutes in a new session
1. `cd /home/vasu/Desktop/lvr && git log --oneline | head -15 && git status --short` (expect clean apart from untracked
   smoke files; last commits are the escape-sprint checkpoint, 6 Oct afternoon).
2. `PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py | tail -3` — expect **311 / 311 numeric checks pass**.
3. GPU work in progress is NOT in `jobs/` yet: escape-sprint pilots run from `logs/esc_queue*.sh` (check
   `tail logs/esc_queue9.log`; `jobs/STOP` is still present, the runner is idle). Confirmatory P15 jobs are written by
   `jobs/make_p15_jobs.py` only after Amendment 27 is committed and pushed.
4. Read this file, then `docs/ESCAPE_SPRINT.md` (running log of the 6 Oct afternoon sprint, C12–C16, G1), then
   `docs/NOVELTY_SPRINT.md` and the end of `docs/PROGRESS.md`. Do not re-run experiments "to check": every result is
   committed, and P13/P14 have validators (P15 has `analysis/p15_validate.py`).
5. Ask the user the open decisions in §6 before touching the paper.

## 1. Who, what, where
- User: vasu (vasumahajan343@gmail.com), works in IST. Archival 8-page paper for the LVR workshop @ WACV 2027.
- Title: **From State Update to Stale Lookup: Diagnosing Silent State Tracking in Vision-Language Models**.
- Repo: `/home/vasu/Desktop/lvr` (GitHub `Vasu-M007/LVR-WACV-WORKSHOP-2027`, branch `main`), on a GCP a2-highgpu-1g
  VM (1× A100 40 GB; one model on the GPU at a time).
- Deadlines: story freeze Tue 6 Oct 12:00 IST (**passed**); target submission **Fri 9 Oct 18:00 IST**; hard deadline
  **Sun 11 Oct 17:29 IST** (10 Oct AoE), OpenReview. CFP: https://chenliu-1996.github.io/LVR-WACV2027/ (archival:
  8 pages with the WACV 2027 kit, references extra; notification 30 Oct; camera-ready 20 Nov).
- Briefing page for the user (private): https://claude.ai/artifact/R19QG9b5oVxeXeUtKiKSNW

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
- **Page limit is exactly met**: the body (through the Conclusion) ends at the bottom of page 8; references start on
  page 9. Check with `pdftotext -f 9 -l 9 -layout main.pdf - | head` (must start with References). Any addition needs
  an equal cut. main.pdf = 10 pages, supplementary.pdf = 10 pages, both build with 0 errors.
- Outline: 1 Intro · 2 Related work (incl. "Imagined transformations": Wang et al. 2606.07641, MindEdit-Bench 2607.00491)
  · 3 Task and protocol · 4 Behaviour (4.1 stale errors; 4.2 image–text sign flip) · 5 Mechanism (5.1 knockouts;
  5.2 address via interchange, Table 2, Fig. 6; 5.3 default address; **5.4 one global operation, Table 3**; 5.5 photos
  and query position) · 6 Written reasoning · 7 Discussion and limitations · 8 Conclusion.
- Tables come from `figures/make_tables.py` → `figures/table_*.tex`; copy into `paper/` with minus signs typeset:
  `sed -E 's/(^| )-([0-9])/\1$-$\2/g' ../figures/table_p13.tex > table_p13.tex`.
- `paper/verify_paper.py` recomputes every number in main.tex, Figure 1 and key supplement numbers from raw results:
  311/311. Extend it whenever a number is added.
- Supplement fix already applied: `\let\cref\relax` before `\externaldocument[M-]{main}`.

## 4. What the paper claims (one line each; numbers are in the paper and verified)
1. Silent single-token answers after swaps are mostly **stale** (the queried cell's original colour), growing with the
   number of swaps at a fixed net effect, in four VLMs: Qwen2.5-VL-32B (4-bit), InternVL3.5-8B, Qwen2.5-VL-7B,
   Gemma-3-27B (4-bit). Repaints that state the new colour rarely produce stale answers.
2. Attention knockouts: the answer is fetched from the **original entries** (text lines or image patches); with code
   answers the code list fetches them; heads are shared across text and images.
3. Interchange at the question tokens (P12): the question carries an **address** (which original cell to read), not
   the colour (labelled text, all four models; images: InternVL only, colour also transfers in the 7B and Gemma).
4. A stale answer is the read-out with the **default address** (the queried cell itself); a correct address rescues.
5. (P13, §5.4) With code answers, one whole-grid rotation/flip/reflection/shift almost never redirects it: stale
   0.57–0.90 in labelled text (one swap: 0.05–0.43); knockout signature general in all four models; with colour words
   Gemma (text) and the 32B mostly do not fall back.
6. Images beat row-list text but tie or lose to labelled text (the sign of the image–text gap depends on text format).

## 5. Experiment ledger
- Registered amendments 1–26 in `docs/PREREG.md` (+ integrity notes). Latest: 22–23 P12 interchange; 24–25 P13 global
  operations (grids 460–519); **26 P14** where-vs-what (grids 520–579), with the integrity note on the corrupted prefill.
- Grid blocks used: practice 0–19 (P13 pilot), 900–919 (P10 pilot), 960–979 (P14 pilot); confirmatory 160–219 (P1,
  P7, P5′), 220–279 (P3c/P3e/P3f), 280–339 (P8/P9/P9b), 340–399 (P12), 400–459 (P10 photos), 460–519 (P13),
  520–579 (P14). Escape-sprint pilots (practice only, not for claims): grids 0–19 and 900–919, people/box sets 0–59,
  COCO val photos 0–101. **Reserved for P15 (Amendment 27, not yet registered): feature grids 580–619, photo-frame
  grids 640–679, people and box sets 1000–1119; fresh COCO photos in `experiments/escape/coco_candidates_train.json`.
  Next free grid block after that: 680+.**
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
- **Escape sprint (6 Oct, 13:50 IST onward; `docs/ESCAPE_SPRINT.md`).** Brief from the user: find a genuinely new,
  general contribution outside the saturated family, with a novelty gate and a generalisation gate. Killed or
  incremental: C12 (VLM vs base LLM: template effect as large as the gap), C13 (operations before the state: premise
  order), C14 (two states: proactive interference), C15 (LVR-7B latents: item-independent push, no imagery, one base
  model), G1 (COCO photo swaps: stale default holds behaviourally, no consistent causal signature).
  **Leading candidate C16, feature-blind updates (pilots only, practice data):** when told to swap only the colours
  (or only the shapes) of two tiles, models also report the partner's untouched feature (leak 0.40–0.54 in text, vs a
  bystander rate near 0.01), about as often as they update the moved feature in InternVL and the 7B (selectivity
  ~0); Gemma updates the moved feature ~0.93 and still leaks ~0.54. Hiding the partner's entry from the read-out
  removes the leak (0.61→0.01, 0.69→0.04, 0.60→0.03). Models state the rule correctly when asked (0.74–1.00). Holds
  with word answers, three wordings, explicit values, a novel value removes it (untouched accuracy 0.98–0.99 vs
  0.36–0.43), mention-only gives no leak (0.00), new conjunctions are almost never chosen (0.03–0.18), the classic box
  task leaks too (0.39–0.53), possessions (people with hats and pets) do not (0.00–0.19): the update re-points whole
  objects. Draft registration: scratch draft summarised in the sprint log (H27a–h, measurability rule, kill rules).
- **Second open decision:** after the registered P15 run, whether C16 enters the paper (proposed: new §5.4 "The
  address points to whole objects", one table, cuts elsewhere; possibly a new title) or stays in the supplement.

## 7. Infrastructure cheat-sheet
- Environment: `cd /home/vasu/Desktop/lvr; export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error
  HF_HUB_DISABLE_PROGRESS_BARS=1; PY=.venv/bin/python`.
- Job queue: put `jobs/queue/NN_name.sh` (smoke test first, then the run); start the runner with
  `tmux new -d -s runner "bash jobs/runner.sh >> logs/runner.log 2>&1"`; jobs move to `jobs/done/`, logs to
  `logs/NN_name.log`; with `jobs/STOP` present the runner exits when the queue is empty.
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
0. Escape sprint: let `logs/esc_queue9.sh` finish (Gemma novel/mention/conj/photo-frame; 32B feature + boxes);
   finalise Amendment 27 from the draft (fresh blocks above), commit and push it, generate the P15 jobs with
   `jobs/make_p15_jobs.py`, run them through `jobs/runner.sh` (about 4 h for four models), then
   `analysis/esc_c16.py --conf` and `analysis/p15_validate.py`; write the final escape-sprint memo with a verdict.
1. Ask the user: P14 into the supplement (and §5.3 sentence) — yes/no. If yes: add a P14 paragraph + table generated
   from `results/p14_registered.json`, registration row 26 (+ integrity note) in `tab:s-reg`, verifier checks; rebuild;
   keep page 8.
2. Small supplement fix to propose: the grid-block table (`supplementary.tex`, around line 100) lacks P13 (460–519)
   and, if added, P14 (520–579).
3. Co-author read: abstract, intro findings, §5.2–5.4, Tables 2–3, Fig. 1(b), Fig. 6.
4. Pre-submission checklist: anonymity (no names, repo URL, hashes, acknowledgements), WACV kit compliance, every
   citation verified, verifier passes, supplement builds, body ends on page 8; submit on OpenReview by Fri 9 Oct 18:00 IST.
5. After the deadline: revoke the HF token; stop the VM.
