# Progress log

All times are IST (UTC+5:30). Newest entries first. Each experiment entry links to its results file and compute-log line.
Labels: **[Observed]** comes from a finished run · **[Decision]** is a choice made at a checkpoint · **[Plan]** is not yet run.

## Status board

| Item | State |
|---|---|
| CP2 idea decision | Approved 2 Oct with the external reviewer's required changes |
| Environment + harness | Done and verified (2 Oct) |
| E0 feasibility (Gate 1) | **Running** (started 2 Oct 17:15) |
| E1 headline ΔD (Gate 2) | Not started |
| E2 controls (Gate 3) | Not started |
| E4 probes / E5 back-patching | Not started |
| E6 Qwen3-VL-8B | Not started |
| Story freeze | Target Tue 6 Oct 12:00 |
| Submission | Target Fri 9 Oct 18:00 (hard deadline Sun 11 Oct 17:29:59) |

---

## Fri 2 Oct 2026

### ~17:15: E0 launched [Observed: run in progress]
- `run.py --exp E0 --grids 0-19`: conditions A/B/D × families minimal/noop3/noncancel3/noop5/noncancel5 ×
  answer modes colour/code × 5 nets × 8 outer-cell queries, plus readback of all 9 cells. **25,080 forward passes.**
- Throughput ~24–27 items/s on average (images ~22/s, text ~55/s).

### ~17:00: Harness verified [Observed]
- `check_harness.py`: 324 visual tokens per grid image (81 for the low-token grid). Batched vs single
  scoring differs by ≤0.02 in probability (bf16). Greedy generation matches the forced choice 48/48.
  `noop5` and `noncancel5` chat inputs have identical token counts.
- The per-image vision-feature cache gives bit-identical outputs and ~3.5× higher image throughput.

### ~16:50: Design decisions (CP2) [Decision]
Adopted from the plan review and an independent external review:
1. **Length-matched primary contrast:** `noopK` vs `noncancelK` (K = 3, 5). The six operation sentences were
   rewritten to be exactly 11 tokens each, so the paired prompts are identical in length.
2. **Shared output codebook** answer mode in both modalities, against the copy-vs-perceive confound
   (this replaces a symbol-key text-only control, which would have added a lookup only on the text side).
3. **Primary statistic:** ΔD = D(noncancelK) − D(noopK), with 95% cluster-bootstrap CIs. Mixed / GEE models
   are secondary.
4. **Corrupted-text baseline** planned. The analytic readout null is kept as a formal check only.
5. Channel/layout conditions (G, H) are robustness controls, not a novelty claim. 3B vs 7B is correlational only.
6. **Scope cut:** no interchange patching, no cascade-equivalence claim, no LVR-checkpoint audit. One causal
   test (back-patching = same-model extra depth). One second model (Qwen3-VL-8B).
7. Hardware correction: the GPU is an A100 **40 GB** (`a2-highgpu-1g`), not 80 GB. Models run one at a time.

### ~16:45: Project started from scratch
- Previous planning folder discarded at the user's request. All code was written fresh in this repository.
