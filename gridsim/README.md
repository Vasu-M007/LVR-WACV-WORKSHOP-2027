# gridsim/: the core library

Everything that defines the task and how a model is scored. Experiment scripts import from here; nothing in this folder
runs an experiment by itself. Install once with `pip install -e .` from the repository root (or set `PYTHONPATH` to it).

| Module | Contents | Used by |
|---|---|---|
| `grid.py` | The 3×3 colour grid (`GridSpace`): the nine colours, cell names, **input conditions** (`CONDITIONS`: image grid, row list, labelled lines, ASCII grid, padded rows, rendered rows, …), image rendering (tile edges on the model's visual-token edges), codebooks, and the D4 rotation/flip machinery of phase 0 | everything |
| `swaps.py` | The tile-swap task: `apply` (state trajectory), `families` (the endpoint-matched history families), `noncancel` (k swaps composing to one net swap), `hops`, and `prompt` (the exact prompt text for any condition, history, query and answer mode) | all swap experiments |
| `items.py` | `grid_colours(grid_id)` (the deterministic colour permutation of a grid) and paired item generation for the phase-0 D4 task | everything |
| `harness.py` | `Scorer`: loads a supported VLM (Qwen2.5-VL 7B / 32B-NF4, Qwen3-VL-8B, InternVL3.5-8B, Gemma-3-12B / 27B-NF4), builds chat prompts with the answer **prefill**, and scores items **silently**: log-softmax of the next token, log-sum-exp over the case variants of each valid answer, forced choice. Also returns option mass (format compliance), image-token counts and, on request, answer-position hidden states | all experiments |
| `interventions.py` | Answer-position attention masking: at text-decoder layers ≥ ℓ, the last (answer) position cannot attend to a chosen set of token positions. Implemented by wrapping the SDPA attention function; vision towers are untouched. `spans()` finds the token positions of substrings | H8, P3a′ |
| `stats.py` | `Boot`: the grid-clustered bootstrap. Rates are ratios of sums within each resample of grids (4,000 by default); row 0 is the observed sample | every analysis |

## Key design decisions (and where they are checked)

- **Silent forced choice.** No text is generated in the main experiments; the answer is the highest-scoring valid option.
  Greedy generation agreed with the forced choice on 48/48 items (phase-0 check, `experiments/d4_feasibility/check_harness.py`).
- **Format compliance.** The share of next-token probability on valid answers (`option_mass`) is recorded for every
  item. The prefill per model is chosen by a fixed rule (`experiments/swaps/choose_prefix.py`): ≥ 0.97 everywhere.
- **Deterministic items.** Colours (`grid-<id>`), swap histories (`swap-<id>`), codebooks (`code-<id>`), 5-swap
  sequences (`nc5-<grid>-<net>`) all come from string-seeded RNGs, so any item can be regenerated exactly.
- **Image tokens.** Qwen2.5-VL: 504-px grid → 324 tokens, tile edges on 28-px token edges. InternVL3.5: one 448-px tile
  → 256 tokens (16×16, row-major). Gemma-3: one 896-px view → 256 tokens. The vision-feature cache is Qwen-only.
- **4-bit models** keep the vision encoder, projector and output head in bf16 (`SKIP_4BIT` in `harness.py`).

Tests: `tests/test_grid.py` (task logic, token-length matching of operation sentences).
