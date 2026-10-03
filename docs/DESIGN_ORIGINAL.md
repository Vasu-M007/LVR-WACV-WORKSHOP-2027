# The Visual Depth Tax: silent multi-step visual state tracking in MLLMs

Working repository for an **archival 8-page paper** at the *Latent Visual Reasoning (LVR)* workshop @ WACV 2027.

| | |
|---|---|
| Submission deadline | **Sun 11 Oct 2026, 17:29:59 IST** (Oct 10, 23:59:59 AoE) |
| Internal target | Fri 9 Oct 2026, 18:00 IST |
| Compute | 1× NVIDIA A100-SXM4-40GB (Google Cloud `a2-highgpu-1g`), bf16 |
| Main model | Qwen2.5-VL-7B-Instruct (second model planned: Qwen3-VL-8B-Instruct) |
| Status | See [PROGRESS.md](PROGRESS.md) for the dated log, gate decisions and every observed number |

> **Evidence policy.** Every number in this repository comes from a run logged in `explog.jsonl` with its
> `results.jsonl`. Statements are labelled as *observed*, *hypothesis*, *expected* or *interpretation*.
> No result is reported before the run that produced it has finished.

---

## 1. Research question

> With the endpoint held fixed, does supplying a state as an **image** rather than as **information-matched
> text** reduce the number of **silent** state updates a multimodal LLM can sustain? And is that loss
> depth-limited?

Image < text gaps are already known (e.g. CrossMath, IsoBench, MET-Bench), and depth-limited state tracking
in text-only transformers is already known. Neither is our contribution. The quantity we test is the
**interaction** between input modality and the number of state-changing updates *u*:

$$\frac{\partial}{\partial u}\big(A_{\text{text}}(u) - A_{\text{image}}(u)\big) \neq 0,$$

measured with the endpoint, prompt length and answer format controlled.

**Silent** means a single forward pass with a forced-choice answer read from the next-token distribution. The
model generates no chain-of-thought, so any multi-step computation has to happen inside the layers.

## 2. Task: GridSim

- **State** S₀: the 9 colours (red, orange, yellow, green, blue, purple, pink, brown, black) randomly
  permuted on a 3×3 grid, with one random permutation per grid id.
- **Operations**: `R90` (clockwise), `R270` (counter-clockwise), `R180`, `FLR` (mirror left-right),
  `FTB` (mirror top-bottom), and `NOOP`. All are elements of the dihedral group D4, and tiles move as wholes.
- **Query**: the colour of one outer cell after all operations. The answer is `colours[g(h)[q]]`, where g(h) is
  the composed net transform of history h.
- **Net transforms** are never the identity, because ignoring the instructions would otherwise be correct.
  **Fixed cells** (cells whose correct answer equals the visible colour: FLR fixes top-middle and
  bottom-middle; FTB fixes middle-left and middle-right) are excluded from accuracy.
- **Grid image**: 504×504 px with a grey background and tiles inset by 12%. Cell edges sit exactly on Qwen2.5-VL's
  28-px merged-token boundaries, giving 18×18 = **324 visual tokens** (verified at runtime).

### 2.1 Endpoint-fixed history families

Every family for a given (grid, net) ends at the **same** net transform, so the correct answers are identical
across families. Only the path changes.

| Family | Clauses | Updates *u* | Example (net = R90) | Role |
|---|---|---|---|---|
| `minimal` | 1 | 1 | `R90` | baseline |
| `noop3` | 3 | 1 | `NOOP, R90, NOOP` (real op at a random position) | length control for u = 3 |
| `noncancel3` | 3 | 3 | `FTB, R270, FTB` | 3 genuine updates |
| `noop5` | 5 | 1 | `NOOP, NOOP, NOOP, R90, NOOP` | length control for u = 5 |
| `noncancel5` | 5 | 5 | `FTB, R270, R270, R270, FLR` | 5 genuine updates |
| `detour_late` | 3 | 3 | `R90, FTB, FTB` | follow-up: stale-state attribution |
| `detour_double` | 5 | 5 | `R270, R90, R180, R180, R90` | follow-up: cancelling pairs |

`noncancel` sequences have no adjacent inverse pair, and their intermediate states are all distinct and never the
identity or the target.

**Token-length matching.** All six operation sentences tokenize to exactly **11 tokens** under the Qwen2.5-VL
tokenizer, so `noopK` and `noncancelK` prompts are **identical in length** (checked in `test_gridcore.py` and
again inside the full chat input in `check_harness.py`). The primary contrast therefore changes the number of
state updates while holding the instruction count, prompt length, endpoint and answers fixed.

### 2.2 Input conditions (how the state is supplied)

| ID | Channel | Layout | Purpose |
|---|---|---|---|
| `A_img_grid` | pixels | grid | **main visual condition** |
| `B_txt_rows` | tokens | row list ("Row 1: red, orange, …") | **main text condition** |
| `D_blank_txt` | tokens + blank image | row list | controls for image tokens merely being present |
| `E_txt_padded` | tokens | row list + neutral padding to the image token count | prompt length / number of positions |
| `F_img_lowtok` | pixels | grid at 252 px (81 tokens) | visual-token budget |
| `G_pix_rows` | pixels | row list rendered as an image | robustness: layout vs channel |
| `H_txt_ascii` | tokens | ASCII grid | robustness: layout vs channel |
| `C_img_and_txt` | both | grid + rows | redundancy (low priority) |

G and H are **robustness controls**, not a causal decomposition: OCR, spatial parsing and ASCII sequence
structure all differ.

### 2.3 Answer modes

- **`colour`**: "What color is the tile in the top-left cell? Answer with one word." Scored over the 9 colour
  words (log-sum-exp of the lower-case and capitalised single-token forms).
- **`code`** (**shared output codebook**): a per-grid random map from the 9 colours to 9 single-letter
  codes (from `BDFGHJKLMNPQRSTVWXZ`), listed in random order in **both** modalities, e.g.
  "Color codes: pink = T, red = K, …". The model must answer with the code.

**Why the codebook.** In the text condition the colour word sits in the prompt at the queried cell's position,
so the model can copy it. In the image condition it has to perceive the colour and name it. That asymmetry
alone could produce an image-specific cost that looks like a depth effect. With the codebook, both modalities
end in the same lookup (colour → code), and the answer token is never sitting at the cell position.

## 3. Measurement

- **Readback** (no operations): every cell's colour/code in every condition. This is a precondition that rules out
  plain misreading.
- **Accuracy** A_c(f): over non-fixed outer cells, for condition c and family f.
- **Gap**: D(f) = A_text(f) − A_image(f), with paired grids.
- **Primary estimand (length-matched interaction):**

  $$\Delta D_K = D(\texttt{noncancel}K) - D(\texttt{noop}K), \quad K \in \{3, 5\}$$

  This is reported per answer mode with 95% **cluster-bootstrap CIs over grids** (2,000 resamples). A GEE /
  logistic model with grid clustering (`correct ~ modality * u + net + query`) is the secondary analysis.
- **Readout-only null** (`gridcore.readout_null`): the image accuracy predicted if the modalities differed only in
  readback reliability. It is kept as a formal check, not as a contribution, because it is near-trivial when readback ≈ 100%.
  The stronger planned control is a **corrupted-text baseline**: text inputs corrupted to match the image
  condition's observed readback confusions.
- **Believed-state decoding**: query all 8 outer cells, then find the D4 element ĝ that best explains the answers
  (coherent if ≥6/8 agree, the unique-decoding threshold). Classes: `target`, `original` (capture of the given
  state), `stale@j`, `composition`, `incoherent`.

## 4. Hypotheses and competing explanations

| ID | Hypothesis | Falsified if |
|---|---|---|
| H1 | ΔD_K > 0: the image cost grows with genuine updates at matched length | CI includes 0 or ΔD ≤ 0 |
| H2 | H1 survives the controls (blank image, padding, token budget, codebook, corrupted text) | the effect vanishes under a control |
| H3 | The image condition shows a layer-wise **recoverability lag** in whole-state probes | no lag |
| H4 | Adding effective depth (back-patching) rescues image failures more than text failures | rescue rates are equal |

| Alternative explanation | How it is addressed |
|---|---|
| Unreliable visual readout | readback ≥95%; readout null; corrupted-text baseline |
| Copying the answer word from text | shared codebook answer mode |
| Distance between the image and the answer / prompt length | `noopK` vs `noncancelK` at identical token length |
| Image tokens merely being present | `D_blank_txt` |
| Number of positions | `E_txt_padded` |
| Visual-token density | `F_img_lowtok` |
| Layout rather than channel | `G_pix_rows`, `H_txt_ascii` (robustness only) |
| Reasoning suppression in generated text | silent forced choice: no generation |

**Language rules for the paper:** "recoverability", "decodability", "causal influence", "effective depth". Never
"the model reasons verbally", and never "lost" or "formed" based on probes alone. The 3B-vs-7B comparison is
correlational, not causal.

## 5. Experiment plan and gates

| Exp | Question | Gate (stop and decide) |
|---|---|---|
| **E0** | Feasibility: readback, dynamic range (A/B/D × 5 families × 2 answer modes, 20 grids) | Readback ≥95%; image u = 1 accuracy ≥ chance + 30 pts; text u = 5 accuracy ≥ chance + 15 pts |
| **E1** | Headline ΔD with CIs (~60 grids) | ΔD > 0 with the CI excluding 0 |
| **E2** | Controls (E, F, G, H, corrupted text); hidden states saved | The effect survives the controls |
| **E3** | Believed-state classes (from E1/E2 data) | n/a |
| **E4** | Layer-wise whole-state probes (8 cells × 9 colours + transform id) | Lag ≥2 layers with a CI |
| **E5** | Back-patching (same-model extra depth), image vs text failures | Selective rescue for images |
| **E6** | Replication on Qwen3-VL-8B | Same direction |
| E7 (optional) | An intermediate state injected as an image vs as text | Only if E1–E5 hold |

**Explicitly out of scope** (scope control for an 8-day schedule): interchange patching, a "cascade equivalence"
claim, latent-token checkpoint audits, new training recipes.

## 6. Implementation

```
gridcore.py        task: D4 ops, history families, conditions, codebook, rendering, prompts, decoding, null model
test_gridcore.py   unit tests (python test_gridcore.py --tokenizer)
items.py           paired item generation (same grids/histories/codebooks across conditions)
harness.py         Qwen-VL forced-choice scorer; per-image vision-feature cache; hidden-state capture
check_harness.py   GPU correctness checks (visual tokens, padding, greedy agreement, length matching, throughput)
run.py             resumable experiment runner -> results/<model>/<exp>/results.jsonl, explog.jsonl
analyse.py         readback, accuracy tables, D(f), length-matched dD with cluster-bootstrap CIs
explog.jsonl       compute log (GPU, passes, runtime, throughput, VRAM peak, args)
PROGRESS.md        dated log of decisions, gates and observed results
```

**Harness verification** (observed on 2 Oct 2026, `check_harness.py`):
- 324 image tokens for the 504-px grid; 81 for the 252-px grid.
- Batched (left-padded) vs single-item scoring: max probability difference 0.02, top-option log-prob difference ≤ 0.05 (bf16 noise).
- Greedy generation agrees with the forced-choice answer on 48/48 items.
- Cached vision features are bit-identical to uncached ones (max probability difference 0.0). The cache raises image throughput from ~6 to ~22–26 items/s.

### Reproduce

```bash
python3 -m venv --system-site-packages .venv       # system torch 2.9.1+cu129
.venv/bin/pip install "transformers>=4.57" accelerate qwen-vl-utils statsmodels scikit-learn pandas matplotlib scipy "jinja2>=3.1"
.venv/bin/pip install --no-deps torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu129   # only if system torchaudio mismatches
export HF_HOME=$PWD/hf_cache
.venv/bin/python test_gridcore.py --tokenizer
.venv/bin/python check_harness.py
.venv/bin/python run.py --exp E0 --grids 0-19
.venv/bin/python analyse.py results/qwen2.5-vl-7b/E0/results.jsonl
```

Seeds are deterministic strings: `grid-{id}` (colours), `fam-{grid}-{net}` (histories), `code-{grid}` (codebook).
