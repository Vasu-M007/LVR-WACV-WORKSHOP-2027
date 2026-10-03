# tests/

| File | What it checks |
|---|---|
| `test_swaps.py` | The swap task used by every current result: one swap exchanges two cells; every family ends at the same grid (endpoint control) on 200 random grids; `noncancel3` / `noncancel5` have no immediate undo and distinct intermediate states; `chain2` is a 3-cycle; `hops`; prompt contents (steps, codebook line, answer instruction); the labelled formats L / L2 (every cell once, reading order vs a fixed shuffle); item counts on the fresh grids 160–219 |
| `test_grid.py` | The grid and the phase-0 D4 task: group logic, endpoint-fixed D4 families, believed-state decoding, codebooks, image sizes, prompts, the readout null, and with `--tokenizer` that every D4 operation sentence has the same token count (length-matched `noopK` / `noncancelK`) and colour words are single tokens |

```bash
PYTHONPATH=$PWD .venv/bin/python tests/test_swaps.py
PYTHONPATH=$PWD HF_HOME=$PWD/hf_cache .venv/bin/python tests/test_grid.py --tokenizer
```
