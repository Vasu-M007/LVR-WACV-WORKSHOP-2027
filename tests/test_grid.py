"""Unit tests for gridsim/grid.py. Run: .venv/bin/python tests/test_grid.py [--tokenizer]"""
import random
import sys

import numpy as np

from gridsim.grid import (CODE_POOL, COLOURS, CONDITIONS, INV, OP_TEXT, REAL_OPS, GridSpace, make_codebook,
                      readout_null)

for n in (3, 2):
    S = GridSpace(n)
    assert len(S.d4) == 8, (n, len(S.d4))
    assert S.element(["R90"] * 4) == S.identity
    assert S.element(["R90", "R270"]) == S.identity and S.element(["FLR", "FLR"]) == S.identity
    assert S.element(["R90", "R90"]) == S.net["R180"]
    assert S.element(["R90"])[0] == n * (n - 1)       # clockwise: top-left <- bottom-left
    assert S.element(["FLR"])[0] == n - 1             # flip LR: top-left <- top-right
    for op in REAL_OPS:
        assert S.element([op, INV[op]]) == S.identity

S = GridSpace(3)
assert S.coherence_min == 6
assert S.fixed_outer_cells(S.net["FLR"]) == [1, 7] and S.fixed_outer_cells(S.net["FTB"]) == [3, 5]
assert S.fixed_outer_cells(S.net["R90"]) == [] and S.fixed_outer_cells(S.net["R180"]) == []
# The answer is colours[element[q]]: check R90 against a hand-rotated grid.
g = np.array(COLOURS).reshape(3, 3)
assert list(np.rot90(g, k=-1).ravel()) == [COLOURS[i] for i in S.net["R90"]]

rng = random.Random(0)
for net in REAL_OPS:
    for _ in range(50):
        fam = S.history_family(net, rng)
        for name, seq in fam.items():
            assert S.element(seq) == S.net[net], (name, seq)          # endpoint fixed
            assert S.element(seq) != S.identity                      # never the identity
        assert S.n_updates(fam["minimal"]) == S.n_updates(fam["noop3"]) == S.n_updates(fam["noop5"]) == 1
        assert len(fam["noop3"]) == len(fam["noncancel3"]) == 3 and S.n_updates(fam["noncancel3"]) == 3
        assert len(fam["noop5"]) == len(fam["noncancel5"]) == 5 and S.n_updates(fam["noncancel5"]) == 5
        for k in ("noncancel3", "noncancel5"):
            seq = fam[k]
            assert not any(seq[i] == INV[seq[i + 1]] for i in range(len(seq) - 1))
            mids = S.trajectory(seq)[1:-1]
            assert len(set(mids)) == len(mids) and not set(mids) & {S.identity, S.net[net]}

# Believed-state decoding: perfect answers -> target; answers from the identity -> original.
cols = list(range(9))
seq = ["FTB", "R270", "FTB"]
tgt = S.element(seq)
best, score, coh = S.believed_state(cols, {q: cols[tgt[q]] for q in S.outer})
assert best == tgt and score == 8 and coh and S.classify(best, coh, seq) == "target"
best, _, coh = S.believed_state(cols, {q: cols[q] for q in S.outer})
assert S.classify(best, coh, seq) == "original"
mid = S.trajectory(seq)[2]
best, _, coh = S.believed_state(cols, {q: cols[mid[q]] for q in S.outer})
assert S.classify(best, coh, seq) == "stale@2"

# Codebook: a bijection from 9 colours to distinct codes.
cb, order = make_codebook(random.Random(1))
assert sorted(cb) == sorted(COLOURS) and len(set(cb.values())) == 9 and set(cb.values()) <= set(CODE_POOL)
assert sorted(order) == sorted(COLOURS)

# Inputs and prompts render for every condition and answer mode.
names = COLOURS[:]
for cond in CONDITIONS:
    kw = dict(pad_to_tokens=200, count_tokens=lambda s: len(s.split())) if cond == "E_txt_padded" else {}
    img, txt = S.make_input(cond, names, **kw)
    if CONDITIONS[cond][0] in ("grid", "blank", "rows_pixels"):
        assert img.size == (504, 504)
    for codebook in (None, cb):
        p = S.build_prompt(["R90"], 0, img is not None, txt, codebook, order)
        assert ("code" in p) == (codebook is not None)
        S.readback_prompt(0, img is not None, txt, codebook, order)
assert S.make_input("F_img_lowtok", names)[0].size == (252, 252)
assert abs(readout_null(0.8, 1.0, 0.11) - 0.8) < 1e-9

if "--tokenizer" in sys.argv:   # token-length matching of operation sentences (needs the model cache)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    lens = {op: len(tok("\n2. " + t).input_ids) - len(tok("\n2. ").input_ids) for op, t in OP_TEXT.items()}
    assert len(set(lens.values())) == 1, lens
    rng = random.Random(0)
    for net in REAL_OPS:
        fam = S.history_family(net, rng)
        L = {k: len(tok(S.build_prompt(v, 0, False, S.rows_text(names))).input_ids) for k, v in fam.items()}
        assert L["noop3"] == L["noncancel3"] and L["noop5"] == L["noncancel5"], L
    for c in COLOURS + CODE_POOL:
        assert len(tok(c).input_ids) == 1 and len(tok(c.capitalize()).input_ids) == 1, c
    print("tokenizer checks passed:", lens)

print("ALL TESTS PASSED")
