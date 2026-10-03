"""Unit tests for the swap task (gridsim/swaps.py) and the text formats used in phase 2. Run: python tests/test_swaps.py"""
import random

from gridsim.grid import CELL_NAMES, COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, hops, noncancel, prompt

S = GridSpace(3)
NAMES = CELL_NAMES[3]

# apply: one swap exchanges exactly two cells; trajectories start at the identity
assert apply([(0, 8)])[-1] == (8, 1, 2, 3, 4, 5, 6, 7, 0)
assert apply([])[-1] == tuple(range(9)) and apply(["noop", "pause"])[-1] == tuple(range(9))

# families: endpoint control on 200 random (grid, net) cases
for g in range(200):
    rng = random.Random(f"swap-{g}")
    for net in rng.sample(PAIRS, 5):
        fams = families(net, rng)
        target = apply([net])[-1]
        for name in ("minimal", "filler3", "noop3", "noncancel3"):
            assert apply(fams[name][0])[-1] == target, (g, net, name)          # same final grid
        assert sum(isinstance(p, tuple) for p in fams["noop3"][0]) == 1 and len(fams["noop3"][0]) == 3
        assert fams["filler3"][1] is True and fams["minimal"][1] is False
        seq3 = fams["noncancel3"][0]
        assert len(seq3) == 3 and all(seq3[i] != seq3[i + 1] for i in range(2))   # no immediate undo
        c2 = apply(fams["chain2"][0])[-1]
        assert sum(c2[q] != q for q in range(9)) == 3                             # chain2 is a 3-cycle
        seq5 = noncancel(net, 5, random.Random(f"nc5-{g}-{net}"))
        assert len(seq5) == 5 and apply(seq5)[-1] == target
        mids = apply(seq5)[1:-1]
        assert len(set(mids)) == len(mids) and tuple(range(9)) not in mids and target not in mids

# hops: how many swaps moved the tile that ends in the queried cell
assert hops([(0, 1), (1, 2)], 2) == 2 and hops([(0, 1), (1, 2)], 0) == 1 and hops([(0, 1)], 5) == 0

# prompts: number of steps, codebook line only in code mode, the queried cell is named
names = grid_colours(160)
_, rows = S.make_input("B_txt_rows", names)
seq = [(0, 4), (1, 4), (0, 4)]
p = prompt("B_txt_rows", seq, 0, False, rows)
assert p.count("Swap the tiles") == 3 and "top-left cell? Answer with one word." in p and "Color codes" not in p
cb, order = make_codebook(random.Random("code-160"))
pc = prompt("B_txt_rows", seq, 0, False, rows, False, cb, order)
assert "Color codes: " in pc and pc.endswith("Answer with one letter.")

# phase-2 text formats: L lists every cell once in reading order; L2 = same lines, fixed shuffled order
_, L = S.make_input("L_txt_labelled", names)
_, L2 = S.make_input("L2_txt_labelled_shuf", names)
assert L.splitlines() == [f"{NAMES[k]}: {names[k]}" for k in range(9)]
assert sorted(L2.splitlines()) == sorted(L.splitlines()) and L2 != L
assert S.make_input("L2_txt_labelled_shuf", names)[1] == L2                      # deterministic per grid

# item counts on the fresh grids 160-219 (per condition and answer mode): 600 per 1-net-swap family, 900 for chain2
counts = {}
for g in range(160, 220):
    rng = random.Random(f"swap-{g}")
    for net in rng.sample(PAIRS, 5):
        for f, (seq, fil) in families(net, rng).items():
            final = apply(seq)[-1]
            counts[f] = counts.get(f, 0) + sum(final[q] != q for q in range(9))
assert counts == {"minimal": 600, "filler3": 600, "noop3": 600, "noncancel3": 600, "chain2": 900}, counts
assert sorted(set(grid_colours(160))) == sorted(COLOURS)
print("ALL SWAP TESTS PASSED")
