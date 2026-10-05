"""Global grid operations for P13 (one operation moves every tile): rotations, reflections, cyclic shifts.

Each operation is a permutation P of the 9 cells (row-major, 0 = top-left): after the operation, the tile at position p
is the tile that was at P[p]. The answer for a queried cell q is therefore the original colour of cell P[q]; the
visible (stale) answer is the original colour of q itself."""

def _perm(f):
    return tuple(3 * r2 + c2 for r in range(3) for c in range(3) for (r2, c2) in [f(r, c)])


# name: (instruction text, permutation)
OPS = {
    "rot90": ("Rotate the whole grid 90 degrees clockwise.", _perm(lambda r, c: (2 - c, r))),
    "rot180": ("Rotate the whole grid 180 degrees.", _perm(lambda r, c: (2 - r, 2 - c))),
    "rot270": ("Rotate the whole grid 90 degrees counterclockwise.", _perm(lambda r, c: (c, 2 - r))),
    "flipH": ("Flip the whole grid horizontally (mirror it left to right).", _perm(lambda r, c: (r, 2 - c))),
    "flipV": ("Flip the whole grid vertically (mirror it top to bottom).", _perm(lambda r, c: (2 - r, c))),
    "transpose": ("Reflect the whole grid across its diagonal from the top-left corner to the bottom-right corner.",
                  _perm(lambda r, c: (c, r))),
    "antitranspose": ("Reflect the whole grid across its diagonal from the top-right corner to the bottom-left corner.",
                      _perm(lambda r, c: (2 - c, 2 - r))),
    "shiftdown": ("Shift every row down by one; the bottom row moves to the top.", _perm(lambda r, c: ((r - 1) % 3, c))),
}


def inverse(p):
    inv = [0] * 9
    for pos, src in enumerate(p):
        inv[src] = pos
    return tuple(inv)


def check():
    # rotating 90 cw: the top-left tile ends at top-right, i.e. new[top-right] = old[top-left]
    assert OPS["rot90"][1][2] == 0 and OPS["rot90"][1][0] == 6
    assert OPS["rot270"][1] == inverse(OPS["rot90"][1])
    for name in ("rot180", "flipH", "flipV", "transpose", "antitranspose"):
        p = OPS[name][1]
        assert inverse(p) == p, name
    assert OPS["shiftdown"][1][3] == 0   # the top row moves to the middle row


check()
