"""Tile-swap task on the 3x3 colour grid: a state is a tuple st with st[pos] = original cell whose tile is now at pos.
Operations swap the tiles of two named cells. Families fix the endpoint (net) and vary the history."""
import itertools

from .grid import CELL_NAMES

NAMES = CELL_NAMES[3]
PAIRS = list(itertools.combinations(range(9), 2))
NOOP = "Keep all the tiles exactly where they are."
PAUSE = "Do nothing in this step."
FILLER = ["Each tile is a solid square of one color.", "Tiles never change color."]


def apply(seq):
    """Trajectory of states; non-tuple entries ("noop", "pause") leave the state unchanged; names of global operations
    (gridsim.transforms.OPS, P13) permute every tile."""
    from .transforms import OPS
    st = list(range(9))
    traj = [tuple(st)]
    for p in seq:
        if isinstance(p, tuple):
            a, b = p
            st[a], st[b] = st[b], st[a]
        elif p in OPS:
            perm = OPS[p][1]
            st = [st[perm[pos]] for pos in range(9)]
        traj.append(tuple(st))
    return traj


def noncancel(net, k, rng, tries=200000):
    """k swaps composing to the single swap `net`; no adjacent repeats; distinct intermediates, never e or the target."""
    e, g = tuple(range(9)), apply([net])[-1]
    for _ in range(tries):
        seq = [rng.choice(PAIRS) for _ in range(k - 1)]
        st = apply(seq)[-1]
        diff = [i for i in range(9) if st[i] != g[i]]
        if len(diff) != 2:
            continue
        seq.append(tuple(diff))
        mids = apply(seq)[1:-1]
        if any(seq[i] == seq[i + 1] for i in range(k - 1)) or set(mids) & {e, g} or len(set(mids)) != len(mids):
            continue
        return seq
    raise RuntimeError(f"no sequence for {net}, k={k}")


def hops(seq, q):
    """Number of swaps that moved the tile which ends at cell q."""
    pos, n = q, 0
    for p in reversed([p for p in seq if isinstance(p, tuple)]):
        if pos in p:
            pos = p[1] if pos == p[0] else p[0]
            n += 1
    return n


def families(net, rng):
    """{name: (seq, filler)}. minimal/filler3/noop3 end at `net`; chain2 is two swaps sharing a cell (a 3-cycle)."""
    fams = {"minimal": ([net], False), "filler3": ([net], True)}
    s = ["noop"] * 3
    s[rng.randrange(3)] = net
    fams["noop3"] = (s, False)
    fams["noncancel3"] = (noncancel(net, 3, rng), False)
    c = rng.choice([x for x in range(9) if x not in net])
    fams["chain2"] = ([net, tuple(sorted((net[1], c)))], False)
    return fams


def step_text(p):
    from .transforms import OPS
    if p in OPS:
        return OPS[p][0]
    if p == "noop":
        return NOOP
    if p == "pause":
        return PAUSE
    return f"Swap the tiles in the {NAMES[p[0]]} and {NAMES[p[1]]} cells."


def head(condition, has_image, state_text):
    if condition == "G_pix_rows":
        return ["The image lists the colors of a 3x3 grid of tiles, row by row."]
    if has_image and state_text is None:
        return ["The image shows a 3x3 grid of colored tiles."]
    if has_image:
        return ["The image shows a 3x3 grid of colored tiles. Here is the grid as text:", state_text]
    return ["Here is a 3x3 grid of colored tiles:", state_text]


def question(q, codebook=None, code_order=None, after_ops=True):
    where = f"the tile in the {NAMES[q]} cell"
    when = "After all the operations, w" if after_ops else "W"
    if codebook is None:
        return [f"{when}hat color is {where}? Answer with one word."]
    cb = "Color codes: " + ", ".join(f"{c} = {codebook[c]}" for c in code_order) + "."
    return [cb, f"{when}hat is the code of the color of {where}? Answer with one letter."]


def prompt(condition, seq, q, has_image, state_text, filler=False, codebook=None, code_order=None):
    h = head(condition, has_image, state_text)
    if not seq:   # readback
        return "\n".join(h + question(q, codebook, code_order, after_ops=False))
    h.append("Apply the following operations to the grid, in order. Each operation moves whole tiles; "
             "tiles keep their color.")
    steps = "\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq))
    if filler:
        steps += "\n" + " ".join(FILLER)
    return "\n".join(h + [steps] + question(q, codebook, code_order))
