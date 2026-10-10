"""GridSim core: D4 transforms on a 3x3 colour grid, endpoint-fixed history families,
input conditions (image / text / controls), answer modes (colour word / shared codebook),
rendering, prompts, believed-state decoding and the readout-only null model. No model code.

A "state" is an index grid: state[r, c] = the original (S0) flat cell index whose tile now
sits at (r, c). Every trajectory state is an element of D4, stored as a tuple of flat indices.
The answer for query cell q after history h is colours[element(h)[q]].
"""
import itertools

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OPS = {
    "R90": lambda g: np.rot90(g, k=-1),   # 90 degrees clockwise
    "R270": lambda g: np.rot90(g, k=1),   # 90 degrees counter-clockwise
    "R180": lambda g: np.rot90(g, k=2),
    "FLR": lambda g: g[:, ::-1],          # mirror left <-> right
    "FTB": lambda g: g[::-1, :],          # mirror top <-> bottom
    "NOOP": lambda g: g,
}
REAL_OPS = ["R90", "R270", "R180", "FLR", "FTB"]
INV = {"R90": "R270", "R270": "R90", "R180": "R180", "FLR": "FLR", "FTB": "FTB"}
# Every operation sentence has the same token count under the Qwen2.5-VL tokenizer, so that
# noopK and noncancelK prompts are token-length matched (checked in tests/test_grid.py).
OP_TEXT = {
    "R90": "Rotate the whole grid by 90 degrees, clockwise.",
    "R270": "Rotate the whole grid 90 degrees counter-clockwise.",
    "R180": "Rotate the whole grid by 180 degrees around.",
    "FLR": "Mirror the whole grid horizontally, swapping its left and right.",
    "FTB": "Mirror the whole grid vertically, swapping its top and bottom.",
    "NOOP": "Keep the whole grid exactly as it is for this step.",
}
CELL_NAMES = {
    3: {0: "top-left", 1: "top-middle", 2: "top-right", 3: "middle-left", 4: "center",
        5: "middle-right", 6: "bottom-left", 7: "bottom-middle", 8: "bottom-right"},
    2: {0: "top-left", 1: "top-right", 2: "bottom-left", 3: "bottom-right"},
}
PALETTE = {  # 9 task colours; SPARE is the novel colour for the input-level capture test
    "red": (220, 40, 40), "orange": (245, 140, 20), "yellow": (240, 220, 30),
    "green": (40, 160, 60), "blue": (40, 90, 220), "purple": (130, 50, 170),
    "pink": (240, 120, 180), "brown": (120, 75, 35), "black": (20, 20, 20),
}
COLOURS = list(PALETTE)
SPARE = ("cyan", (40, 210, 220))
# Shared output codebook: arbitrary single-letter codes (no vowels, so no English words).
CODE_POOL = list("BDFGHJKLMNPQRSTVWXZ")
# Pixels per merged visual token: Qwen2.5-VL patch 14 x merge 2 = 28; Qwen3-VL 16 x 2 = 32.
TOKEN_PX = {"qwen2.5-vl": 28, "qwen3-vl": 32, "internvl": 28, "gemma3": 28, "mistral3": 28, "idefics3": 28,
            "molmo2": 28}   # InternVL / Gemma-3 / Molmo2 resize (448 / 896 / 378 px)
PAD_SENTENCE = "This sentence is padding and carries no information."

# name: (image kind, state-text kind)
CONDITIONS = {
    "A_img_grid": ("grid", None),          # pixels x grid layout (main visual condition)
    "B_txt_rows": (None, "rows"),          # tokens x row list (main text condition)
    "C_img_and_txt": ("grid", "rows"),     # both
    "D_blank_txt": ("blank", "rows"),      # text + blank image: presence of image tokens
    "E_txt_padded": (None, "rows+pad"),    # text padded to the image token count
    "F_img_lowtok": ("grid_low", None),    # same grid with ~1/4 of the visual tokens
    "G_pix_rows": ("rows_pixels", None),   # pixels x row list (text rendered as image)
    "H_txt_ascii": (None, "ascii"),        # tokens x grid layout
    "L_txt_labelled": (None, "labelled"),  # tokens, every cell named ("top-left: red"): no positional indexing
    "L2_txt_labelled_shuf": (None, "labelled_shuffled"),   # same, lines in a fixed random order
}
ANSWER_MODES = ("colour", "code")


class GridSpace:
    def __init__(self, n=3, tokens_per_side=18):
        assert tokens_per_side % n == 0
        self.n, self.tokens_per_side = n, tokens_per_side
        self.centre = (n * n) // 2 if n % 2 else None
        self.outer = [q for q in range(n * n) if q != self.centre]
        self.identity = tuple(range(n * n))
        self.cell_name = CELL_NAMES[n]
        self.d4 = sorted({self.element(p) for k in range(4) for p in itertools.product(REAL_OPS, repeat=k)})
        self.net = {op: self.element([op]) for op in REAL_OPS}
        min_diff = min(sum(a[q] != b[q] for q in self.outer) for a, b in itertools.combinations(self.d4, 2))
        self.coherence_min = len(self.outer) - (min_diff - 1) // 2   # unique-decoding threshold

    # ---- group logic ----
    def element(self, seq):
        s = np.arange(self.n * self.n).reshape(self.n, self.n)
        for op in seq:
            s = OPS[op](s)
        return tuple(int(x) for x in s.ravel())

    def trajectory(self, seq):
        out, s = [self.identity], np.arange(self.n * self.n).reshape(self.n, self.n)
        for op in seq:
            s = OPS[op](s)
            out.append(tuple(int(x) for x in s.ravel()))
        return out

    @staticmethod
    def n_updates(seq):
        """State-changing updates: every non-NOOP op counts, including cancelling pairs."""
        return sum(op != "NOOP" for op in seq)

    def fixed_outer_cells(self, elem):
        """Cells whose correct answer equals the visible S0 colour; excluded from accuracy."""
        return [q for q in self.outer if elem[q] == q]

    # ---- endpoint-fixed history families ----
    def noncancel(self, net, k, rng, tries=20000):
        """k ops, composite = net, no adjacent inverse pair, intermediate states distinct and not e or g."""
        g, e = self.net[net], self.identity
        for _ in range(tries):
            p = [rng.choice(REAL_OPS) for _ in range(k)]
            if self.element(p) != g or any(p[i] == INV[p[i + 1]] for i in range(k - 1)):
                continue
            mids = self.trajectory(p)[1:k]
            if not set(mids) & {e, g} and len(set(mids)) == min(len(mids), 6):
                return p
        raise RuntimeError(f"no non-cancelling sequence for {net}, k={k}")

    def noop_seq(self, net, k, rng):
        """k clauses: one real op (the net) at a random position, k-1 NOOPs. u = 1."""
        seq = ["NOOP"] * k
        seq[rng.randrange(k)] = net
        return seq

    def history_family(self, net, rng):
        """{family: ops}. Every family ends at the same net transform."""
        g, e = self.net[net], self.identity
        fam = {"minimal": [net],
               "noop3": self.noop_seq(net, 3, rng),
               "noncancel3": self.noncancel(net, 3, rng),
               "noop5": self.noop_seq(net, 5, rng),
               "noncancel5": self.noncancel(net, 5, rng)}
        early = [a for a in REAL_OPS if self.element([a]) not in (e, g)]
        late = [a for a in REAL_OPS if self.element([net, a]) not in (e, g)]
        a = rng.choice(late)
        fam["detour_late"] = [net, a, INV[a]]                # states e,g,ga,g
        a, b = rng.sample(early, 2)
        fam["detour_double"] = [a, INV[a], b, INV[b], net]
        return fam

    # ---- believed-state decoding over all outer-cell queries ----
    def believed_state(self, colours, answers):
        """colours: flat list of S0 colour ids; answers: {cell: colour id}."""
        scored = sorted(((sum(answers[q] == colours[h[q]] for q in answers), h) for h in self.d4), reverse=True)
        score, best = scored[0]
        return best, score, score >= self.coherence_min

    def classify(self, best, coherent, seq):
        if not coherent:
            return "incoherent"
        traj = self.trajectory(seq)
        if best == traj[-1]:
            return "target"
        if best == self.identity:
            return "original"
        stale = [j for j in range(1, len(traj) - 1) if traj[j] == best]
        return f"stale@{max(stale)}" if stale else "composition"

    # ---- state representations ----
    def rows_text(self, names):
        return "\n".join(f"Row {r + 1}: " + ", ".join(names[r * self.n:(r + 1) * self.n]) for r in range(self.n))

    def labelled_text(self, names, shuffle=False):
        """One line per cell, "<cell name>: <colour>"; shuffle=True uses a fixed random line order per grid."""
        lines = [f"{self.cell_name[q]}: {names[q]}" for q in range(self.n * self.n)]
        if shuffle:
            import random
            random.Random("lab-" + ",".join(names)).shuffle(lines)
        return "\n".join(lines)

    def ascii_grid(self, names):
        w = max(len(x) for x in names)
        line = "+" + "+".join("-" * (w + 2) for _ in range(self.n)) + "+"
        rows = ["| " + " | ".join(names[r * self.n + c].ljust(w) for c in range(self.n)) + " |" for r in range(self.n)]
        return "\n".join([line] + [x for row in rows for x in (row, line)])

    def render(self, rgbs, family="qwen2.5-vl", tokens_per_side=None, border_frac=0.12, bg=(200, 200, 200)):
        """Grid image. Cell edges sit exactly on visual-token edges."""
        tps = tokens_per_side or self.tokens_per_side
        assert tps % self.n == 0
        cell = TOKEN_PX[family] * (tps // self.n)
        img = Image.new("RGB", (cell * self.n, cell * self.n), bg)
        d, pad = ImageDraw.Draw(img), int(cell * border_frac)
        for q, rgb in enumerate(rgbs):
            r, c = divmod(q, self.n)
            d.rectangle([c * cell + pad, r * cell + pad, (c + 1) * cell - pad - 1, (r + 1) * cell - pad - 1], fill=rgb)
        return img

    def render_text_image(self, text, family="qwen2.5-vl", tokens_per_side=None, bg=(255, 255, 255)):
        size = TOKEN_PX[family] * (tokens_per_side or self.tokens_per_side)
        img = Image.new("RGB", (size, size), bg)
        d = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=max(14, size // 16))
        d.multiline_text((size // 20, size // 3), text, fill=(0, 0, 0), font=font, spacing=size // 30)
        return img

    def blank_image(self, family="qwen2.5-vl", bg=(200, 200, 200)):
        size = TOKEN_PX[family] * self.tokens_per_side
        return Image.new("RGB", (size, size), bg)

    def low_tokens_per_side(self):
        half = self.tokens_per_side // 2
        return half - half % self.n

    def make_input(self, condition, names, family="qwen2.5-vl", pad_to_tokens=None, count_tokens=None):
        """Returns (image or None, state_text or None)."""
        img_kind, txt_kind = CONDITIONS[condition]
        rgbs = [PALETTE.get(x, SPARE[1]) for x in names]
        make = {None: None,
                "grid": lambda: self.render(rgbs, family),
                "grid_low": lambda: self.render(rgbs, family, tokens_per_side=self.low_tokens_per_side()),
                "blank": lambda: self.blank_image(family),
                "rows_pixels": lambda: self.render_text_image(self.rows_text(names), family)}[img_kind]
        image = make() if make else None
        text = None
        if txt_kind in ("rows", "rows+pad"):
            text = self.rows_text(names)
        elif txt_kind == "ascii":
            text = self.ascii_grid(names)
        elif txt_kind in ("labelled", "labelled_shuffled"):
            text = self.labelled_text(names, shuffle=txt_kind == "labelled_shuffled")
        if txt_kind == "rows+pad":
            assert pad_to_tokens and count_tokens, "padding needs a target token count and a tokenizer counter"
            pads = []
            while count_tokens(text + "\n" + " ".join(pads)) < pad_to_tokens:
                pads.append(PAD_SENTENCE)
            text = text + ("\n" + " ".join(pads) if pads else "")
        return image, text

    # ---- prompts ----
    def _head(self, has_image, state_text):
        n = self.n
        if has_image and state_text is None:
            return [f"The image shows a {n}x{n} grid of colored tiles."]
        if has_image:
            return [f"The image shows a {n}x{n} grid of colored tiles. Here is the grid as text:", state_text]
        return [f"Here is a {n}x{n} grid of colored tiles:", state_text]

    @staticmethod
    def codebook_text(codebook, order):
        return "Color codes: " + ", ".join(f"{c} = {codebook[c]}" for c in order) + "."

    def _question(self, query_cell, codebook, code_order, after_ops):
        where = f"the tile in the {self.cell_name[query_cell]} cell"
        when = "After all the operations, w" if after_ops else "W"
        if codebook is None:
            return [f"{when}hat color is {where}? Answer with one word."]
        return [self.codebook_text(codebook, code_order),
                f"{when}hat is the code of the color of {where}? Answer with one letter."]

    def build_prompt(self, seq, query_cell, has_image, state_text, codebook=None, code_order=None):
        head = self._head(has_image, state_text)
        head.append("Apply the following operations to the grid, in order. "
                    "Each operation moves whole tiles; tiles keep their color.")
        steps = "\n".join(f"{i + 1}. {OP_TEXT[op]}" for i, op in enumerate(seq))
        return "\n".join(head + [steps] + self._question(query_cell, codebook, code_order, True))

    def readback_prompt(self, query_cell, has_image, state_text, codebook=None, code_order=None):
        return "\n".join(self._head(has_image, state_text) + self._question(query_cell, codebook, code_order, False))


def make_codebook(rng, colours=COLOURS):
    """Random colour -> code map and a random listing order (both per grid)."""
    codes = rng.sample(CODE_POOL, len(colours))
    order = list(colours)
    rng.shuffle(order)
    return dict(zip(colours, codes)), order


def readout_null(acc_text, r, c):
    """Predicted image accuracy if image and text differ only in readout reliability r
    (r = readback(image)/readback(text); c = accuracy after a misread). Excess loss =
    readout_null(...) - observed image accuracy."""
    return r * acc_text + (1 - r) * c
