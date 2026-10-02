"""Item generation. Paired design: the same grids, nets, histories and codebooks in every
condition and answer mode, so conditions differ only in how the state is supplied."""
import hashlib
import json
import random

from gridcore import COLOURS, CONDITIONS, REAL_OPS, GridSpace, make_codebook

SPACES = {3: GridSpace(3), 2: GridSpace(2)}
S = SPACES[3]


def grid_colours(grid_id, n=3):
    """n=3: a permutation of all 9 colours; n=2: 4 distinct colours sampled from the 9."""
    rng = random.Random(f"grid-{grid_id}" if n == 3 else f"grid{n}-{grid_id}")
    names = COLOURS[:]
    rng.shuffle(names)
    return names[:n * n]


def item_id(d):
    key = {k: d[k] for k in ("kind", "grid", "net", "family", "query", "condition", "mode")}
    if d.get("n", 3) != 3:
        key["n"] = d["n"]
    key = json.dumps(key, sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()[:16]


def make_items(grids, conditions, modes, families, nets=REAL_OPS, queries=None, readback=True, n=3):
    S = SPACES[n]
    queries = queries or S.outer
    out = []
    for g in grids:
        names = grid_colours(g, n)
        codebook, order = make_codebook(random.Random(f"code-{g}"), colours=sorted(names, key=COLOURS.index))
        base = dict(grid=g, n=n, colours=names, codebook=codebook, code_order=order)
        if readback:
            for q in range(n * n):
                for c in conditions:
                    for m in modes:
                        d = dict(base, kind="readback", net=None, family="readback", ops=[], u=0, query=q,
                                 target=names[q], fixed=False, condition=c, mode=m)
                        out.append(dict(d, id=item_id(d)))
        for net in nets:
            fam = S.history_family(net, random.Random(f"fam-{g}-{net}"))
            elem = S.net[net]
            fixed = set(S.fixed_outer_cells(elem))
            for f in families:
                ops = fam[f]
                for q in queries:
                    for c in conditions:
                        for m in modes:
                            d = dict(base, kind="task", net=net, family=f, ops=ops, u=S.n_updates(ops), query=q,
                                     target=names[elem[q]], fixed=q in fixed, condition=c, mode=m)
                            out.append(dict(d, id=item_id(d)))
    return out


def prompt_for(item, family="qwen2.5-vl", count_tokens=None, pad_to_tokens=None):
    """(PIL image or None, prompt text) for an item. family sets the pixels per visual token."""
    S = SPACES[item.get("n", 3)]
    image, state_text = S.make_input(item["condition"], item["colours"], family=family, pad_to_tokens=pad_to_tokens,
                                     count_tokens=count_tokens)
    cb = (item["codebook"], item["code_order"]) if item["mode"] == "code" else (None, None)
    if item["kind"] == "readback":
        text = S.readback_prompt(item["query"], image is not None, state_text, *cb)
    else:
        text = S.build_prompt(item["ops"], item["query"], image is not None, state_text, *cb)
    return image, text


assert set(CONDITIONS) >= {"A_img_grid", "B_txt_rows", "D_blank_txt"}
