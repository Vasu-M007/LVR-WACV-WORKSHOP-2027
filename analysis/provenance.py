"""Independent ground truth for operation sequences, written without the task generators (amendments 30-32).

The state is a provenance table: source[(entity, feature)] = the ORIGINAL (entity, feature) entry the value now comes
from, or ("lit", value) for an explicitly stated value. Initially source[(e, f)] = (e, f).
  feature exchange (f, a, b): exchange source[(a, f)] and source[(b, f)]
  whole exchange (a, b):      exchange every feature's entry of a and b
  copy (dst, {f: src}):       for each listed f, source[(dst, f)] = source[(src, f)] read from a snapshot taken before
                              any write (so split copies are simultaneous); the source entity is never modified
  set (dst, f, value):        source[(dst, f)] = ("lit", value)
Operations compose in order; the final value of (e, f) dereferences source[(e, f)] against the initial state.
parse_ops() reads the operation sentences used by the P17/P19/P20 prompts (grid cells, boxes, CLEVR objects) with
regular expressions written from the sentence templates, not from the generator code."""
import re

GRID_CELLS = ["top-left", "top-middle", "top-right", "middle-left", "center", "middle-right",
              "bottom-left", "bottom-middle", "bottom-right"]
FEATURE_WORDS = {"color": "color", "colors": "color", "colour": "color", "shape": "shape", "shapes": "shape",
                 "kind": "kind", "material": "material", "materials": "material", "size": "size"}


def run(initial, ops, features):
    """initial: {entity: {feature: value}}; ops: list of tuples (see module doc). Returns (final values, provenance)."""
    src = {(e, f): (e, f) for e in initial for f in features}
    for op in ops:
        kind = op[0]
        if kind == "xf":
            _, f, a, b = op
            src[(a, f)], src[(b, f)] = src[(b, f)], src[(a, f)]
        elif kind == "xo":
            _, a, b = op
            for f in features:
                src[(a, f)], src[(b, f)] = src[(b, f)], src[(a, f)]
        elif kind == "copy":
            _, dst, fmap = op
            snap = dict(src)
            for f, s in fmap.items():
                src[(dst, f)] = snap[(s, f)]
        elif kind == "set":
            _, dst, f, v = op
            src[(dst, f)] = ("lit", v)
        elif kind == "none":
            pass
        else:
            raise ValueError(op)
    final = {e: {f: (src[(e, f)][1] if src[(e, f)][0] == "lit" else initial[src[(e, f)][0]][src[(e, f)][1]])
                 for f in features} for e in initial}
    return final, src


def _ent(name, entities):
    name = name.strip()
    assert name in entities, f"unknown entity {name!r}"
    return name


def parse_ops(text, entities, features=("color", "shape")):
    """Operation sentences -> op tuples. `entities`: the names the sentences use for cells/boxes/objects."""
    ops = []
    E = "|".join(sorted((re.escape(e) for e in entities), key=len, reverse=True))
    other = {"color": "shape", "shape": "color"}
    for line in [l for l in text.split("\n") if l.strip()]:
        s = re.sub(r"^\d+\.\s*", "", line.strip())
        m = re.fullmatch(rf"Swap the (?:tiles|objects) in the ({E}) and ({E}) (?:cells|boxes)\.", s)
        if m:
            ops.append(("xo", _ent(m[1], entities), _ent(m[2], entities)))
            continue
        m = re.fullmatch(rf"Swap the (\w+) of the (?:tiles|objects) in the ({E}) and ({E}) (?:cells|boxes); the (\w+) do not move\.", s)
        if m:
            f = FEATURE_WORDS[m[1]]
            assert FEATURE_WORDS[m[4]] != f
            ops.append(("xf", f, _ent(m[2], entities), _ent(m[3], entities)))
            continue
        m = re.fullmatch(rf"The (?:tile|object) in the ({E}) (?:cell|box) takes the (\w+) and the (\w+) of the (?:tile|object) in the ({E}) (?:cell|box)\.", s)
        if m:
            ops.append(("copy", _ent(m[1], entities), {FEATURE_WORDS[m[2]]: _ent(m[4], entities),
                                                       FEATURE_WORDS[m[3]]: _ent(m[4], entities)}))
            continue
        m = re.fullmatch(rf"The (?:tile|object) in the ({E}) (?:cell|box) takes the (\w+) of the (?:tile|object) in the ({E}) (?:cell|box); its (\w+) does not change\.", s)
        if m:
            assert FEATURE_WORDS[m[4]] == other.get(FEATURE_WORDS[m[2]], FEATURE_WORDS[m[4]])
            ops.append(("copy", _ent(m[1], entities), {FEATURE_WORDS[m[2]]: _ent(m[3], entities)}))
            continue
        m = re.fullmatch(rf"The (?:tile|object) in the ({E}) (?:cell|box) takes the (\w+) of the (?:tile|object) in the ({E}) (?:cell|box) and the (\w+) of the (?:tile|object) in the ({E}) (?:cell|box)\.", s)
        if m:
            ops.append(("copy", _ent(m[1], entities), {FEATURE_WORDS[m[2]]: _ent(m[3], entities),
                                                       FEATURE_WORDS[m[4]]: _ent(m[5], entities)}))
            continue
        m = re.fullmatch(rf"The (?:tile|object) in the ({E}) (?:cell|box) changes: its (\w+) is now (\w+) and its (\w+) is now (?:an? )?(\w+)\.", s)
        if m:
            ops.append(("set", _ent(m[1], entities), FEATURE_WORDS[m[2]], m[3]))
            ops.append(("set", _ent(m[1], entities), FEATURE_WORDS[m[4]], m[5]))
            continue
        # CLEVR objects named by number tags (P21)
        m = re.fullmatch(rf"Object ({E}) takes the color, the shape and the material of object ({E})\.", s)
        if m:
            ops.append(("copy", _ent(m[1], entities), {f: _ent(m[2], entities) for f in ("color", "shape", "material")}))
            continue
        m = re.fullmatch(rf"Object ({E}) takes the (\w+) of object ({E}); its (\w+) and (\w+) do not change\.", s)
        if m:
            assert {FEATURE_WORDS[m[2]], FEATURE_WORDS[m[4]], FEATURE_WORDS[m[5]]} == {"color", "shape", "material"}
            ops.append(("copy", _ent(m[1], entities), {FEATURE_WORDS[m[2]]: _ent(m[3], entities)}))
            continue
        m = re.fullmatch(rf"Object ({E}) takes the (\w+) of object ({E}) and the (\w+) of object ({E}); its (\w+) does not change\.", s)
        if m:
            ops.append(("copy", _ent(m[1], entities), {FEATURE_WORDS[m[2]]: _ent(m[3], entities),
                                                       FEATURE_WORDS[m[4]]: _ent(m[5], entities)}))
            continue
        # CLEVR objects, P23 (colour and shape only; no material clause)
        m = re.fullmatch(rf"Object ({E}) takes the color and the shape of object ({E})\.", s)
        if m:
            ops.append(("copy", _ent(m[1], entities), {"color": _ent(m[2], entities), "shape": _ent(m[2], entities)}))
            continue
        m = re.fullmatch(rf"Object ({E}) takes the (\w+) of object ({E}) and the (\w+) of object ({E})\.", s)
        if m:
            assert FEATURE_WORDS[m[2]] != FEATURE_WORDS[m[4]]
            ops.append(("copy", _ent(m[1], entities), {FEATURE_WORDS[m[2]]: _ent(m[3], entities),
                                                       FEATURE_WORDS[m[4]]: _ent(m[5], entities)}))
            continue
        m = re.fullmatch(rf"Objects ({E}) and ({E}) swap their (\w+); their (\w+) do not change\.", s)
        if m:
            assert FEATURE_WORDS[m[3]] != FEATURE_WORDS[m[4]]
            ops.append(("xf", FEATURE_WORDS[m[3]], _ent(m[1], entities), _ent(m[2], entities)))
            continue
        if re.fullmatch(rf"Objects ({E}) and ({E}) are compared; nothing changes\.", s):
            ops.append(("none",))
            continue
        if re.fullmatch(r"Compare objects .*; nothing changes\.", s):
            ops.append(("none",))
            continue
        if re.fullmatch(r"Compare the (?:tiles|objects) in .*; nothing changes\.", s):
            ops.append(("none",))
            continue
        raise ValueError(f"unparsed operation: {s!r}")
    return ops


def _selftest():
    feats = ("color", "shape")
    init = {"A": {"color": "red", "shape": "circle"}, "B": {"color": "blue", "shape": "square"},
            "C": {"color": "green", "shape": "star"}}
    fin = lambda ops: run(init, ops, feats)[0]
    assert fin([]) == init                                                               # identity
    assert fin([("xo", "A", "B"), ("xo", "A", "B")]) == init                             # inverse
    assert fin([("xf", "color", "A", "B"), ("xf", "color", "A", "B")]) == init
    f = fin([("copy", "A", {"color": "B"})])
    assert f["A"] == {"color": "blue", "shape": "circle"} and f["B"] == init["B"]        # copy, source unchanged
    f = fin([("xf", "color", "A", "B")])
    assert f["A"] == {"color": "blue", "shape": "circle"} and f["B"] == {"color": "red", "shape": "square"}  # isolation
    f = fin([("copy", "A", {"color": "B", "shape": "C"})])
    assert f["A"] == {"color": "blue", "shape": "star"}                                  # split copy
    f = fin([("xo", "A", "B"), ("xo", "A", "C")])                                         # order matters
    assert f["A"] == init["C"] and f["C"] == init["B"] and f["B"] == init["A"]
    f = fin([("xo", "A", "C"), ("xo", "A", "B")])
    assert f["A"] == init["B"] and f["B"] == init["C"] and f["C"] == init["A"]
    f = fin([("copy", "A", {"color": "B"}), ("copy", "B", {"color": "A"})])              # copy of a copy
    assert f["B"]["color"] == "blue" and f["A"]["color"] == "blue"
    f = fin([("copy", "A", {"color": "B"}), ("xf", "color", "B", "C")])                  # later change of the source
    assert f["A"]["color"] == "blue" and f["B"]["color"] == "green" and f["C"]["color"] == "blue"
    dup = {"A": {"color": "red", "shape": "circle"}, "B": {"color": "red", "shape": "square"}}
    assert run(dup, [("xf", "color", "A", "B")], feats)[1][("A", "color")] == ("B", "color")  # duplicate values
    f = fin([("set", "A", "color", "gray"), ("xf", "color", "A", "B")])
    assert f["B"]["color"] == "gray"
    ops = parse_ops("1. Swap the colors of the tiles in the top-left and center cells; the shapes do not move.\n"
                    "2. The tile in the center cell takes the shape of the tile in the bottom-right cell and the color "
                    "of the tile in the top-left cell.", GRID_CELLS)
    assert ops == [("xf", "color", "top-left", "center"), ("copy", "center", {"shape": "bottom-right", "color": "top-left"})]
    print("provenance self-test: all pass")


if __name__ == "__main__":
    _selftest()
