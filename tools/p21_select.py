"""P21 (CLEVR forward-update transfer): frozen scene selection, written before any model output on CLEVR.

Input: the official CLEVR v1.0 validation scene file (CC BY 4.0). Rule:
  1. order the 15,000 validation scenes by sha256("p21scene-<image_index>");
  2. an object is labellable if its pixel centre is >= 60 px from every other object's centre and its tag (drawn above
     it at 2x scale: centre (2x, 2y - r - 22) with apparent radius r = (900 if large else 480) / depth) lies at least
     25 px outside every other object's disk (radius r, 2x scale); only labellable objects carry a tag (revised during
     engineering, after a visual audit and before any model output: tags of crowded objects fell on neighbours);
  3. a scene is usable if, among its labellable objects, some ordered triple (A, B, C) has three different colours,
     three different shapes and A's material different from B's; the first such triple in the order of
     sha256("p21triple-<image_index>-<i>-<j>-<k>") is used (A takes from B and C);
  4. the first 30 usable scenes are development scenes, the next 120 confirmation scenes, the next 120 a reserve
     (used only to replace scenes whose image cannot be fetched, in order).
Every labellable object of a selected scene gets a number tag 1..m (order: sha256("p21label-<image_index>-<index>")).
Usage: python3 -I tools/p21_select.py <CLEVR_val_scenes.json> <out.json>"""
import hashlib
import itertools
import json
import math
import sys

H = lambda s: hashlib.sha256(s.encode()).hexdigest()
scenes = json.load(open(sys.argv[1]))["scenes"]
scenes.sort(key=lambda s: H(f"p21scene-{s['image_index']}"))
out = []
for s in scenes:
    O = s["objects"]
    rad = [(900 if o["size"] == "large" else 480) / o["pixel_coords"][2] for o in O]
    tagpos = [(min(max(2 * o["pixel_coords"][0], 22), 938), max(2 * o["pixel_coords"][1] - rad[i] - 22, 20))
              for i, o in enumerate(O)]
    lab = [i for i, o in enumerate(O)
           if all(math.dist(o["pixel_coords"][:2], p["pixel_coords"][:2]) >= 60 for j, p in enumerate(O) if j != i)
           and all(math.dist(tagpos[i], (2 * p["pixel_coords"][0], 2 * p["pixel_coords"][1])) >= rad[j] + 25
                   for j, p in enumerate(O) if j != i)]
    trips = [(i, j, k) for i, j, k in itertools.permutations(lab, 3)
             if len({O[i]["color"], O[j]["color"], O[k]["color"]}) == 3
             and len({O[i]["shape"], O[j]["shape"], O[k]["shape"]}) == 3 and O[i]["material"] != O[j]["material"]]
    if not trips:
        continue
    a, b, c = min(trips, key=lambda t: H(f"p21triple-{s['image_index']}-{t[0]}-{t[1]}-{t[2]}"))
    order = sorted(lab, key=lambda i: H(f"p21label-{s['image_index']}-{i}"))
    labels = {i: n + 1 for n, i in enumerate(order)}
    out.append(dict(image_index=s["image_index"], image_filename=s["image_filename"], objects=O, A=a, B=b, C=c,
                    labels=labels, tagpos={i: tagpos[i] for i in lab}, split="dev" if len(out) < 30 else "conf" if len(out) < 150 else "reserve"))
    if len(out) == 270:
        break
json.dump(out, open(sys.argv[2], "w"))
print(len(out), "scenes:", {k: sum(x["split"] == k for x in out) for k in ("dev", "conf", "reserve")})
