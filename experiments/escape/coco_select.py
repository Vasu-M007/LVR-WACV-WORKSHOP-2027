"""Select COCO photos for the swap task: exactly two large objects (>= 3% of the image) of different categories,
each category present once in the photo (any size), no person / dining table among them, boxes clearly separated
left-right (centres >= 0.2 W apart, the right box starts right of the left box's centre).
Usage: python experiments/escape/coco_select.py --split train --shards 4 --out experiments/escape/coco_candidates_train.json"""
import argparse, collections, json
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from experiments.escape.coco_items import COCO

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="train")
ap.add_argument("--shards", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()
info = HfApi().dataset_info("detection-datasets/coco", files_metadata=True)
files = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith(f"data/{a.split}-"))[:a.shards]
keep2 = []
for f in files:
    t = pq.read_table(hf_hub_download("detection-datasets/coco", f, repo_type="dataset"), columns=["image_id", "width", "height", "objects"])
    for r in t.to_pylist():
        W, H = r["width"], r["height"]; o = r["objects"]
        cats = o["category"]; cnt = collections.Counter(cats)
        big = [i for i, ar in enumerate(o["area"]) if ar / (W * H) >= 0.03]
        if len(big) != 2: continue
        bigc = [cats[i] for i in big]
        if len(set(bigc)) != 2 or any(cnt[c] != 1 for c in bigc): continue
        if any(COCO[c] in ("person", "dining table") for c in bigc): continue
        boxes = sorted([(o["bbox"][i][0], o["bbox"][i][2]) for i in big])
        cx = [(b[0] + b[1]) / 2 for b in boxes]
        if not (cx[1] - cx[0] >= 0.2 * W and boxes[1][0] >= cx[0]): continue
        keep2.append(dict(image_id=r["image_id"], W=W, H=H, shard=f,
                          objs=[dict(cat=COCO[cats[i]], bbox=o["bbox"][i], frac=round(o["area"][i] / (W * H), 3))
                                for i in sorted(big, key=lambda i: o["bbox"][i][0])]))
json.dump(dict(two=keep2), open(a.out, "w"))
print(len(keep2), "photos;", collections.Counter(x["cat"] for r in keep2 for x in r["objs"]).most_common(10))
