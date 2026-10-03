"""Resumable behavioural runner. Writes results/<model>/<exp>/results.jsonl (one line per item)
and appends a compute-log entry to explog.jsonl.

Example (E0):
  python experiments/d4_feasibility/run_d4.py --exp E0 --grids 0-19 --conditions A_img_grid B_txt_rows D_blank_txt \
      --modes colour code --families minimal noop3 noncancel3 noop5 noncancel5
"""
import argparse
import json
import os
import time

import torch

from gridsim.harness import Scorer
from gridsim.items import make_items

META = ("id", "kind", "grid", "n", "net", "family", "ops", "u", "query", "target", "fixed", "condition", "mode")


def parse_range(s):
    a, b = s.split("-")
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--grids", default="0-19")
    ap.add_argument("--conditions", nargs="+", default=["A_img_grid", "B_txt_rows", "D_blank_txt"])
    ap.add_argument("--modes", nargs="+", default=["colour", "code"])
    ap.add_argument("--families", nargs="+", default=["minimal", "noop3", "noncancel3", "noop5", "noncancel5"])
    ap.add_argument("--no-readback", action="store_true")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n", type=int, default=3, help="grid side (3 or 2)")
    ap.add_argument("--nets", nargs="+", default=["R90", "R270", "R180", "FLR", "FTB"])
    ap.add_argument("--prefix", default=None, help='assistant-turn prefill, e.g. "Answer:"')
    ap.add_argument("--hidden", action="store_true", help="save answer-position hidden states (all layers)")
    a = ap.parse_args()

    out_dir = f"results/{a.model}/{a.exp}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/results.jsonl"
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(l)["id"] for l in f}
    items = make_items(parse_range(a.grids), a.conditions, a.modes, a.families, nets=a.nets,
                       readback=not a.no_readback, n=a.n)
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} items, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    # batches are homogeneous in condition (all-image or all-text) and sorted by prompt length
    todo.sort(key=lambda it: (it["condition"], it["mode"], len(it["ops"]), it["grid"]))
    batches, cur = [], []
    for it in todo:
        if cur and (it["condition"] != cur[0]["condition"] or len(cur) == a.bs):
            batches.append(cur)
            cur = []
        cur.append(it)
    batches.append(cur)

    sc = Scorer(a.model, answer_prefix=a.prefix)
    t0, n = time.time(), 0
    torch.cuda.reset_peak_memory_stats()
    with open(path, "a") as f:
        for bi, batch in enumerate(batches):
            res, hid = sc.score(batch, keep_hidden=a.hidden)
            if a.hidden:
                torch.save({"ids": [it["id"] for it in batch], "h": hid}, f"{out_dir}/hidden_{batch[0]['id']}.pt")
            for it, r in zip(batch, res):
                f.write(json.dumps({**{k: it[k] for k in META}, **r}) + "\n")
            f.flush()
            n += len(batch)
            if bi % 20 == 0:
                el = time.time() - t0
                print(f"[{bi + 1}/{len(batches)}] {n} items, {n / el:.1f}/s, eta {(len(todo) - n) / (n / el) / 60:.1f} min",
                      flush=True)
    el = time.time() - t0
    log = dict(exp=a.exp, model=a.model, gpu=torch.cuda.get_device_name(), passes=n, runtime_s=round(el),
               throughput=round(n / el, 1), vram_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1),
               precision="bf16", batch_size=a.bs, args=vars(a), finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    with open("explog.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    print("DONE", log, flush=True)


if __name__ == "__main__":
    main()
