"""Estimate within-bank jitter dispersion in the same whole-box target feature space."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from paired_future_train import atomic_json
from parent_crosscheck import sha

STAMP = "fbf114f26e105931bc2aa39b707ec9a4e722f591c8f68327143eef2fb42ec393"


def statistics(visible, bank):
    n = len(visible)
    groups = bank.reshape(n, 4, *bank.shape[1:])
    d = (groups[:, :, None] - groups[:, None, :]).abs().mean((-1, -2))
    mask = ~torch.eye(4, dtype=torch.bool, device=d.device)
    if not torch.all(d.diagonal(dim1=1, dim2=2) == 0):
        raise ValueError("nonzero self distance")
    dispersion = d[:, mask].mean(1)
    visible_dist = (
        (visible[:, None] - bank[None]).abs().mean((-1, -2)).reshape(n, n, 4).mean(2)
    )
    return dict(
        dispersion=dispersion.cpu().tolist(),
        pairs=d[:, mask].cpu().tolist(),
        visible=visible_dist.cpu().tolist(),
    )


def run(data, refs, out):
    m = json.loads((data / "manifest.json").read_text())
    if sha(data / "manifest.json") != STAMP:
        raise ValueError("panel changed")
    rows = [r for r in m["rows"] if r["set"] != "fit"]
    if [sum(r["set"] == k for r in rows) for k in ("test", "ordinary")] != [
        96,
        96,
    ] or len({r["seed"] for r in rows}) != 192:
        raise ValueError("split")
    for i in (0, 1):
        p = f"plain{i}"
        root = refs / p
        for name, v in m["parents"][p].items():
            if sha(root / name) != v:
                raise ValueError("parent hash")
        e, t, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("parent step")
        models = tuple(model.eval() for model in (e, t, pred))
        for b in range(0, 192, 16):
            part = rows[b : b + 16]
            dest = out / f"{p}-{b:03}.json"
            if dest.exists():
                block = json.loads(dest.read_text())
                if block["stamp"] != STAMP or [x["seed"] for x in block["rows"]] != [
                    x["seed"] for x in part
                ]:
                    raise ValueError("resume mismatch")
            else:
                result = []
                for row in part:
                    src = data / row["file"]
                    if sha(src) != row["sha256"]:
                        raise ValueError("scene hash")
                    record = dict(seed=row["seed"], split=row["set"])
                    with np.load(src) as z:
                        for l in ("lit", "unshadowed"):
                            record[l] = scene(
                                z,
                                l + "_",
                                *models,
                                False,
                                windows=lambda _: (),
                                compare_candidates=statistics,
                            )["visible"]
                    result.append(record)
                atomic_json(dest, dict(stamp=STAMP, rows=result))
            print("scenes_done", i * 192 + b + len(part), flush=True)
    atomic_json(out / "complete.json", dict(stamp=STAMP, rows=192))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "refs", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.data, a.refs, a.out)
