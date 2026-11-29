"""Frozen input/teacher cache for 81M payload fit and 73M paired rehearsal."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from context_future_train import ContextResidual
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, inputs
from parent_crosscheck import sha
from phase_routing import moving, restore
from payload_history import canonical_fill, masked_images, history_grids, patch_weights
from spatial_motion import stack


@torch.no_grad()
def cached_view(queries, hopper, box, ring, fill, models, anchor, early, rest):
    if not np.array_equal(canonical_fill(queries, ring), fill):
        raise ValueError("Canonical fill changed across views")
    clean = masked_images(queries, hopper, fill)
    data = dict(
        queries=clean,
        ring=ring,
        hopper=hopper,
        box=box,
        alternatives=np.empty((0, 4, 128, 128, 3), dtype=np.uint8),
    )
    cache, views = {}, {}
    keys = iter(("teacher", "pre", "still", "movie"))

    def windows(masked):
        late = masked[:, 7:27]
        cache["grids"] = history_grids(late)
        cache["moving"] = torch.from_numpy(moving(late, hopper))
        yield "pre", masked[:, np.arange(20) % 4]
        yield "still", np.repeat(late[:, -1:], 20, axis=1)
        yield "movie", late

    def collect(rep, bank):
        views[next(keys)] = rep
        return []

    scene(data, "", *models, False, windows=windows, compare_candidates=collect)
    # scene uses inference_mode. The small optimizer consumes these cached tensors.
    cache["grids"] = cache["grids"].clone()
    cache["moving"] = cache["moving"].clone()
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        x, g = inputs(views, anchor, "movie")
        device = views["teacher"].device
        x, g = x.to(device), g.to(device)
        flag = cache["moving"].to(device)
        base = (
            torch.where(flag[:, None, None], early(x, g), rest(x, g))
            if flag.any()
            else rest(x, g)
        )
    finally:
        torch.set_float32_matmul_precision(old)
    cache.update(
        base=base.cpu(),
        tokens=torch.from_numpy(np.flatnonzero(box).astype(np.int64)),
        target=views["teacher"].cpu(),
        weights=patch_weights(clean[:, -4:], box),
    )
    return cache, clean[:, -4:]


def read(path):
    return json.loads(Path(path).read_text())


def cache_all(data, refs, m, parent):
    for k, v in m["parents"][parent].items():
        if sha(refs / parent / k) != v:
            raise ValueError("Frozen parent file changed")
    *models, step = load_run(str(refs / parent), "weights_100000.pt", device="cuda")
    if step != 100000:
        raise ValueError("Wrong parent checkpoint")
    models = tuple(x.eval() for x in models)
    dim = read(refs / parent / "args.json")["dim"]
    anchor = restore(
        ContextResidual(dim), data / f"{parent}-anchor.pt", m["anchors"][parent]
    )
    early, rest = (
        restore(MotionForecast(dim, anchor), data / f"{parent}-{k}.pt", m[k][parent])
        for k in ("located", "rest")
    )
    args = models, anchor, early, rest
    fit, opened, screened = [], [], []
    inventory = {}
    for key in ("81", "73"):
        meta = read(data / f"manifest-{key}.json")
        rows = meta["rows" if key == "81" else "fit"]
        seeds = [r["seed"] for r in rows]
        if (
            len(set(seeds)) != len(rows)
            or len(rows) != 1024
            or any(s // 1000000 != int(key) for s in seeds)
            or [sum(r["cell"] == c for r in rows) for c in range(4)] != [256] * 4
        ):
            raise ValueError(f"Invalid {key} fit inventory")
        inactive = total = 0
        for i, r in enumerate(rows):
            relative = r["file"] if key == "81" else "fit/" + r["file"]
            p = data / key / relative
            if sha(p) != r["sha256"]:
                raise ValueError("Fit scene checksum")
            with np.load(p) as z:
                if key == "81":
                    if set(z.files) != {"queries", "box", "ring", "hopper", "fill_rgb"}:
                        raise ValueError("Unexpected payload fit keys")
                    q = z["queries"]
                    if q.shape != (2, 2, 32, 128, 128, 3):
                        raise ValueError("Wrong loaded/empty x site A/B roles")
                    cached, teacher = cached_view(
                        q.reshape(4, *q.shape[2:]),
                        z["hopper"],
                        z["box"],
                        z["ring"],
                        z["fill_rgb"],
                        *args,
                    )
                    hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in teacher]
                    if (
                        hashes
                        != np.array(r["clean_teacher_sha256"]).reshape(-1).tolist()
                    ):
                        raise ValueError("Masked teacher checksum")
                    # Compute one symmetric weight vector within each nominated path.
                    cached["path_weights"] = torch.stack(
                        [patch_weights(teacher[[s, s + 2]], z["box"]) for s in (0, 1)]
                    )
                    fit.append(cached)
                    batch = [cached]
                else:
                    batch, teachers = [], []
                    for pre, pending in (("open_", opened), ("hidden_", screened)):
                        q, ring = z[pre + "queries"], z[pre + "ring"]
                        cache, teacher = cached_view(
                            q,
                            z[pre + "hopper"],
                            z[pre + "box"],
                            ring,
                            canonical_fill(q, ring),
                            *args,
                        )
                        pending.append(cache)
                        batch.append(cache)
                        teachers.append(teacher)
                    if not np.array_equal(*teachers) or not torch.equal(
                        batch[0]["tokens"], batch[1]["tokens"]
                    ):
                        raise ValueError(
                            "Paired open/opaque teachers or patch geometry differ"
                        )
                for group in batch:
                    total += len(group["moving"])
                    inactive += int(group["moving"].sum())
            if (i + 1) % 32 == 0:
                print("features", i + 1 + (1024 if key == "73" else 0), flush=True)
        inventory[key] = dict(layouts=len(rows), queries=total, moving_rows=inactive)
    path_weights = (
        torch.nn.utils.rnn.pad_sequence(
            [a["path_weights"].T for a in fit], batch_first=True
        )
        .transpose(1, 2)
        .contiguous()
        .cuda()
    )
    sets = [stack(v, "cuda") for v in (fit, opened, screened)]
    sets[0]["path_weights"] = path_weights
    return dim, sets, inventory
