"""Independent nested-stock test for the qualified motion-plus-resizing readout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.invariance_eval import ARMS
from dense_motion.invariance_pack import hidden
from dense_motion.profile_transfer import matched
from dense_motion.stock_range import layout
from inventory_static.model import read, sha
from inventory_static.render import Reject
from learned_contributions.evaluate import draws
from motion_affinity.score import collect
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe


def lock(root):
    home = root.parent
    assert read(root / "summary.json")["qualify"]
    files = [
        root / "results/directions.npz",
        root / "fit-lock.json",
        home / "motion-units/units.json",
    ]
    files += [home / "thin-motion/results" / f"thin-{s}.pt" for s in (0, 1)]
    files += [
        home / "grounded-fit/results" / f"linear1-supported-{s}.pt" for s in (0, 1)
    ]
    files += [
        home / "conservation-confirm/trace-input" / f"plain{s}-patch.pt" for s in (0, 1)
    ]
    frozen = {str(p.resolve()): sha(p) for p in files}
    dest = root / "held-lock.json"
    if dest.exists():
        assert read(dest) == frozen
    else:
        dest.write_text(json.dumps(frozen, indent=2) + "\n")


@torch.inference_mode()
def cache(root, c):
    home = root.parent
    assert all(sha(Path(p)) == v for p, v in read(root / "held-lock.json").items())
    frozen = FrozenModels(home)
    nets = [load(home / "thin-motion", s, "thin") for s in (0, 1)]
    with np.load(root / "results/directions.npz") as z:
        w = {k: v for k, v in z.items()}
    folder = root / "held" / f"cell-{c}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rejected = Counter()
    data = {}
    for rank in range(32):
        shape = ("box", "cylinder")[rank % 2]
        for attempt in range(300):
            sid = 377_000_000 + c * 200_000 + rank * 1000 + attempt
            try:
                cases = [
                    layout(sid, c, shape, **{p: True}) for p in ("orange", "green")
                ]
            except Reject as e:
                rejected[str(e)] += 1
                continue
            break
        else:
            raise RuntimeError((c, rank, rejected))
        rows.append(dict(seed=sid, shape=shape))
        assert np.array_equal(cases[0]["ims"][0], cases[1]["ims"][0])
        assert not np.array_equal(cases[0]["ims"][-1], cases[1]["ims"][-1])
        for p, z in zip(("orange", "green"), cases, strict=True):
            np.savez_compressed(folder / f"{sid}-{p}.npz", **z)
            ims = z["ims"]
            truth = [z["masks"][:n] for n in range(10)]
            for s, h in enumerate(nets):
                pred = [
                    partition(logits, window(z))[0]
                    for logits in h(torch.from_numpy(ims)).numpy()
                ]
                hit = [
                    len(a) == len(b) and (not len(b) or matched(a, b).all())
                    for a, b in zip(pred, truth, strict=True)
                ]
                data.setdefault(f"{s}_{p}_complete", []).append(hit)
                for k, ms in (("found", pred), ("verified", truth)):
                    vec = np.stack(
                        [v.sum(0) for v in hidden(ims, z, s, frozen, regions=ms)]
                    )
                    for arm in ARMS:
                        data.setdefault(f"{s}_{p}_{arm}_{k}", []).append(
                            vec @ w[f"{arm}{s}"]
                        )
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=dict(rejected))) + "\n"
    )
    np.savez_compressed(root / f"held-{c}.npz", **data)


def summary(root):
    data = collect(root, "held")
    rd = draws(4, 32, 377119)
    ids = [
        r["seed"]
        for c in range(4)
        for r in read(root / "held" / f"cell-{c}/manifest.json")["rows"]
    ]
    assert len(ids) == len(set(ids)) == 128 and all(i // 1_000_000 == 377 for i in ids)
    out = {}
    gates = {}
    for s in (0, 1):
        for p in ("orange", "green"):
            key = f"{s}_{p}"
            cell = out[key] = {}
            cell["complete"] = [describe(y, rd) for y in data[key + "_complete"].T]
            gates[key + "_complete"] = all(z[1] > 0.90 for z in cell["complete"][-3:])
            for arm in ARMS:
                for mode in ("found", "verified"):
                    vals = data[f"{key}_{arm}_{mode}"]
                    stats = cell[arm + "_" + mode] = {}
                    for name, arr in (
                        ("accuracy", abs(vals - np.arange(10)) < 0.5),
                        ("increment", abs(np.diff(vals) - 1) < 0.5),
                        ("bias", vals - np.arange(10)),
                    ):
                        stats[name] = [describe(y, rd) for y in arr.T]
                    if arm == "resize" and mode == "found":
                        for name in ("accuracy", "increment"):
                            gates[f"{key}_{name}"] = all(
                                z[1] > 0.90 for z in stats[name][-3:]
                            )
            for a in ("prior", "move"):
                dif = (abs(data[key + "_resize_found"] - np.arange(10)) < 0.5).astype(
                    float
                ) - (abs(data[f"{key}_{a}_found"] - np.arange(10)) < 0.5)
                cell["gain_" + a] = [describe(y, rd) for y in dif.T]
    (root / "confirmation.json").write_text(
        json.dumps(
            dict(systems=out, gates=gates, qualify=all(gates.values())), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--lock", action="store_true")
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.lock:
        lock(a.root)
    elif a.cell is None:
        summary(a.root)
    else:
        cache(a.root, a.cell)
