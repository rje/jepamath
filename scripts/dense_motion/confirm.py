"""Use the sealed reciprocal five/six panel only after both development and regression qualify."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from dense_motion.data import window
from dense_motion.evaluate import load, partition
from dense_motion.unit_transfer import direct_scores
from instance_discovery.detect import match
from inventory_static.model import read, sha
from learned_contributions.evaluate import draws
from metric_geometry.score import squared_margin
from motion_affinity.data import label_map
from motion_affinity.graph import group
from motion_affinity.terminal_confirm import FrozenModels
from motion_grouping.analyze import describe
from paired_emptying.confirm import prepare_images
from palette_transfer.components import masks
from pixel_detail.transfer_sets import scene_partitions
from quantity_material.analyze import outcomes
from set_comparison.train import region_features


def qualify(root):
    assert read(root / "summary.json")["confirm"]
    dest = root / "confirmation"
    dest.mkdir(exist_ok=True)
    files = (
        list((root / "results").glob("*.pt"))
        + list((root.parent / "grounded-fit/results").glob("linear1-supported-*.pt"))
        + list((root.parent / "motion-affinity/results").glob("visual-*.pt"))
    )
    assert len(files) == 8
    lock = {
        str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    path = dest / "frozen.json"
    if path.exists():
        assert read(path) == lock
    else:
        path.write_text(json.dumps(lock, indent=2) + "\n")
    return dest


@torch.inference_mode()
def score(root, s, primary="supp"):
    dest = qualify(root)
    audit = read(dest / "audit.json")
    assert audit["perimeter_matched_triplets"] == 256
    lock = read(dest / "lock.json")
    d = dest / "inputs"
    assert sha(d / "rows.json") == lock["rows.json"]
    rows = sorted(read(d / "rows.json"))
    assert len(rows) == 128 and len({r[3] for r in rows}) == 128
    assert all(356 <= r[3] // 1000000 <= 363 for r in rows)
    assert all(
        r[:2] == rows[j ^ 1][:2] and r[2] != rows[j ^ 1][2] for j, r in enumerate(rows)
    )
    m = FrozenModels(root.parent)
    net = load(root, s, primary)
    data = {}
    for _, _, _, sid in rows:
        p = d / f"{sid}.npz"
        assert sha(p) == lock[p.name]
        with np.load(p) as z:
            ims = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            keep = window(z)
            grid, old = scene_partitions(ims, z, m.nets[s], m.det[s])
            learned = [
                partition(v, keep)[0] for v in net(torch.from_numpy(ims)).numpy()
            ]
            base = [
                group(im, label_map(reg), {"visual": m.gates[s]["visual"]})["visual"]
                for im, reg in zip(ims, old, strict=True)
            ]
            truth = [
                masks(y, False)
                for y in (
                    (np.abs(ims.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                )
            ]
            for arm, ms in (("old", base), ("new", learned)):
                v = region_features(grid, ms)
                x = pad_sequence(v, batch_first=True)
                valid = (
                    torch.arange(x.shape[1])
                    < torch.tensor([len(y) for y in v])[:, None]
                )
                data.setdefault(arm, []).append(
                    m.heads[s](x, valid)[:, 0].double().numpy()
                )
                data.setdefault(arm + "_complete", []).append(
                    [
                        int(len(q) == len(t) and match(q, t) == len(t))
                        for q, t in zip(ms, truth, strict=True)
                    ]
                )
    rd = draws(4, 16, 356001)

    def stat(x):
        return describe(x.reshape(64, -1).mean(1), rd)

    np.savez_compressed(dest / f"raw-{s}.npz", ids=[r[3] for r in rows], **data)
    rates = {}
    out = {}
    keys = ("both", "enlarged_five", "added_six")
    for arm in ("old", "new"):
        v = torch.from_numpy(np.asarray(data[arm]))
        margin = squared_margin(
            v[:, :6].reshape(128, 2, 3, 1),
            v[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 1),
        ).numpy()
        r = rates[arm] = outcomes(margin)
        r["complete"] = np.array(data[arm + "_complete"])
        out[arm] = {k: stat(r[k]) for k in (*keys, "complete")}
    eff = out["gain"] = {
        k: stat(rates["new"][k] - rates["old"][k]) for k in (*keys, "complete")
    }
    out["relative"] = (
        eff["both"][0] >= 0.05
        and eff["both"][1] > 0
        and eff["complete"][1] > 0
        and min(eff[k][1] for k in keys[1:]) > -0.05
    )
    by = [{k: stat(rates["new"][k][:, j]) for k in keys} for j in (0, 1)]
    unit = read(root.parent / "terminal-confirm/screen.json")["units"][str(s)]
    out["direct_units"] = {
        arm: direct_scores(np.array(data[arm])[:, :6].reshape(-1, 3) / unit, stat)
        for arm in ("old", "new")
    }
    out["constructions"] = by
    out["absolute"] = all(q[1] > 0.75 for b in by for q in b.values())
    (dest / f"score-{s}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=(0, 1))
    p.add_argument("--thin", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        if read(a.root / "summary.json")["confirm"]:
            prepare_images(qualify(a.root), 356)
        else:
            print("Development screen failed; independent panel stays sealed.")
    else:
        score(a.root, a.seed, "thin" if a.thin else "supp")
