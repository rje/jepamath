"""Separate background and other partition errors, then restore the same frozen comparators."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_movie.evaluate import encode
from cross_movie.lesson import load_data, net_from
from inventory_static.model import read
from learned_contributions.evaluate import draws, measure
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


def rows(root, split):
    return [row for c in range(4) for row in read(root / split / f"{c}.json")]


def supported(v, lists):
    keep = torch.zeros_like(v)
    assert len(lists) == len(v)
    for i, images in enumerate(lists):
        assert len(images) == v.shape[1]
        for j, flags in enumerate(images):
            assert v[i, j].sum() == len(flags)
            keep[i, j, : len(flags)] = torch.tensor(flags, dtype=torch.bool)
    return keep


def profile(data):
    counts = {}
    for row in data:
        ov = np.asarray(row["overlap"])
        pa = np.asarray(row["proposal_areas"])
        ea = np.asarray(row["event_areas"])
        k = ov.sum(1) > 0
        hits_per_event = (ov > 0).sum(0)
        events_per_proposal = (ov > 0).sum(1)
        iou = ov / np.maximum(1, pa[:, None] + ea[None, :] - ov)
        fields = dict(
            over=len(pa) > len(ea),
            under=len(pa) < len(ea),
            background=(~k).any(),
            total_supported_count_exact=k.sum() == len(ea),
            missed=(hits_per_event == 0).any(),
            repeated=(hits_per_event > 1).any(),
            merged=(events_per_proposal > 1).any(),
            partial=((iou.max(1) < 0.5) & k).any(),
        )
        for key, val in fields.items():
            counts[key] = counts.get(key, 0) + int(val)
    return dict(layouts=len(data), **counts)


@torch.inference_mode()
def run(root):
    home = root.parent
    fit, held, ed = [rows(root, k) for k in ("fit", "validation", "edit")]
    result = dict(fit=profile(fit), validation=profile(held), systems={})
    edraw, hdraw = draws(4, 16, 302761), draws(4, 64, 321117)
    with np.load(home / "paired-emptying/validation/trials.npz") as z:
        ix, hids = z["indices"], z["ids"]
    assert np.array_equal(hids, [r["seed"] for r in held])
    flags = [[(np.array(r["overlap"]).sum(1) > 0).tolist()] for r in held]
    for s in (0, 1):
        x, v, _, hi = load_data(home / "paired-common/validation", s, "cpu")
        ex, ev, _, ei = load_data(home / "paired-common/edit", s, "cpu")
        assert np.array_equal(hi, hids) and np.array_equal(ei, [r["seed"] for r in ed])
        net = net_from(home / "paired-starts/results" / f"warm-paired-{s}.pt", "cpu")
        systems = result["systems"][s] = {}
        keep = supported(v, flags)
        ekeep = supported(ev, [r["support"] for r in ed])
        result["archive"] = dict(
            images=int(ev.shape[0] * ev.shape[1]),
            backgrounds=int((ev & ~ekeep).sum()),
            images_with_background=int((ev & ~ekeep).any(-1).sum()),
        )
        for kind in ("tally", "warm"):
            margins = {}
            held_values = {}
            for name, hmask, emask in [("raw", v, ev), ("supported", keep, ekeep)]:
                he, e = (
                    (
                        hmask.sum(-1)[..., None].double(),
                        emask.sum(-1)[..., None].double(),
                    )
                    if kind == "tally"
                    else (encode(net, x, hmask), encode(net, ex, emask))
                )
                m, rates = measure(he, e, ix, edraw, hdraw)
                if kind == "warm" and name == "raw":
                    with np.load(home / "paired-starts/choices.npz") as z:
                        assert np.array_equal(
                            np.sign(m), np.sign(z[f"{s}_warm_paired"])
                        )
                a, b, c = he[:, 0][ix].unbind(1)
                d = (a - c).square().sum(-1) - (a - b).square().sum(-1)
                held_values[name] = (
                    ((d > 0).float() + 0.5 * (d == 0)).reshape(256, 64).mean(1).numpy()
                )
                margins[name] = outcomes(m)
                systems[kind + "_" + name] = rates
            effect = {
                k: describe(
                    (margins["supported"][k] - margins["raw"][k])
                    .reshape(64, -1)
                    .mean(1),
                    edraw,
                )
                for k in ("both", "enlarged_five", "added_six")
            }
            effect["held"] = describe(
                held_values["supported"] - held_values["raw"], hdraw
            )
            systems[kind + "_effect"] = effect
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for s, d in result["systems"].items():
        print(
            s,
            [(k, round(v["held"][0], 4), round(v["both"][0], 4)) for k, v in d.items()],
        )
    print({k: v for k, v in result.items() if k != "systems"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
