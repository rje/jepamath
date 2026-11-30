"""Held-out relation and archived material-matched edit decisions for each fixed comparator."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cross_movie.evaluate import encode
from cross_movie.lesson import load_data, net_from
from inventory_static.model import read
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes


@torch.inference_mode()
def run(root, preflight=False):
    with np.load(root / "validation/trials.npz") as z:
        ids, ix = z["ids"], z["indices"]
    counts = np.array(
        [
            r["initial"]
            for f in sorted((root / "validation").glob("cell-*/manifest.json"))
            for r in read(f)["rows"]
        ]
    )
    assert (
        len(ids) == 256
        and ix.shape == (16384, 3)
        and np.all(counts[ix[:, 0]] == counts[ix[:, 1]])
    )
    r = np.random.default_rng(321117)
    held_draw = np.concatenate(
        [r.integers(i * 64, (i + 1) * 64, (10000, 64)) for i in range(4)], 1
    )
    r = np.random.default_rng(302761)
    draw = np.concatenate(
        [r.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), draw)
    out = {}
    for s in (0, 1):
        x, v, _, hv = load_data(root / "features/validation", s, "cpu")
        assert np.array_equal(ids, hv)
        ex, ev, _, ei = load_data(root.parent / "cross-movie/data/edit", s, "cpu")
        base = root.parent / "visible-reservoir/results" / f"plain{s}-side.pt"
        scores = {}
        held = {}
        modes = {}
        margins = {}
        for mode in ("frozen",) if preflight else ("frozen", "shuffled", "paired"):
            net = net_from(
                base if mode == "frozen" else root / "results" / f"{mode}-{s}.pt", "cpu"
            )
            e = encode(net, x, v).numpy()[:, 0]
            a, b, c = e[ix].transpose(1, 0, 2)
            m = ((a - c) ** 2).sum(1) - ((a - b) ** 2).sum(1)
            hit = (m > 0) + 0.5 * (m == 0)
            assert np.array_equal(ix[:, 0], np.repeat(np.arange(256), 64))
            held[mode] = hit.reshape(256, 64).mean(1)
            em = encode(net, ex, ev)
            margin = squared_margin(
                em[:, :6].reshape(128, 2, 3, 32),
                em[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
            ).numpy()
            if mode == "frozen":
                with np.load(
                    root.parent / "mask-completion/count-transfer" / f"seed-{s}.npz"
                ) as old:
                    assert np.array_equal(
                        ei.astype(str), old["ids"].astype(str)
                    ) and np.array_equal(np.sign(margin), np.sign(old["completion"]))
            scores[mode] = outcomes(margin)
            margins[mode] = margin
            modes[mode] = dict(
                held=describe(held[mode], held_draw),
                by_camera=held[mode].reshape(4, 64).mean(1).tolist(),
                by_quantity={
                    int(n): float(held[mode][counts == n].mean()) for n in (2, 3, 4, 5)
                },
                edits={
                    k: stat(scores[mode][k])
                    for k in ("both", "enlarged_five", "added_six", "order")
                },
            )
        out[s] = dict(methods=modes)
        if not preflight:
            delta = {
                k: {
                    m: stat(scores["paired"][m] - scores[k][m])
                    for m in ("both", "enlarged_five", "added_six")
                }
                for k in ("frozen", "shuffled")
            }
            gain = describe(held["paired"] - held["shuffled"], held_draw)
            passed = (
                modes["paired"]["held"][0] >= 0.75
                and gain[1] > 0
                and all(
                    e["both"][0] >= 0.05 and e["both"][1] > 0 for e in delta.values()
                )
                and all(
                    delta["frozen"][k][1] > -0.05
                    for k in ("added_six", "enlarged_five")
                )
            )
            out[s].update(effects=delta, lesson_gain=gain, passed=passed)
            np.savez_compressed(root / f"edit-choices-{s}.npz", ids=ei, **margins)
        print(
            s,
            [(k, v["held"][0], v["edits"]["both"][0]) for k, v in modes.items()],
            flush=True,
        )
    (root / ("preflight.json" if preflight else "summary.json")).write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--preflight", action="store_true")
    run(**vars(p.parse_args()))
