"""Independently score object-weighted and ordinary refiners on a sealed six-piece panel."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.train import Refiner, inputs
from small_piece.grid_phase import score_map


@torch.inference_mode()
def run(root, weights, parents):
    lock = read(Path("scripts/pixel_detail/lock.json"))
    test = read(Path("scripts/pixel_detail/object-test-lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    paths = [
        f.parent / f"{r['seed']}.npz"
        for f in sorted((root / "heldout-six").glob("cell-*/manifest.json"))
        for r in read(f)["rows"]
    ]
    assert {p.name: sha(p) for p in paths} == test and len(paths) == 128
    draws = np.concatenate(
        [
            np.random.default_rng(293949 + c).integers(
                c * 32, (c + 1) * 32, (10000, 32)
            )
            for c in range(4)
        ],
        axis=1,
    )
    out = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, prior, "cpu")
        obj = parents / f"plain{s}-small.pt"
        assert sha(obj) == lock[obj.name]
        det = Detector().eval()
        det.load_state_dict(
            torch.load(obj, map_location="cpu", weights_only=True)["detector"]
        )
        nets = {}
        for mode in ("native", "object"):
            ck = torch.load(
                root / "results" / f"plain{s}-{mode}.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert ck["seed"] == s and ck["mode"] == mode and ck["lock"] == lock
            net = Refiner().eval()
            net.load_state_dict(ck["refiner"])
            nets[mode] = net
        metrics = {m: [] for m in nets}
        for path in paths:
            with np.load(path) as z:
                frames = np.concatenate((z["images"], z["empty"][None]))
                base, img = inputs(view(frames, "gray"), z, enc, det, "cpu")
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for key, head in nets.items():
                    prob = head(base, img).sigmoid()[:, 0].numpy()
                    values = [
                        v
                        for p, t in zip(prob[:2], z["objects"], strict=True)
                        for v in score_map(p, keep, t)
                    ]
                    metrics[key].append(
                        [*values, int(len(masks((prob[2] >= 0.5) & keep, True)) == 0)]
                    )
        a, b = [np.asarray(metrics[k]) for k in ("native", "object")]
        results = {
            k: dict(
                native=describe(a[:, j], draws),
                object=describe(b[:, j], draws),
                change=describe(b[:, j] - a[:, j], draws),
            )
            for j, k in enumerate(
                (
                    "large_focal",
                    "large_complete",
                    "large_tally",
                    "thin_focal",
                    "thin_complete",
                    "thin_tally",
                    "blank",
                )
            )
        }
        g = results["thin_focal"]["change"]
        out[s] = dict(
            metrics=results,
            primary=g[0] >= 0.10 and g[1] > 0,
            retention=all(
                results[k]["change"][1] > -0.05
                for k in ("large_focal", "large_complete", "blank")
            ),
            absolute=all(
                results[k]["object"][1] > 0.75 for k in ("thin_focal", "thin_complete")
            ),
        )
        np.savez_compressed(
            root / f"independent-{s}.npz", ids=[p.stem for p in paths], **metrics
        )
        print(
            s,
            results["thin_focal"],
            {k: v for k, v in out[s].items() if k != "metrics"},
            flush=True,
        )
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("root", "weights", "parents"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
