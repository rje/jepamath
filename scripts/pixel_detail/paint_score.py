"""Test all exposure distributions on untouched focal-paint pairs, including blanks."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.train import Refiner, inputs


@torch.inference_mode()
def run(root, weights, parents, native):
    lock = read(Path("scripts/pixel_detail/lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    paint_lock = read(Path(__file__).with_name("paint-lock.json"))
    assert sha(root / "test-lock.json") == paint_lock["test"]
    sealed = read(root / "test-lock.json")
    paths = [
        f.parent / f"{sid}.npz"
        for f in sorted((root / "test").glob("cell-*/manifest.json"))
        for sid in read(f)
    ]
    assert len(paths) == 128 and {p.name: sha(p) for p in paths} == sealed
    draws = np.concatenate(
        [
            np.random.default_rng(297993 + c).integers(
                c * 32, (c + 1) * 32, (10000, 32)
            )
            for c in range(4)
        ],
        axis=1,
    )
    out = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, prior, "cpu")
        det = Detector().eval()
        p = parents / f"plain{s}-small.pt"
        assert sha(p) == lock[p.name]
        det.load_state_dict(
            torch.load(p, map_location="cpu", weights_only=True)["detector"]
        )
        heads = {}
        for mode in ("native", "high", "low", "mixed"):
            f = (
                native if mode == "native" else root / "results"
            ) / f"plain{s}-{mode}.pt"
            ck = torch.load(f, map_location="cpu", weights_only=True)
            assert ck["seed"] == s and ck["mode"] == mode and ck["lock"] == lock
            if mode != "native":
                assert ck["paint_lock"] == paint_lock
            h = Refiner().eval()
            h.load_state_dict(ck["refiner"])
            heads[mode] = h
        values = {k: [] for k in heads}
        for p in paths:
            with (
                np.load(p) as z,
                np.load(root / "fresh" / p.parent.name / p.name) as orig,
            ):
                frames = np.concatenate(
                    (z["images"].reshape(4, 128, 128, 3), orig["empty"][None])
                )
                base, img = inputs(view(frames, "gray"), z, enc, det, "cpu")
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                order = np.argsort(z["contrast"], axis=1)
                assert (np.diff(np.sort(z["contrast"], axis=1), axis=1) > 0).all()
                for mode, h in heads.items():
                    probs = h(base, img).sigmoid()[:, 0].numpy()
                    rec = {}
                    for i, size in enumerate(("large", "thin")):
                        for j, vis in enumerate(("low", "high")):
                            col = order[i, j]
                            truth = np.concatenate(
                                (orig["objects"][i, :-1], z["ref"][i, col : col + 1])
                            )
                            pred = masks((probs[2 * i + col] >= 0.5) & keep, True)
                            rec[f"{size}_{vis}_focal"] = match(pred, truth[-1:])
                            rec[f"{size}_{vis}_complete"] = int(
                                len(pred) == 6 and match(pred, truth) == 6
                            )
                    rec["blank"] = int(len(masks((probs[4] >= 0.5) & keep, True)) == 0)
                    values[mode].append(rec)
        results = {}
        for k in values["native"][0]:
            a = {
                mode: np.asarray([v[k] for v in recs]) for mode, recs in values.items()
            }
            results[k] = {mode: describe(y, draws) for mode, y in a.items()}
            for baseline in ("high", "low", "native"):
                results[k][f"mixed_minus_{baseline}"] = describe(
                    a["mixed"] - a[baseline], draws
                )
        g = results["thin_low_focal"]["mixed_minus_high"]
        retain = all(
            results[k]["mixed_minus_high"][1] > -0.05
            for k in (
                "large_low_complete",
                "large_high_complete",
                "thin_high_focal",
                "blank",
            )
        )
        absolute = all(
            results[k]["mixed"][1] > 0.75
            for k in ("thin_low_complete", "thin_high_complete")
        )
        out[s] = dict(
            metrics=results,
            primary=g[0] >= 0.10 and g[1] > 0,
            retention=retain,
            absolute=absolute,
        )
        print(s, results["thin_low_focal"], retain, absolute, flush=True)
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("root", "weights", "parents", "native"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
