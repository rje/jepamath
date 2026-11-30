"""Evaluate frozen refiners on new shape and palette layouts with independent removal masks."""

import argparse
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_static.model import read, sha
from palette_transfer.components import masks
from pixel_detail.train import Refiner, inputs, detail_channel


@torch.inference_mode()
def run(root, weights, parents, refiners, seed):
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    lock = read(Path("scripts/pixel_detail/lock.json"))
    enc = patch_encoder(weights, seed, prior, "cpu")
    det = Detector().eval()
    f = parents / f"plain{seed}-small.pt"
    assert sha(f) == lock[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    heads = {}
    for arm in ("native", "coarse"):
        f = refiners / f"plain{seed}-{arm}.pt"
        ck = torch.load(f, map_location="cpu", weights_only=True)
        assert ck["lock"] == lock and ck["mode"] == arm and ck["seed"] == seed
        h = Refiner().eval()
        h.load_state_dict(ck["refiner"])
        heads[arm] = h
    for shape in ("box", "cylinder"):
        results = {key: [] for key in ("parent", "coarse", "native")}
        ids = []
        for m in sorted((root / "scenes" / shape).glob("cell-*/manifest.json")):
            for row in read(m)["rows"]:
                sid = row["seed"]
                ids.append(sid)
                with np.load(m.parent / f"{sid}.npz") as z:
                    frames = z["frames"].reshape(28, 128, 128, 3)
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    full = z["reference"]
                    refs = [
                        full[p, n * (n - 1) // 2 : n * (n + 1) // 2]
                        for p in range(4)
                        for n in range(7)
                    ]
                    scene = {key: [] for key in results}
                    for cam in ("gray", "color"):
                        logits, img = inputs(view(frames, cam), z, enc, det, "cpu")
                        predictions = dict(
                            parent=logits,
                            **{
                                key: net(logits, detail_channel(img, key == "coarse"))
                                for key, net in heads.items()
                            },
                        )
                        for arm, v in predictions.items():
                            batch = []
                            for plane, truth in zip(
                                v.sigmoid()[:, 0].numpy(), refs, strict=True
                            ):
                                pred = masks((plane >= 0.5) & keep, True)
                                batch.append([len(pred), match(pred, truth)])
                            scene[arm].append(np.asarray(batch).reshape(4, 7, 2))
                    for arm in results:
                        results[arm].append(scene[arm])
        assert len(set(ids)) == len(ids) == 128
        np.savez_compressed(root / f"{shape}-{seed}.npz", ids=ids, **results)
        print(shape, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "weights", "parents", "refiners"):
        p.add_argument(k, type=Path)
    p.add_argument("seed", type=int)
    run(**vars(p.parse_args()))
