"""Match the camera-varied detector recipe while bypassing the transformer blocks."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from appearance.frames import view
from appearance_lesson.train import transformed_features
from geometry_lesson.pixel_baseline import reference
from geometry_lesson.train import training_data
from instance_discovery.detect import Detector, cache, fit, frame_grid, match
from inventory_static.model import load_nets, read, sha


@torch.inference_mode()
def image_scores(imgs, z, keep, refs, encoder, det, *, mask_readout=None):
    result = []
    for camera in ("color", "gray"):
        pred = (
            det(frame_grid(view(imgs, camera), z, encoder))
            .sigmoid()[:, 0]
            .cpu()
            .numpy()
            >= 0.5
        )
        rows = []
        for fg, truth in zip(pred, refs, strict=True):
            fg = fg & keep
            if mask_readout is None:
                cc, n = label(fg, np.ones((3, 3)))
                counts = np.bincount(cc.ravel(), minlength=n + 1)
                masks = np.asarray(
                    [cc == i for i in np.flatnonzero(counts[1:] >= 8) + 1], bool
                )
            else:
                masks = mask_readout(fg)
            ref = truth.any(0)
            rows.append(
                [
                    len(truth),
                    len(masks),
                    match(masks, truth),
                    (fg & ref).sum(),
                    (fg | ref).sum(),
                ]
            )
        result.append(rows)
    return result


@torch.inference_mode()
def score(file, panel, encoder, det, *, mask_readout=None):
    with np.load(file) as z:
        imgs = z["frames"].reshape(-1, 128, 128, 3)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        refs = [reference(z, panel, j, im, keep) for j, im in enumerate(imgs)]
        return image_scores(
            imgs, z, keep, refs, encoder, det, mask_readout=mask_readout
        )


def run(data, models, refs, out, device):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("lock.json"))
    files = {}
    panels = ("box", "cylinder", "dominant", "dispersed")
    for k in ("base", "broader", *panels):
        m = data / k / "manifest.json"
        assert sha(m) == lock[k]
        rows = read(m)
        files[k] = [m.parent / name for name, digest in rows]
        assert all(
            sha(p) == digest for p, (_, digest) in zip(files[k], rows, strict=True)
        )
    all_ids = [p.stem for v in files.values() for p in v]
    assert len(all_ids) == len(set(all_ids)) == 1024
    for seed in (0, 1):
        parent = f"plain{seed}"
        encoder, _ = load_nets(refs, models, parent, device)
        ck = data / f"{parent}-variable-detector.pt"
        assert sha(ck) == lock[ck.name]
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(ck, map_location=device, weights_only=True)["detector"]
        )
        for idx, arm in enumerate(("final", "early")):
            if arm == "early":
                assert len(encoder.blocks) == 8
                encoder.blocks = torch.nn.ModuleList()
                tr = training_data(
                    cache(data / "base", encoder, device, True),
                    cache(data / "broader", encoder, device, True, max_extent=None),
                )
                assert np.array_equal(
                    tr["ids"], [int(p.stem) for p in files["base"] + files["broader"]]
                )
                views = torch.stack(
                    [
                        tr["grid"],
                        *transformed_features(
                            files["base"] + files["broader"], encoder
                        ),
                    ]
                )
                rng = torch.Generator(device=device).manual_seed(168911 + seed)
                schedule = torch.randint(3, (4000, 24), generator=rng, device=device)
                det, curve = fit(tr, seed, view_grids=views, view_schedule=schedule)
                torch.save(
                    dict(detector=det.state_dict(), seed=seed, loss=curve, lock=lock),
                    out / f"{parent}-early.pt",
                )
                del tr, views
            arrays = {}
            done = 0
            for panel in panels:
                rows = []
                for file in files[panel]:
                    rows.append(score(file, panel, encoder, det))
                    done += 1
                    if done % 32 == 0:
                        print("layer_step", (2 * seed + idx) * 1000 + done, flush=True)
                arrays[panel] = np.asarray(rows)
                arrays[panel + "_ids"] = [int(p.stem) for p in files[panel]]
            np.savez_compressed(out / f"{parent}-{arm}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "models", "refs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
