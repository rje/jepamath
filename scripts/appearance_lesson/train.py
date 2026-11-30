"""Use aligned views of the same footage to learn detection across camera color levels."""

import argparse, json
from pathlib import Path
import numpy as np
import torch

from appearance.frames import view
from geometry_lesson.pixel_baseline import reference
from geometry_lesson.train import training_data
from instance_discovery.detect import (
    Detector,
    GroupingHead,
    RADIUS,
    cache,
    fit,
    frame_grid,
    match,
    point_hits,
    predict,
    threshold,
)
from inventory_static.model import load_nets, read, sha


@torch.inference_mode()
def transformed_features(files, enc):
    grids = {"half": [], "gray": []}
    for f in files:
        with np.load(f) as z:
            im = z["clips"][0, 0]
            for k, gs in grids.items():
                gs.append(frame_grid(view(im, k)[None], z, enc)[0])
    return [torch.stack(gs) for gs in grids.values()]


@torch.inference_mode()
def score(file, k, enc, det, group, cut, off):
    with np.load(file) as z:
        frames = z["frames"].reshape(-1, 128, 128, 3)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        truth = [reference(z, k, j, im, keep) for j, im in enumerate(frames)]
        out = []
        for cond in (
            ("color", "half", "gray") if k in ("box", "cylinder") else ("color",)
        ):
            vec = frame_grid(view(frames, cond), z, enc)
            vals = []
            for g, t in zip(vec, truth, strict=True):
                pts, masks, cc = predict(g, keep, det, group, cut, off)
                vals.append(
                    [
                        len(t),
                        len(pts),
                        point_hits(pts, t),
                        match(masks, t),
                        len(cc),
                        match(cc, t),
                    ]
                )
            out.append(vals)
        return out


def run(data, models, refs, heads, out, device):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("lock.json"))
    sets = {}
    for k in ("base", "broader", "dev", "box", "cylinder", "dominant", "dispersed"):
        f = data / k / "manifest.json"
        assert sha(f) == lock[k]
        rows = read(f)
        assert all(sha(f.parent / file) == digest for file, digest in rows)
        sets[k] = [f.parent / file for file, _ in rows]
    ids = [f.stem for v in sets.values() for f in v]
    assert len(set(ids)) == len(ids) and [len(v) for v in sets.values()] == [
        256,
        256,
        32,
        128,
        128,
        128,
        128,
    ]
    a = torch.arange(-RADIUS, RADIUS + 1, device=device)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    off = torch.stack([xx.flatten(), yy.flatten()], -1)
    keeps = []
    for file in sets["dev"]:
        with np.load(file) as z:
            keeps.append(z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"])
    for seed in (0, 1):
        parent = f"plain{seed}"
        enc, _ = load_nets(refs, models, parent, device)
        g = heads / f"{parent}-spatial.pt"
        d = data / f"{parent}-broader-detector.pt"
        assert sha(g) == lock[g.name] and sha(d) == lock[d.name]
        group = GroupingHead().to(device).eval()
        group.load_state_dict(
            torch.load(g, map_location=device, weights_only=True)["head"]
        )
        archived = Detector().to(device).eval()
        old = torch.load(d, map_location=device, weights_only=True)
        archived.load_state_dict(old["detector"])
        tr = training_data(
            cache(data / "base", enc, device, True),
            cache(data / "broader", enc, device, True, max_extent=None),
        )
        assert np.array_equal(
            tr["ids"], [int(f.stem) for f in sets["base"] + sets["broader"]]
        )
        dev = cache(data / "dev", enc, device, False)
        views = torch.stack(
            [tr["grid"], *transformed_features(sets["base"] + sets["broader"], enc)]
        )
        gen = torch.Generator(device=device).manual_seed(168911 + seed)
        schedule = torch.randint(3, (4000, 24), generator=gen, device=device)
        for i, arm in enumerate(("fixed", "variable")):
            det, curve = fit(
                tr,
                seed,
                view_grids=views if i else None,
                view_schedule=schedule if i else None,
            )
            cut, cal = threshold(dev, det, keeps)
            with torch.inference_mode():
                diff = (
                    det(dev["grid"]).sigmoid() - archived(dev["grid"]).sigmoid()
                ).abs()
                dev_diff = dict(mean=diff.mean().item(), maximum=diff.max().item())
            stem = f"{parent}-{arm}"
            torch.save(
                dict(detector=det.state_dict(), seed=seed, cut=cut, lock=lock),
                out / f"{stem}-detector.pt",
            )
            (out / f"{stem}-fit.json").write_text(
                json.dumps(
                    dict(
                        loss=curve,
                        cut=cut,
                        calibration=cal,
                        dev_probability_difference_from_archive=dev_diff,
                        archived_cut=old["cut"],
                        view_exposures=(
                            torch.bincount(schedule.flatten(), minlength=3).tolist()
                            if i
                            else [96000, 0, 0]
                        ),
                    )
                )
            )
            arrays = {}
            done = 0
            for k in ("box", "cylinder", "dominant", "dispersed"):
                vals = []
                for f in sets[k]:
                    vals.append(score(f, k, enc, det, group, cut, off))
                    done += 1
                    if done % 32 == 0:
                        print(
                            "camera_step",
                            (seed * 2 + i) * 5000 + 4000 + done,
                            flush=True,
                        )
                arrays[k] = np.array(vals)
                arrays[k + "_ids"] = [int(f.stem) for f in sets[k]]
            np.savez_compressed(out / f"{stem}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("data", "models", "refs", "heads", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
