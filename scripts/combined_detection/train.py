"""Evaluate camera-trained center voting and pixel assignment against learned components."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from appearance_lesson.train import transformed_features
from center_voting.assignment import assign
from center_voting.readout import proposals
from center_voting.train import fit, calibrate
from geometry_lesson.pixel_baseline import reference
from geometry_lesson.train import training_data
from instance_discovery.detect import (
    Detector,
    GroupingHead,
    RADIUS,
    cache,
    frame_grid,
    group_masks,
    match,
    point_hits,
    predict,
)
from inventory_static.model import read, sha, load_nets

METHODS = (
    "heatmap",
    "components",
    "fixed_group",
    "fixed_nearest",
    "fixed_destination",
    "varied_group",
    "varied_nearest",
    "varied_destination",
    "oracle_nearest",
    "oracle_fixed_destination",
    "oracle_varied_destination",
)


def centers(masks):
    out = []
    for m in masks:
        y, x = np.where(m)
        j = ((x - x.mean()) ** 2 + (y - y.mean()) ** 2).argmin()
        out.append([x[j], y[j]])
    return np.array(out, int).reshape(-1, 2)


def metrics(points, masks, truth):
    return [len(truth), len(points), point_hits(points, truth), match(masks, truth)]


@torch.inference_mode()
def score(file, k, encoder, det, det_cut, voters, cuts, group, off):
    with np.load(file) as z:
        frames = z["frames"].reshape(-1, 128, 128, 3)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        refs = [reference(z, k, j, im, keep) for j, im in enumerate(frames)]
        out = []
        for cond in ("color", "gray"):
            grid = frame_grid(view(frames, cond), z, encoder)
            fg = (det(grid)[:, 0] > 0).cpu().numpy()
            fields = [(8 * m(grid)).cpu().numpy() for m in voters]
            rows = []
            for j, (g, truth) in enumerate(zip(grid, refs, strict=True)):
                pts, masks, cc = predict(g, keep, det, group, det_cut, off)
                rec = [metrics(pts, masks, truth), metrics(centers(cc), cc, truth)]
                foreground = fg[j] & keep
                for field, cut in zip(fields, cuts, strict=True):
                    vs = proposals(field[j], foreground, keep, cut)
                    for pred in (
                        group_masks(g, keep, vs, group, off),
                        assign(vs, foreground),
                        assign(vs, foreground, field[j]),
                    ):
                        rec.append(metrics(vs, pred, truth))
                oracle = centers(truth)
                for field in (None, fields[0][j], fields[1][j]):
                    rec.append(
                        metrics(oracle, assign(oracle, foreground, field), truth)
                    )
                rows.append(rec)
            out.append(rows)
        return out


def run(data, models, refs, heads, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for k in ("base", "broader", "dev", "box", "cylinder", "dominant", "dispersed"):
        f = data / k / "manifest.json"
        assert sha(f) == lock[k]
        rows = read(f)
        assert all(sha(f.parent / n) == h for n, h in rows)
        files[k] = [f.parent / n for n, h in rows]
    ids = [p.stem for rows in files.values() for p in rows]
    assert len(ids) == len(set(ids)) and [len(v) for v in files.values()] == [
        256,
        256,
        32,
        128,
        128,
        128,
        128,
    ]
    keeps = []
    for f in files["dev"]:
        with np.load(f) as z:
            keeps.append(z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"])
    v = torch.arange(-RADIUS, RADIUS + 1, device=device)
    yy, xx = torch.meshgrid(v, v, indexing="ij")
    off = torch.stack([xx.flatten(), yy.flatten()], -1)
    for seed in (0, 1):
        parent = f"plain{seed}"
        enc, _ = load_nets(refs, models, parent, device)

        def restore(file, model, key):
            assert sha(file) == lock[file.name]
            state = torch.load(file, weights_only=True, map_location=device)
            model = model.to(device).eval()
            model.load_state_dict(state[key])
            return model, state.get("cut")

        det, cut = restore(
            data / f"{parent}-variable-detector.pt", Detector(), "detector"
        )
        group, _ = restore(heads / f"{parent}-spatial.pt", GroupingHead(), "head")
        fixed, _ = restore(data / f"{parent}-voter.pt", Detector(), "voter")
        tr = training_data(
            cache(data / "base", enc, device, True),
            cache(data / "broader", enc, device, True, max_extent=None),
        )
        views = torch.stack(
            [tr["grid"], *transformed_features(files["base"] + files["broader"], enc)]
        )
        rng = torch.Generator(device=device).manual_seed(168911 + seed)
        schedule = torch.randint(3, (4000, 24), generator=rng, device=device)
        varied, curve = fit(tr, seed, view_grids=views, view_schedule=schedule)
        del tr, views
        dev = cache(data / "dev", enc, device, False)
        voters = [fixed, varied]
        cal = [calibrate(dev, keeps, det, m) for m in voters]
        cuts = [row[0] for row in cal]
        torch.save(
            dict(voter=varied.state_dict(), cut=cuts[1], lock=lock),
            out / f"{parent}-varied-voter.pt",
        )
        (out / f"{parent}-fit.json").write_text(
            json.dumps(dict(loss=curve, calibrations=cal, methods=METHODS))
        )
        done = 0
        arrays = {}
        for k in ("box", "cylinder", "dominant", "dispersed"):
            vals = []
            for f in files[k]:
                vals.append(score(f, k, enc, det, cut, voters, cuts, group, off))
                done += 1
                if done % 16 == 0:
                    print("vote_step", seed * 5000 + 4000 + done, flush=True)
            arrays[k] = np.array(vals)
            arrays[k + "_ids"] = [int(p.stem) for p in files[k]]
        np.savez_compressed(out / f"{parent}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("data", "models", "refs", "heads", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
