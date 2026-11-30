"""Learn pixel displacements from motion footprints and compare their votes to center peaks."""

import argparse, json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from center_voting.readout import density, targets
from geometry_lesson.train import training_data
from geometry_lesson.pixel_baseline import reference
from instance_discovery.detect import (
    Detector,
    GroupingHead,
    RADIUS,
    cache,
    frame_grid,
    group_masks,
    match,
    peaks,
    point_hits,
    predict,
)
from inventory_static.model import load_nets, read, sha


def supervision(data):
    masks = data["mask"].cpu().numpy()
    owners = data["owner"].cpu().numpy()
    count = len(data["ids"])
    offset = np.zeros((count, 2, 128, 128), np.float32)
    weight = np.zeros((count, 128, 128), np.float32)
    for i in range(count):
        pieces = masks[owners == i]
        offset[i] = targets(pieces)
        for m in pieces:
            weight[i][m] = 1 / (len(pieces) * m.sum())
    assert np.allclose(weight.sum((1, 2)), 1)
    device = data["grid"].device
    return torch.as_tensor(offset, device=device), torch.as_tensor(
        weight, device=device
    )


def fit(data, seed, steps=4000, *, view_grids=None, view_schedule=None):
    torch.manual_seed(151780 + seed)
    device = data["grid"].device
    model = Detector().to(device)
    y, w = supervision(data)
    rng = torch.Generator(device=device).manual_seed(151698 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    curve = []
    recent = []
    for i in range(steps):
        ix = torch.randint(len(y), (24,), device=device, generator=rng)
        grid = (
            data["grid"][ix] if view_grids is None else view_grids[view_schedule[i], ix]
        )
        error = F.smooth_l1_loss(8 * model(grid), y[ix], reduction="none").mean(1)
        loss = (error * w[ix]).sum((1, 2)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        recent.append(loss.detach())
        if (i + 1) % 500 == 0:
            curve.append(torch.stack(recent).mean().item())
            recent = []
            print("vote_step", seed * 5000 + i + 1, flush=True)
    return model.eval(), curve


@torch.inference_mode()
def calibrate(dev, keeps, detector, voter):
    fg = (detector(dev["grid"])[:, 0] > 0).cpu().numpy()
    fields = (8 * voter(dev["grid"])).cpu().numpy()
    owner = dev["owner"].cpu().numpy()
    refs = dev["mask"].cpu().numpy()
    maps = [
        density(vec, mask, keep)
        for vec, mask, keep in zip(fields, fg, keeps, strict=True)
    ]
    table = []
    for cut in (0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 3, 4, 6):
        hits = num = 0
        for i, den in enumerate(maps):
            pts = peaks(den, keeps[i], cut)
            hits += point_hits(pts, refs[owner == i])
            num += len(pts)
        table.append([cut, 2 * hits / (num + len(refs))])
    return max(table, key=lambda x: (x[1], -abs(x[0] - 1), -x[0]))[0], table


@torch.inference_mode()
def score(file, k, enc, detector, center_cut, voter, vote_cut, group, off):
    with np.load(file) as z:
        frames = z["frames"].reshape(-1, 128, 128, 3)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        grid = frame_grid(frames, z, enc)
        fields = (8 * voter(grid)).cpu().numpy()
        fg = (detector(grid)[:, 0] > 0).cpu().numpy()
        result = []
        for j, (im, g, field, foreground) in enumerate(
            zip(frames, grid, fields, fg, strict=True)
        ):
            truth = reference(z, k, j, im, keep)
            pts, masks, regions = predict(g, keep, detector, group, center_cut, off)
            vs = peaks(density(field, foreground, keep), keep, vote_cut)
            voted_masks = group_masks(g, keep, vs, group, off)
            reg_match = match(regions, truth)
            result.append(
                [
                    [
                        len(truth),
                        len(p),
                        point_hits(p, truth),
                        match(m, truth),
                        len(regions),
                        reg_match,
                    ]
                    for p, m in ((pts, masks), (vs, voted_masks))
                ]
            )
    return result


def run(data, models, refs, heads, out, device):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("lock.json"))
    sets = {}
    for k in ("base", "broader", "dev", "dominant", "dispersed", "box", "cylinder"):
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
        group = GroupingHead().to(device).eval()
        detector = Detector().to(device).eval()
        g = heads / f"{parent}-spatial.pt"
        d = data / f"{parent}-broader-detector.pt"
        assert sha(g) == lock[g.name] and sha(d) == lock[d.name]
        group.load_state_dict(
            torch.load(g, map_location=device, weights_only=True)["head"]
        )
        state = torch.load(d, map_location=device, weights_only=True)
        detector.load_state_dict(state["detector"])
        tr = training_data(
            cache(data / "base", enc, device, True),
            cache(data / "broader", enc, device, True, max_extent=None),
        )
        voter, curve = fit(tr, seed)
        del tr
        dev = cache(data / "dev", enc, device, False)
        cut, table = calibrate(dev, keeps, detector, voter)
        torch.save(
            dict(voter=voter.state_dict(), cut=cut, lock=lock),
            out / f"{parent}-voter.pt",
        )
        (out / f"{parent}-fit.json").write_text(
            json.dumps(dict(cut=cut, calibration=table, loss=curve))
        )
        arrays = {}
        done = 0
        for k in ("box", "cylinder", "dominant", "dispersed"):
            vals = []
            for path in sets[k]:
                vals.append(
                    score(path, k, enc, detector, state["cut"], voter, cut, group, off)
                )
                done += 1
                if done % 32 == 0:
                    print("vote_step", seed * 5000 + 4000 + done, flush=True)
            arrays[k] = np.asarray(vals)
            arrays[k + "_ids"] = [int(f.stem) for f in sets[k]]
        np.savez_compressed(out / f"{parent}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "heads", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
