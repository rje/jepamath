"""From a static tray to center proposals and instance masks using motion-derived supervision."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import label, maximum_filter
from scipy.optimize import linear_sum_assignment
from inventory_static.model import read, sha, load_nets
from rearrangement.features import tokens
from motion_grouping.learn import cache, GroupingHead, RADIUS


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(384, 64, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, 1),
            nn.PixelShuffle(8),
        )

    def forward(self, grid):
        return self.net(grid.permute(0, 3, 1, 2))


def targets(d):
    masks = d["mask"].cpu().numpy()
    owner = d["owner"].cpu().numpy()
    result = np.zeros((len(d["ids"]), 2, 128, 128), np.float32)
    yy, xx = np.ogrid[:128, :128]
    for i, m in zip(owner, masks, strict=True):
        result[i, 0][m] = 1
        coords = np.argwhere(m)
        y, x = coords[np.square(coords - coords.mean(0)).sum(1).argmin()]
        np.maximum(
            result[i, 1],
            np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8.0),
            out=result[i, 1],
        )
    return torch.as_tensor(result, device=d["grid"].device)


def detector_loss(logits, y):
    p = logits.sigmoid()
    dice = (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return (1 - dice).mean() + 0.25 * F.binary_cross_entropy_with_logits(logits, y)


def fit(d, seed, steps=4000, *, view_grids=None, view_schedule=None):
    device = d["grid"].device
    torch.manual_seed(151780 + seed)
    model = Detector().to(device)
    target = targets(d)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    gen = torch.Generator(device=device).manual_seed(151698 + seed)
    curve = []
    recent = []
    for i in range(steps):
        ix = torch.randint(len(target), (24,), device=device, generator=gen)
        y = target[ix]
        grid = d["grid"][ix] if view_grids is None else view_grids[view_schedule[i], ix]
        logits = model(grid)
        loss = detector_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        recent.append(loss.detach())
        if (i + 1) % 500 == 0:
            curve.append(torch.stack(recent).mean().item())
            recent = []
            print("study_step", seed * 5000 + i + 1, flush=True)
    return model.eval(), curve


def peaks(prob, keep, cut):
    p = np.where(keep, prob, -1.0)
    regions, n = label(
        (p >= cut) & (p == maximum_filter(p, size=5, mode="constant", cval=-1)),
        np.ones((3, 3)),
    )
    out = []
    for j in range(1, n + 1):
        xy = np.argwhere(regions == j)[:, ::-1]
        out.append(xy[np.square(xy - xy.mean(0)).sum(1).argmin()])
    return np.array(out, dtype=int).reshape(-1, 2)


def point_hits(pts, truth):
    if not len(pts) or not len(truth):
        return 0
    return int(truth[:, pts[:, 1], pts[:, 0]].any(1).sum())


def threshold(dev, model, keeps):
    with torch.inference_mode():
        p = model(dev["grid"]).sigmoid()[:, 1].cpu().numpy()
    ref = dev["mask"].cpu().numpy()
    owner = dev["owner"].cpu().numpy()
    table = []
    for cut in np.arange(4, 17) / 20:
        a = b = 0
        for i, v in enumerate(p):
            pts = peaks(v, keeps[i], cut)
            a += point_hits(pts, ref[owner == i])
            b += len(pts)
        table.append([float(cut), 2 * a / (b + len(ref))])
    best = max(table, key=lambda x: (x[1], -abs(x[0] - 0.5), -x[0]))
    return best[0], table


def match(masks, truth):
    if not len(masks) or not len(truth):
        return 0
    p = masks.reshape(len(masks), -1).astype("float32")
    t = truth.reshape(len(truth), -1).astype("float32")
    inter = p @ t.T
    iou = inter / np.maximum(1, p.sum(1)[:, None] + t.sum(1)[None] - inter)
    # Maximize the number of qualifying one-to-one matches; use IoU only to break ties.
    cost = (iou >= 0.5) * (min(iou.shape) + 1) + iou
    a, b = linear_sum_assignment(cost, maximize=True)
    return int((iou[a, b] >= 0.5).sum())


def frame_grid(frames, z, target):
    # Use only the observed RGB for the hopper fill. Batch pictures with the same ring color.
    info = {k: z[k] for k in ("box", "hopper", "ring")}
    med = np.array([np.median(im[info["ring"]], axis=0) for im in frames]).astype(
        "uint8"
    )
    rows = [None] * len(frames)
    for color in np.unique(med, axis=0):
        ix = np.flatnonzero((med == color).all(1))
        info["empty"] = frames[ix[0]]
        y = tokens(np.repeat(frames[ix, None], 4, axis=1), info, target)
        grid = y.new_zeros((len(ix), 256, 384))
        grid[:, np.flatnonzero(info["box"])] = y
        for j, g in zip(ix, grid, strict=True):
            rows[j] = g
    return torch.stack(rows).reshape(-1, 16, 16, 384)


@torch.inference_mode()
def group_masks(grid, keep, pts, group, off):
    masks = []
    for start in range(0, len(pts), 24):
        p = torch.as_tensor(pts[start : start + 24], device=grid.device)
        hit = (group(grid[None].expand(len(p), -1, -1, -1), p, off) > 0).cpu().numpy()
        xy = (p[:, None] + off).cpu().numpy()
        for h, pos in zip(hit, xy, strict=True):
            q = pos[h & (pos >= 0).all(1) & (pos < 128).all(1)]
            m = np.zeros((128, 128), bool)
            m[q[:, 1], q[:, 0]] = True
            masks.append(m & keep)
    return np.asarray(masks, bool).reshape(-1, 128, 128)


@torch.inference_mode()
def predict(grid, keep, model, group, cut, off):
    fg, center = model(grid[None]).sigmoid()[0].cpu().numpy()
    pts = peaks(center, keep, cut)
    masks = group_masks(grid, keep, pts, group, off)
    cc, n = label((fg >= 0.5) & keep, np.ones((3, 3)))
    comp = [cc == j for j in range(1, n + 1) if (cc == j).sum() >= 8]
    return (
        pts,
        masks,
        np.asarray(comp, bool).reshape(-1, 128, 128),
    )


def layout_scores(path, k, model, group, target, cut, off):
    with np.load(path) as z:
        frames = z["frames"].reshape(-1, 128, 128, 3)
        grid = frame_grid(frames, z, target)
        keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
        if k in ("box", "cylinder"):
            masks = z["reference"]
            truth = np.split(masks, np.cumsum(np.arange(7))[:-1])
            assert [len(m) for m in truth] == list(range(7))
        else:
            fg = (np.abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
            truth = []
            for i, f in enumerate(fg):
                cc, n = label(f, np.ones((3, 3)))
                assert n == 3 + i % 2
                truth.append(np.stack([cc == j for j in range(1, n + 1)]))
        rows = []
        for g, t in zip(grid, truth, strict=True):
            pts, inst, comp = predict(g, keep, model, group, cut, off)
            rows.append(
                [
                    len(t),
                    len(pts),
                    point_hits(pts, t),
                    match(inst, t),
                    len(comp),
                    match(comp, t),
                ]
            )
        return rows


def run(data, models, refs, adapted, out):
    dev = "cuda"
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("lock.json"))
    sets = {}
    for k in ("fit", "dev", "box", "cylinder", "dominant", "dispersed"):
        folder = data / k
        assert sha(folder / "manifest.json") == lock[k]
        lst = read(folder / "manifest.json")
        sets[k] = [folder / f for f, h in lst]
        assert all(sha(p) == h for p, (_, h) in zip(sets[k], lst, strict=True))
    assert [len(v) for v in sets.values()] == [256, 32, 128, 128, 128, 128]
    assert len({p.stem for v in sets.values() for p in v}) == sum(
        map(len, sets.values())
    )
    keeps = []
    for p in sets["dev"]:
        with np.load(p) as z:
            keeps.append(z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"])
    a = torch.arange(-RADIUS, RADIUS + 1, device=dev)
    y, x = torch.meshgrid(a, a, indexing="ij")
    off = torch.stack([x.flatten(), y.flatten()], dim=-1)
    for s in (0, 1):
        parent = f"plain{s}"
        target, _ = load_nets(refs, models, parent, dev)
        ck = adapted / f"{parent}-spatial.pt"
        assert sha(ck) == lock["heads"][ck.name]
        group = GroupingHead().to(dev).eval()
        group.load_state_dict(
            torch.load(ck, map_location=dev, weights_only=True)["head"]
        )
        tr = cache(data / "fit", target, dev, True)
        model, curve = fit(tr, s)
        del tr
        dv = cache(data / "dev", target, dev, False)
        cut, cal = threshold(dv, model, keeps)
        torch.save(
            dict(detector=model.state_dict(), cut=cut, seed=s, lock=lock),
            out / f"{parent}-detector.pt",
        )
        outputs = {}
        done = 0
        for k in ("box", "cylinder", "dominant", "dispersed"):
            rows = []
            for f in sets[k]:
                rows.append(layout_scores(f, k, model, group, target, cut, off))
                done += 1
                if done % 32 == 0:
                    print("study_step", s * 5000 + 4000 + done, flush=True)
            outputs[k] = np.array(rows)
            outputs[k + "_seeds"] = [int(p.stem) for p in sets[k]]
        np.savez_compressed(out / f"{parent}.npz", **outputs)
        (out / f"{parent}-fit.json").write_text(
            json.dumps(dict(loss=curve, cut=cut, calibration=cal))
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "adapted", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
