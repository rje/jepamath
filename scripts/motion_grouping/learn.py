"""Learn point-conditioned object footprints from RGB motion, with a prompt-only control."""

import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from inventory_static.model import load_nets, read, sha
from rearrangement.features import tokens

RADIUS = 32
STEPS = 4000
BATCH = 24


class GroupingHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(384, 24), nn.LayerNorm(24), nn.GELU())
        self.decode = nn.Sequential(
            nn.Linear(78, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
        )

    def forward(self, grid, points, offsets, image=True):
        # points, offsets and interpolation grids all use (x, y) pixel-center coordinates.
        x = self.project(grid if image else torch.zeros_like(grid)).permute(0, 3, 1, 2)
        pixels = points[:, None] + offsets
        sample = torch.cat([points[:, None], pixels], dim=1)
        coords = (sample.to(x.dtype) + 0.5) / 64.0 - 1.0
        emb = (
            F.grid_sample(
                x, coords[:, :, None, :], mode="bilinear", align_corners=False
            )
            .squeeze(-1)
            .transpose(1, 2)
        )
        prompt = emb[:, :1].expand(-1, pixels.shape[1], -1)
        pixel = emb[:, 1:]
        sub = lambda p: ((p + 0.5).remainder(8) / 4 - 1)
        pos = torch.cat(
            [
                (pixels - points[:, None]) / RADIUS,
                sub(pixels),
                sub(points[:, None]).expand_as(pixels),
            ],
            dim=-1,
        )
        return self.decode(
            torch.cat([pixel, prompt, pixel * prompt, pos], dim=-1)
        ).squeeze(-1)


def cache(folder, encoder, device, training, max_extent=RADIUS):
    manifest = read(folder / "manifest.json")
    vecs = []
    masks = []
    sizes = []
    index = []
    ids = []
    nearest = []
    for file, digest in manifest:
        p = folder / file
        assert sha(p) == digest
        with np.load(p) as z:
            if training:
                assert "reference" not in z.files
                clips = z["clips"].astype(np.int16)
                mask = (abs(clips[:, 0] - clips[:, 4]).max(-1) > 10) & (
                    abs(clips[:, 0] - clips[:, 8]).max(-1) > 10
                )
                start = clips[0, 0].astype(np.uint8)
            else:
                start = z["start"]
                mask = z["reference"]
                nearest.extend(z["nearest"].tolist())
            assert len(mask) in (2, 3, 4, 5) and not (mask.sum(0) > 1).any()
            # Training and scoring use identical frozen patch features and the fixed tray mask.
            y = tokens(np.repeat(start[None, None], 4, axis=1), z, encoder)[0]
            grid = y.new_zeros((256, 384))
            grid[torch.as_tensor(np.flatnonzero(z["box"]), device=device)] = y
            vecs.append(grid.reshape(16, 16, 384))
            ids.append(int(p.stem))
            sizes.append(len(mask))
            for j, m in enumerate(mask):
                yy, xx = np.nonzero(m)
                if max_extent is not None:
                    assert max(np.ptp(yy), np.ptp(xx)) <= max_extent
                masks.append(m)
                index.append(np.stack([xx, yy], 1))
    maxarea = max(map(len, index))
    locations = np.zeros((len(index), maxarea, 2), np.int64)
    for i, v in enumerate(index):
        locations[i, : len(v)] = v
    arr = lambda x: torch.as_tensor(x, device=device)
    return dict(
        grid=torch.stack(vecs),
        mask=arr(np.stack(masks)),
        positions=arr(locations),
        area=arr([len(v) for v in index]),
        owner=arr(np.repeat(np.arange(len(ids)), sizes)),
        first=arr(np.cumsum([0] + sizes[:-1])),
        size=arr(sizes),
        ids=np.array(ids),
        nearest=np.array(nearest),
    )


def indices(points, offsets):
    coords = points[:, None] + offsets
    valid = ((coords >= 0) & (coords < 128)).all(-1)
    idx = coords[..., 1].clamp(0, 127) * 128 + coords[..., 0].clamp(0, 127)
    return idx, valid


def supervision(d, objs, points, offsets):
    idx, valid = indices(points, offsets)
    return d["mask"].flatten(1)[objs[:, None], idx] & valid


def fit(d, initial, image, seed, device, offsets, steps=STEPS):
    model = copy.deepcopy(initial).train()
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    def uniform(k):
        return torch.rand(BATCH, device=device, generator=gen) * k

    recent = []
    curve = []
    for step in range(steps):
        owners = uniform(len(d["ids"])).long()
        objs = d["first"][owners] + uniform(d["size"][owners]).long()
        points = d["positions"][objs, uniform(d["area"][objs]).long()]
        off = offsets[torch.randperm(len(offsets), generator=gen, device=device)[:768]]
        y = supervision(d, objs, points, off).float()
        logits = model(d["grid"][owners], points, off, image)
        prob = logits.sigmoid()
        dice = (2 * (prob * y).sum(1) + 1) / (prob.sum(1) + y.sum(1) + 1)
        loss = (1 - dice).mean() + 0.25 * F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        recent.append(loss.detach())
        if (step + 1) % 500 == 0:
            curve.append(torch.stack(recent).mean().item())
            recent = []
            print("group_updates", int(image), step + 1, flush=True)
    return model.eval(), curve


@torch.inference_mode()
def evaluate(d, model, image, offsets, seed):
    rng = np.random.default_rng(seed)
    objs = torch.arange(len(d["mask"]), device=offsets.device).repeat_interleave(3)
    idx = np.floor(rng.random(len(objs)) * d["area"][objs].cpu().numpy()).astype(int)
    pts = d["positions"][objs, torch.as_tensor(idx, device=offsets.device)]
    groups = []
    coverage = d["mask"].new_zeros((len(d["ids"]), 128, 128), dtype=torch.int32)
    coverage.index_add_(0, d["owner"], d["mask"].int())
    for i in range(0, len(objs), 16):
        ids = objs[i : i + 16]
        owners = d["owner"][ids]
        p = pts[i : i + 16]
        y = supervision(d, ids, p, offsets)
        linear, valid = indices(p, offsets)
        other = (coverage.flatten(1)[owners[:, None], linear] > 0) & ~y & valid
        pred = (model(d["grid"][owners], p, offsets, image) > 0) & valid
        common = (pred & y).sum(1)
        groups.append(
            torch.stack(
                [
                    common,
                    (pred | y).sum(1),
                    pred.sum(1),
                    (pred & other).sum(1),
                    y.sum(1),
                ],
                dim=1,
            )
            .cpu()
            .numpy()
        )
    return np.concatenate(groups).reshape(-1, 3, 5)


def run(data, models, refs, out):
    lock = read(Path(__file__).with_name("lock.json"))
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    dy, dx = torch.meshgrid(
        torch.arange(-RADIUS, RADIUS + 1, device=device),
        torch.arange(-RADIUS, RADIUS + 1, device=device),
        indexing="ij",
    )
    offsets = torch.stack([dx.flatten(), dy.flatten()], dim=-1)
    for seed in (0, 1):
        parent = f"plain{seed}"
        encoder, _ = load_nets(refs, models, parent, device)
        ds = {}
        for k in ("fit", "box-test", "cylinder-test"):
            assert sha(data / k / "manifest.json") == lock[k]
            ds[k] = cache(data / k, encoder, device, k == "fit")
        torch.manual_seed(147612 + seed)
        initial = GroupingHead().to(device)
        outputs = {}
        curves = {}
        for i, (method, image) in enumerate(
            [("prompt_only", False), ("spatial", True)]
        ):
            h, curve = fit(ds["fit"], initial, image, 147631 + seed, device, offsets)
            curves[method] = curve
            torch.save(
                dict(
                    head=h.state_dict(),
                    seed=seed,
                    method=method,
                    inputs=lock,
                    steps=STEPS,
                ),
                out / f"{parent}-{method}.pt",
            )
            for k in ("box-test", "cylinder-test"):
                d = ds[k]
                outputs[k + "_" + method] = evaluate(d, h, image, offsets, 147123)
                for key in ("ids", "nearest", "size", "area", "owner"):
                    v = d[key]
                    outputs[k + "_" + key] = (
                        v.cpu().numpy() if torch.is_tensor(v) else v
                    )
            print("study_step", (seed * 2 + i + 1) * STEPS, flush=True)
        np.savez_compressed(out / f"{parent}.npz", **outputs)
        (out / f"{parent}-training.json").write_text(json.dumps(curves))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
