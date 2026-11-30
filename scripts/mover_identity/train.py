"""Learn the terminal footprint of whichever piece moved from a four-frame history."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid
from inventory_static.model import read, sha
from jepatrain.model import Encoder
from motion_grouping.footprints import difference, motion_target
from palette_transfer.components import masks
from rearrangement.features import tokens
from visible_approach.score import partition, measurements

ARMS = ("history", "static", "random")
METHODS = ("learned", "repeat", "difference", "still")


def grids(clip, z, enc):
    # Every history in this layout ends on the same observed frame.
    assert (clip[:, -1] == clip[0, -1]).all()
    info = {k: z[k] for k in ("box", "ring", "hopper")}
    info["empty"] = clip[0, -1]
    y = tokens(clip, info, enc)
    g = y.new_zeros((len(y), 256, 384))
    g[:, np.flatnonzero(info["box"])] = y
    return g.reshape(-1, 16, 16, 384)


def load_training(data, rows, enc):
    hist = []
    still = []
    target = []
    device = next(enc.parameters()).device
    for name, _ in rows:
        with np.load(data / name) as z:
            clips = z["clips"]
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            # The stage stores original frames 0,1,2,3,4,8 in that order.
            t = (
                difference(clips[:, 0], clips[:, 4])
                & difference(clips[:, 0], clips[:, 5])
                & keep
            )
            clip = view(clips[:, 3::-1], "gray")
            hist.append(grids(clip, z, enc))
            static = frame_grid(clip[:1, -1], z, enc)
            still.append(static.expand(len(t), -1, -1, -1))
            target.append(torch.from_numpy(t).to(device))
    return torch.cat(hist), torch.cat(still), torch.cat(target)


class Mover(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(384, 64, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 1),
            nn.PixelShuffle(8),
        )

    def forward(self, grid):
        return self.net(grid.permute(0, 3, 1, 2))[:, 0]


def fit(grid, target, seed, steps, offset):
    device = grid.device
    torch.manual_seed(215332 + seed)
    head = Mover().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    gen = torch.Generator(device=device).manual_seed(215733 + seed)
    for i in range(steps):
        ix = torch.randint(len(grid), (24,), device=device, generator=gen)
        y = target[ix].float()
        logits = head(grid[ix])
        p = logits.sigmoid()
        dice = (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
        loss = 1 - dice.mean() + 0.25 * F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 500 == 0:
            print("mover_step", offset + i + 1, float(loss.detach()), flush=True)
    return head.eval()


@torch.inference_mode()
def evaluate(z, neighbor, enc, head, fgenc, fghead, static, *, short_difference=False):
    refs = z["reference"]
    frames = view(z["frames"], "gray")
    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
    assert np.array_equal(frames[0, -1], frames[1, -1])
    # Only the last four observed frames are presented to the learned model.
    g = grids(frames[:, -4:], z, enc)
    frozen = frame_grid(frames[:1, -1], z, enc)
    rep = (head(frozen).sigmoid()[0].cpu().numpy() >= 0.5) & keep
    pred = (
        np.stack((rep, rep))
        if static
        else (head(g).sigmoid().cpu().numpy() >= 0.5) & keep
    )
    fg = (
        fghead(frame_grid(frames[:1, -1], z, fgenc)).sigmoid()[0, 0].cpu().numpy()
        >= 0.5
    ) & keep
    values = []
    for i, mover in enumerate((0, neighbor)):
        other = neighbor if i == 0 else 0
        row = []
        delta = motion_target(frames[i, ::-1]) & keep
        candidates = [pred[i], rep, delta, np.zeros_like(fg)]
        if short_difference:
            endpoint = frames[i, -1]
            candidates.append(
                difference(endpoint, frames[i, -4])
                & difference(endpoint, frames[i, -3])
                & keep
            )
        for k, mask in enumerate(candidates):
            reg = masks(fg, True) if k == 3 else partition(fg, mask)
            true, foil = refs[mover], refs[other]
            row.append(
                [
                    int((mask & true).sum()),
                    int((mask | true).sum()),
                    int((mask & foil).sum()),
                    int((mask | foil).sum()),
                    *measurements(reg, refs, neighbor),
                ]
            )
        values.append(row)
    return np.array(values)


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    parts = []
    for name, count in (("fit.json", 768), ("test.json", 128)):
        f = data / name
        assert sha(f) == lock[name]
        rows = read(f)
        assert len(rows) == len({r[0] for r in rows}) == count and all(
            sha(data / r[0]) == r[1] for r in rows
        )
        parts.append(rows)
    fitrows, test = parts
    out.mkdir(parents=True, exist_ok=True)
    assert set(Path(r[0]).stem for r in fitrows).isdisjoint(
        Path(r[0]).stem for r in test
    )
    for s in (0, 1):
        fgenc = patch_encoder(data, s, lock, device)
        fghead = Detector().to(device).eval()
        f = data / f"plain{s}-wide.pt"
        assert sha(f) == lock[f.name]
        fghead.load_state_dict(
            torch.load(f, map_location=device, weights_only=True)["detector"]
        )
        for idx, arm in enumerate(ARMS):
            if arm == "history":
                enc = fgenc
            if arm == "random":
                del hist, still, targets
                torch.manual_seed(196811 + s)
                enc = Encoder(dim=384, depth=0, heads=6).to(device).eval()
            if arm != "static":
                hist, still, targets = load_training(data, fitrows, enc)
                assert len(hist) == len(still) == len(targets) == 2688
            offset = (3 * s + idx) * 5000
            head = fit(still if arm == "static" else hist, targets, s, 4000, offset)
            torch.save(head.state_dict(), out / f"plain{s}-{arm}.pt")
            values = []
            for j, (name, _, neighbor) in enumerate(test):
                with np.load(data / name) as z:
                    values.append(
                        evaluate(z, neighbor, enc, head, fgenc, fghead, arm == "static")
                    )
                if (j + 1) % 32 == 0:
                    print("mover_step", offset + 4000 + j + 1, flush=True)
            np.savez_compressed(
                out / f"plain{s}-{arm}.npz",
                scores=values,
                ids=[int(Path(r[0]).stem) for r in test],
            )
        del hist, still, targets


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
