"""Compare native and patch-mean luminance with both parent detector and encoder frozen."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from appearance.frames import luma, view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, detector_loss, frame_grid, targets
from inventory_static.model import read, sha
from motion_grouping.footprints import motion_target
from small_piece.grid_phase import score_map
from pixel_detail.object_weight import foreground_weights, weighted_loss


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 2, 3, padding=1)
        )
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(self, parent, image):
        return parent + self.conv(
            torch.cat((torch.tanh(parent / 4), 4 * image - 2), dim=1)
        )


def detail_channel(im, coarse):
    if coarse:
        return F.avg_pool2d(im, 8, 8).repeat_interleave(8, 2).repeat_interleave(8, 3)
    return im


def luminance(frames, z, device):
    gray = luma(frames)
    # Match the frozen encoder's side-tray exclusion in the extra pixel input as well.
    fill = np.median(frames[:, z["ring"]], axis=1).astype(np.uint8)
    gray[:, z["hopper"]] = luma(fill)[:, None]
    image = torch.from_numpy(gray[:, None]).to(device).float() / 255
    return image


@torch.no_grad()
def inputs(frames, z, enc, det, device):
    logs = det(frame_grid(frames, z, enc))
    image = luminance(frames, z, device)
    return logs, image


def files_for(data, key, lock):
    f = data / key / "manifest.json"
    assert sha(f) == lock[key]
    rows = read(f)
    assert all(sha(f.parent / n) == h for n, h in rows)
    return [f.parent / n for n, h in rows]


@torch.no_grad()
def cache(files, enc, det, device, *, equal_object=False, detail_maps=None):
    weights = []
    logs = []
    channels = []
    labels = []
    owners = []
    for i, p in enumerate(files):
        with np.load(p) as z:
            assert "reference" not in z.files
            clips = z["clips"]
            assert 2 <= len(clips) <= 5
            masks = [motion_target(clip) for clip in clips]
            labels.extend(masks)
            if equal_object:
                weights.append(foreground_weights(masks))
            owners.extend([i] * len(clips))
            first = clips[:1, 0]
            frames = np.concatenate([view(first, k) for k in ("color", "half", "gray")])
            logits, image = inputs(frames, z, enc, det, device)
            logs.append(logits)
            channels.append(
                image if detail_maps is None else detail_maps(frames, z, device)
            )
    d = dict(
        mask=torch.from_numpy(np.stack(labels)),
        owner=torch.tensor(owners),
        ids=files,
        grid=logs[0],
    )
    y = targets(d)
    arrays = torch.stack(logs, 1), torch.stack(channels, 1), y
    if equal_object:
        return (*arrays, torch.from_numpy(np.stack(weights)).to(device))
    return arrays


@torch.no_grad()
def evaluate(files, enc, det, models, device, out):
    reports = {a: [] for a in ("parent", *models)}
    for p in files:
        with np.load(p) as z:
            logits, image = inputs(view(z["images"], "gray"), z, enc, det, device)
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            pred = {"parent": logits}
            for mode, h in models.items():
                pred[mode] = h(logits, detail_channel(image, mode == "coarse"))
            for key, v in pred.items():
                reports[key].append(
                    [
                        score_map(probs, keep, ref)
                        for probs, ref in zip(
                            v.sigmoid()[:, 0].cpu().numpy(), z["objects"], strict=True
                        )
                    ]
                )
    np.savez_compressed(out, ids=[int(p.stem) for p in files], **reports)


def run(data, extra, out, device, equal_object=False):
    lock = read(Path(__file__).with_name("lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    files = [
        p
        for k in ("base", "broader", "wide", "small")
        for p in files_for(data, k, prior)
    ]
    test = files_for(extra, "six", lock)
    assert (
        len(files) == 1024
        and len(test) == 128
        and len({p.stem for p in files + test}) == 1152
    )
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        enc = patch_encoder(data, s, prior, device)
        f = extra / f"plain{s}-small.pt"
        assert sha(f) == lock[f.name]
        ck = torch.load(f, map_location=device, weights_only=True)
        assert ck["lock"] == prior
        det = Detector().to(device).eval()
        det.load_state_dict(ck["detector"])
        values = cache(files, enc, det, device, equal_object=equal_object)
        logs, channels, y = values[:3]
        cams = torch.randint(
            3,
            (4000, 24),
            generator=torch.Generator(device=device).manual_seed(168911 + s),
            device=device,
        )
        models = {}
        for j, mode in enumerate(
            ("native", "object") if equal_object else ("coarse", "native")
        ):
            torch.manual_seed(286442 + s)
            h = Refiner().to(device)
            opt = torch.optim.AdamW(h.parameters(), lr=0.001, weight_decay=0.01)
            gen = torch.Generator(device=device).manual_seed(151698 + s)
            for step in range(4000):
                ix = torch.randint(len(files), (24,), generator=gen, device=device)
                cam = cams[step]
                image = detail_channel(channels[cam, ix], mode == "coarse")
                parent = logs[cam, ix]
                pred = h(parent, image)
                if step == 0:
                    assert torch.equal(parent, pred)
                loss = (
                    weighted_loss(pred, y[ix], values[3][ix])
                    if mode == "object"
                    else detector_loss(pred, y[ix])
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if (step + 1) % 500 == 0:
                    print(
                        "detail_step",
                        (s * 2 + j) * 4200 + step + 1,
                        float(loss.detach()),
                        flush=True,
                    )
            models[mode] = h.eval()
            torch.save(
                dict(refiner=h.state_dict(), seed=s, mode=mode, lock=lock),
                out / f"plain{s}-{mode}.pt",
            )
        del logs, channels, y, values
        evaluate(test, enc, det, models, device, out / f"plain{s}.npz")
        print("detail_step", (s * 2 + 1) * 4200 + 4128, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "extra", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--equal-object", action="store_true")
    run(**vars(p.parse_args()))
